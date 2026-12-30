"""QLoRA specialist on Llama 3.1 8B. Run with .venv-train/bin/python -m scripts.train_specialist."""
import argparse
import gc
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

# The faster int8 copy of the base does not fit in 16 GB next to a desktop session.
os.environ.setdefault("UNSLOTH_LORA_BASE_INT8_FROM_4BIT", "0")
from unsloth import FastLanguageModel  # must come before transformers
import torch
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

from harness.analysis import committee_extract
from harness.plan import Item
from scripts.individual import CHOICE
from scripts.specialists import ask

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"data"/"llama-3.1-8b-bnb-4bit"
LENGTH = 1024


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def prompt(tokenizer, system, user):
    return tokenizer.apply_chat_template([dict(role="system", content=system), dict(role="user", content=user)],
                                         tokenize=False, add_generation_prompt=True)


def encode(tokenizer, row):
    """Loss only on the answer."""
    head = tokenizer(prompt(tokenizer, row["system"], row["user"]), add_special_tokens=False)["input_ids"]
    tail = tokenizer(row["assistant"]+tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    if len(head)+len(tail) > LENGTH:
        raise ValueError("Exemplo longo demais")
    return dict(input_ids=head+tail, attention_mask=[1]*(len(head)+len(tail)), labels=[-100]*len(head)+tail)


def evaluate(model, tokenizer, items, batch=16):
    FastLanguageModel.for_inference(model)
    tokenizer.padding_side = "left"
    rows = []
    for start in range(0, len(items), batch):
        part = items[start:start+batch]
        inputs = tokenizer([prompt(tokenizer, CHOICE, ask(q.question, q.options)) for q in part],
                           return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=160, do_sample=False)
        for q, ids in zip(part, output[:, inputs["input_ids"].shape[1]:]):
            text = tokenizer.decode(ids, skip_special_tokens=True).strip()
            vote = committee_extract(text, q)
            rows.append(dict(item=q.id, kind=q.difficulty, area=q.area, vote=vote, correct=vote == q.answer, text=text))
    total, hits, invalid = Counter(), Counter(), Counter()
    for r in rows:
        key = f"{r['kind']}-{r['area']}"
        total[key] += 1
        hits[key] += r["correct"]
        invalid[key] += r["vote"] is None
    return {k: dict(n=n, correct=hits[k], invalid=invalid[k], accuracy=round(hits[k]/n, 3)) for k, n in total.items()}, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Pasta specialists")
    parser.add_argument("--domain", choices=("A", "B", "AB"), required=True)
    parser.add_argument("--epochs", type=float, default=5)
    parser.add_argument("--max-steps", type=int, default=-1, help="Teste curto")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--eval-per-kind", type=int, default=0, help="0 usa todas as questões")
    args = parser.parse_args()
    out = ROOT/"runs"/f"specialist-{args.data.resolve().parent.name}-{args.domain}{'-smoke' if args.max_steps > 0 else ''}"
    if (out/"report.json").exists() and args.max_steps < 0:
        parser.error(f"{out} já existe")
    items = [Item.model_validate(r) for r in read(args.data/"test.jsonl")]
    if args.eval_per_kind:
        random.Random(42).shuffle(items)
        seen = Counter()
        items = [q for q in items if not seen.update([(q.difficulty, q.area)])
                 and seen[q.difficulty, q.area] <= args.eval_per_kind]
    model, tokenizer = FastLanguageModel.from_pretrained(str(BASE), max_seq_length=LENGTH, load_in_4bit=True)
    before, base_answers = evaluate(model, tokenizer, items)
    print("antes", before, flush=True)
    model = FastLanguageModel.get_peft_model(
        model, r=args.rank, lora_alpha=args.rank*2, lora_dropout=0, bias="none", random_state=42,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth")
    FastLanguageModel.for_training(model)
    tokenizer.padding_side = "right"
    rows = [encode(tokenizer, r) for r in read(args.data/f"train-{args.domain}.jsonl")]
    trainer = Trainer(model=model, train_dataset=rows, data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True),
                      args=TrainingArguments(output_dir=str(out/"checkpoints"), per_device_train_batch_size=8,
                                             gradient_accumulation_steps=2,
                                             learning_rate=2e-4, num_train_epochs=args.epochs, max_steps=args.max_steps,
                                             warmup_steps=10, lr_scheduler_type="linear", weight_decay=0.01, bf16=True,
                                             logging_steps=10, save_strategy="no", report_to="none", seed=42))
    gc.collect()
    torch.cuda.empty_cache()  # the evaluation leaves large cached blocks behind
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    result = trainer.train()
    seconds = time.monotonic()-start
    model.save_pretrained(out/"adapter")
    tokenizer.save_pretrained(out/"adapter")
    after, answers = evaluate(model, tokenizer, items)
    report = dict(domain=args.domain, examples=len(rows), steps=result.global_step, seconds=round(seconds),
                  loss=result.training_loss, peak_vram_gib=round(torch.cuda.max_memory_reserved()/2**30, 2),
                  args={k: str(v) for k, v in vars(args).items()}, before=before, after=after)
    (out/"report.json").write_text(json.dumps(report, indent=2))
    (out/"answers.json").write_text(json.dumps(dict(before=base_answers, after=answers), indent=1))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
