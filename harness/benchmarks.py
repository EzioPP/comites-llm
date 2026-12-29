"""Prepare auditable samples from local exports or pinned Hugging Face datasets."""
import argparse
import csv
import hashlib
import io
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from .analysis import normalize
from .plan import Item, digest, encode

MATH_CONFIGS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                "number_theory", "prealgebra", "precalculus")
SOURCES = {
    "math": ("EleutherAI/hendrycks_math", MATH_CONFIGS, "test", 250),
    "gsm_symbolic": ("apple/GSM-Symbolic", ("main",), "test", 250),
    "gpqa_diamond": ("Idavidrein/gpqa", ("gpqa_diamond",), "train", 198),
}


def source(name, path, revision):
    repo, configs, split, _ = SOURCES[name]
    if path:
        raw = path.read_bytes()
        meta = dict(file=path.name, sha256=hashlib.sha256(raw).hexdigest())
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq
            return pq.read_table(io.BytesIO(raw)).to_pylist(), meta
        text = raw.decode("utf-8-sig")
        if path.suffix == ".csv":
            return csv.DictReader(io.StringIO(text)), meta
        return (json.loads(s) for s in text.splitlines() if s.strip()), meta
    from datasets import load_dataset
    from huggingface_hub import HfApi
    sha = HfApi().dataset_info(repo, revision=revision).sha
    if not sha:
        raise ValueError("Revisão ausente")
    return (r for cfg in configs for r in load_dataset(repo, cfg, split=split, revision=sha)), dict(
        repo=repo, configs=configs, revision=sha)


def field(row, key):
    raw = row[key]
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Campo inválido {key}")
    return raw.strip()


def numeric(value):
    # US thousands separators only. Do not interpret ordered pairs as decimals.
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", value):
        value = value.replace(",", "")
    if "," in value:
        return None
    return normalize(value, Item(id="numeric", question="?", answer="0"))


def convert(name, row, seed):
    key = {"math": "problem", "gpqa_diamond": "Question", "gsm_symbolic": "question"}[name]
    question = field(row, key)
    group = digest(" ".join(question.casefold().split()))
    args = dict(question=question, id=f"{name}-{group}", group=group)
    if name == "gpqa_diamond":
        gold = field(row, "Correct Answer")
        opts = [gold] + [field(row, f"Incorrect Answer {i}") for i in range(1, 4)]
        # Keep the four published positions, including repeated distractors.
        normalized = [" ".join(s.split()) for s in opts]
        if normalized[0] in normalized[1:]:
            raise ValueError("Gabarito repetido entre as alternativas incorretas")
        random.Random(digest([seed, group])).shuffle(opts)
        return Item(**args, answer="ABCD"[opts.index(gold)], options=opts,
                    area=row.get("High-level domain") or "general", difficulty="diamond")
    if name == "gsm_symbolic":
        if any(type(row[k]) is not int or row[k] < 0 for k in ("original_id", "id", "instance")):
            raise ValueError("IDs inválidos")
        args.update(group=f"gsm-original-{row['original_id']}",
                    id=f"gsm-{row['id']}-{row['instance']}")
        _, marker, value = field(row, "answer").rpartition("####")
        answer = numeric(value.strip()) if marker else None
        if answer is None:
            raise ValueError(f"Gabarito GSM inválido em {args['id']}")
        return Item(**args, answer=answer, area="arithmetic")
    solution = field(row, "solution")
    # Only one explicit, balanced final box. Multiple boxes may denote a tuple.
    if solution.count(r"\boxed{") != 1 or r"\fbox" in solution:
        return None
    tail = solution.split(r"\boxed{")[1]
    depth = 1
    for i, char in enumerate(tail):
        depth += (char == "{") - (char == "}")
        if depth == 0:
            answer = numeric(tail[:i].strip())
            if answer is not None:
                return Item(**args, answer=answer, area=field(row, "type"), difficulty="5")
            break
    return None


def prepare(name, rows, count, seed, excluded):
    stats = Counter()
    buckets = defaultdict(list)
    seen, ids = {}, set()
    for row in rows:
        stats["read"] += 1
        if name == "math" and field(row, "level") != "Level 5":
            stats["other_level"] += 1
            continue
        q = convert(name, row, seed)
        if q is None:
            stats["unsupported_gold"] += 1
            continue
        if name == "gpqa_diamond" and len({" ".join(s.split()) for s in q.options}) < 4:
            stats["repeated_distractors"] += 1
        if q.group in excluded:
            stats["excluded"] += 1
            continue
        key = " ".join(q.question.casefold().split())
        if key in seen:
            if seen[key] != (q.group, q.answer, q.options):
                raise ValueError(f"Duplicata inconsistente {q.id}")
            stats["duplicate"] += 1
            continue
        if q.id in ids:
            raise ValueError(f"ID repetido {q.id}")
        ids.add(q.id)
        seen[key] = (q.group, q.answer, q.options)
        buckets[q.group if name == "gsm_symbolic" else q.area].append(q)
    rng = random.Random(seed)
    keys = sorted(buckets)
    for k in keys:
        buckets[k].sort(key=lambda q: q.id)
        rng.shuffle(buckets[k])
    selected = []
    while keys and len(selected) < count:
        rng.shuffle(keys)
        for k in keys:
            selected.append(buckets[k].pop())
            if len(selected) == count:
                break
        keys = [k for k in keys if buckets[k]]
    if len(selected) != count or len({q.group for q in selected}) < 2:
        raise ValueError(f"Quantidade ou grupos insuficientes ({len(selected)}/{count}, {stats})")
    return selected, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=SOURCES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--count", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    args = parser.parse_args()
    out = args.output
    meta = out.with_suffix(".meta.json")
    if out.suffix != ".jsonl" or out.exists() or meta.exists():
        parser.error("Escolha um arquivo .jsonl novo")
    groups = {Item.model_validate_json(line).group for f in args.exclude
              for line in f.read_text().splitlines() if line.strip()}
    if None in groups:
        parser.error("Exclusão sem grupo")
    _, _, split, default = SOURCES[args.dataset]
    try:
        rows, origin = source(args.dataset, args.input, args.revision)
        items, stats = prepare(args.dataset, rows, default if args.count is None else args.count,
                               args.seed, groups)
    except FileNotFoundError as err:
        if args.input or "gated dataset" not in str(err):
            parser.error(str(err))
        page = f"https://huggingface.co/datasets/{SOURCES[args.dataset][0]}"
        code = getattr(getattr(err.__cause__, "response", None), "status_code", None)
        if code == 401 or "must be authenticated" in str(err):
            parser.error(f"Login necessário. Execute uvx --from huggingface_hub hf auth login e confira {page}")
        parser.error(f"Acesso negado. Confira a aprovação da sua conta em {page} "
                     "e a permissão de leitura do token para esse conjunto.")
    except (ImportError, KeyError, ValueError) as err:
        parser.error(str(err))
    data = "".join(q.model_dump_json()+"\n" for q in items).encode()
    info = dict(dataset=args.dataset, origin=origin, expected_source_split=split,
                seed=args.seed, count=len(items), stats=stats, excluded_groups=sorted(groups),
                groups=len({q.group for q in items}), areas=Counter(q.area for q in items),
                sha256=hashlib.sha256(data).hexdigest())
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        f.write(data)
    with meta.open("x") as f:
        f.write(encode(info)+"\n")
    print(encode(info))


if __name__ == "__main__":
    main()
