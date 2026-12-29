"""Run GSM-Symbolic by default or use --remaining for the other local baselines."""
import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, wait
from threading import Event
from urllib.error import HTTPError

from harness.providers import finish_reason
from harness.analysis import extract
from scripts.audit_baseline import load_run
from scripts.baseline import MAX_TOKENS
from scripts.individual import CHOICE, NUMBER, sample
from scripts.remote_smoke import ROOT, MODELS, ask, credentials, http_diagnostic
from scripts.tune_mmlu import save


def record(q, model, text, usage, finish, seconds, source):
    answer = extract(text, q)
    return dict(item=q.id, area=q.area, model=model, seconds=seconds,
                prompt=usage["input_tokens"], generated=usage["output_tokens"],
                usage=usage, finish=finish, answer=answer,
                correct=finish == "stop" and answer == q.answer, content=text, source=source)


def collect(folder, items, sha, smoke, model, key, stop=None):
    path = folder/model/"benchmark.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    system = CHOICE if items[0].options else NUMBER
    config = dict(model=model, sample_sha256=sha, prompt=system, max_tokens=MAX_TOKENS,
                  temperature=None, seed_start=None, extractor="choice-v3" if items[0].options else "rational-v1")
    report = json.loads(path.read_text()) if path.exists() else dict(config=config, calls=[])
    calls = report["calls"]
    if report["config"] != config or [c["item"] for c in calls] != [q.id for q in items[:len(calls)]]:
        raise ValueError(f"Cache incompatível para {model}")
    print(f"{model}: {len(calls)}/{len(items)} salvas", flush=True)
    for i in range(len(calls), len(items)):
        if stop is not None and stop.is_set():
            break
        q = items[i]
        cached = smoke/model/f"{i}.json" if smoke else None
        if i < 10 and cached and cached.exists():
            r = json.loads(cached.read_text())
            # Smoke outputs predate stop metadata. Only import complete numeric
            # answers strictly below the cap and flag the inferred stop.
            if ((r["id"], r["model"], r["prompt"], r["expected"]) != (q.id, model, NUMBER, q.answer)
                    or r["usage"]["output_tokens"] >= MAX_TOKENS or extract(r["response"], q) is None):
                raise ValueError(f"Resposta anterior incompatível em {cached}")
            call = record(q, model, r["response"], r["usage"], "stop", None, "smoke-inferred-stop")
        else:
            if not key:
                print(model, "chave ausente")
                break
            start = time.monotonic()
            try:
                options = [f"{chr(65+j)}. {label}" for j, label in enumerate(q.options)]
                question = "\n".join([q.question, *options])
                text, data = ask(model, key, question, system=system)
            except HTTPError as exc:
                with exc:
                    print(model, q.id, http_diagnostic(exc), flush=True)
                break
            except OSError as exc:
                print(model, q.id, str(exc), flush=True)
                break
            call = record(q, data["model"], text, data["usage"], finish_reason(data),
                          time.monotonic()-start, "api")
        calls.append(call)
        save(path, report)
        print(f"{model}: {len(calls)}/{len(items)} salvas", flush=True)
    n = len(calls)
    correct = sum(c["correct"] for c in calls)
    valid = sum(c["answer"] is not None and c["finish"] == "stop" for c in calls)
    return dict(n=n, correct=correct, wrong=valid-correct, invalid=n-valid,
                truncated=sum(c["finish"] == "length" for c in calls),
                accuracy=correct/n if n else None)


DATASETS = {
    "gsm_symbolic": ("individual-gsm-t2048", "gsm", 250),
    "mmlu_pro": ("mmlu-pro-test-250-t2048", "mmlu-pro-test-250", 250),
    "math": ("individual-math5-rational-t2048", "math5-rational", 250),
    "gpqa_diamond": ("individual-gpqa-t2048", "gpqa", 198),
}


def run(dataset):
    source, label, count = DATASETS[dataset]
    baseline = ROOT/"runs"/source
    items, _ = load_run(baseline)
    multiple = dataset in ("mmlu_pro", "gpqa_diamond")
    if len(items) != count or any(bool(q.options) != multiple for q in items):
        raise ValueError(f"Amostra incompatível para {dataset}")
    smoke = None
    if dataset == "gsm_symbolic":
        original, meta = sample(ROOT, dataset)
        if items != original:
            raise ValueError("Amostra diferente da avaliação local")
        smoke = ROOT/"runs"/"remote-smoke"/meta["sha256"]
    print(dataset, count, "questões por modelo", flush=True)
    raw = (baseline/"sample.json").read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    folder = ROOT/"runs"/f"remote-{label}-t2048"
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = folder/"sample.json"
    if snapshot.exists() and snapshot.read_bytes() != raw:
        raise ValueError("Amostra remota divergente")
    if not snapshot.exists():
        snapshot.write_bytes(raw)
    keys = credentials()
    stop = Event()
    with ThreadPoolExecutor(2) as pool:
        jobs = {model: pool.submit(collect, folder, items, sha, smoke, model, keys[name], stop)
                for name, model in MODELS.items()}
        try:
            wait(jobs.values())
        except KeyboardInterrupt:
            stop.set()
            print("\nInterrompendo após salvar as chamadas em andamento.", flush=True)
        results = {model: job.result() for model, job in jobs.items()}
    complete = all(r["n"] == len(items) for r in results.values())
    save(folder/"summary.json", dict(dataset=dataset, sample_sha256=sha,
         max_tokens=MAX_TOKENS, complete=complete, models=results))
    for model, result in results.items():
        print(model, result)
    if stop.is_set():
        print("Para retomar, repita o comando anterior.")
        return 130
    return int(not complete)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--remaining", action="store_true", help="MMLU-Pro, MATH e GPQA")
    group.add_argument("--dataset", choices=DATASETS, default="gsm_symbolic")
    args = parser.parse_args(argv)
    datasets = [d for d in DATASETS if d != "gsm_symbolic"] if args.remaining else [args.dataset]
    for dataset in datasets:
        status = run(dataset)
        if status:
            return status
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
