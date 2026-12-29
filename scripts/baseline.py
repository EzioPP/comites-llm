"""Run the three individual MMLU-Pro baselines on a shared test sample."""
import hashlib
import json
import math
import socket
import subprocess
import time
from collections import Counter
from email.utils import parsedate_to_datetime

from harness.mmlu import sample
from harness.plan import Item
from scripts import qwen4
from scripts.pilot_models import prepare
from scripts.tune_mmlu import SOURCE, measure, questions, save

PROFILES = {"qwen4": "9g-2", "llama": "llama", "gemma": "gemma"}
COUNT = 250
MAX_TOKENS = 2048
TEST = SOURCE.replace("split=validation", "split=test")


def retry_delay(header, attempt):
    if header.isdecimal():
        return max(1, int(header))
    if header:
        try:
            return max(1, math.ceil(parsedate_to_datetime(header).timestamp() - time.time()))
        except (ValueError, TypeError, OverflowError):
            pass
    return min(60 * 2**attempt, 300)


def fetch_page(url):
    for attempt in range(9):
        try:
            raw = subprocess.check_output([
                "curl", "-sSL", "--max-time", "90", "-w",
                "\n%{response_code}\n%header{retry-after}", url])
            body, code, header = raw.rsplit(b"\n", 2)
            status = int(code)
            if status == 200:
                return json.loads(body)
            reason = f"HTTP {status}"
            if status not in (408, 429, 500, 502, 503, 504):
                raise SystemExit(f"{reason} ao buscar {url}")
            delay = retry_delay(header.decode().strip(), attempt)
        except subprocess.CalledProcessError as exc:
            reason = f"curl {exc.returncode}"
            delay = min(5 * 2**attempt, 60)
        if attempt == 8:
            raise SystemExit(f"{reason}. Páginas salvas. Repita python -m scripts.baseline para retomar.")
        print(f"{reason}. Nova tentativa em {delay} s.", flush=True)
        time.sleep(delay)


def download(cache):
    cache.mkdir(exist_ok=True)
    rows = []
    total = None
    requested = False
    while total is None or len(rows) < total:
        offset = len(rows)
        url = TEST.replace("offset=0", f"offset={offset}")
        path = cache/f"{offset:06d}.json"
        cached = path.exists()
        if cached:
            page = json.loads(path.read_bytes())
            if page["url"] != url:
                raise ValueError(f"Origem incompatível em {path}")
        else:
            if requested:
                time.sleep(2)
            elif offset:
                print(f"Retomando MMLU-Pro em {offset}/{total}", flush=True)
            requested = True
            page = fetch_page(url)
        if total is None:
            total = page["num_rows_total"]
        if total != page["num_rows_total"] or not page["rows"] or offset + len(page["rows"]) > total:
            raise ValueError("Divisão de teste incompleta")
        for entry in page["rows"]:
            if entry["row_idx"] != len(rows) or set(entry.get("truncated_cells") or []) - {"cot_content"}:
                raise ValueError("Página fora de ordem ou truncada")
            row = entry["row"]
            rows.append({k: row[k] for k in ("question_id", "question", "category",
                                              "options", "answer", "answer_index")})
        if not cached:
            save(path, dict(url=url, num_rows_total=total, rows=[
                dict(row_idx=i, row=r) for i, r in enumerate(rows[offset:], offset)]))
            print(f"MMLU-Pro {len(rows)}/{total}", flush=True)
    return rows


def dataset(folder, excluded):
    path = folder/"sample.json"
    if not path.exists():
        rows = download(folder/"pages")
        items = sample(rows, "test", COUNT, 42, excluded)
        save(path, dict(source=TEST, seed=42, excluded=sorted(excluded),
                        source_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
                        areas=Counter(q.area for q in items), items=[q.model_dump() for q in items]))
    raw = path.read_bytes()
    items = [Item.model_validate(row) for row in json.loads(raw)["items"]]
    groups = {q.group for q in items}
    if (len(items) != COUNT or len(groups) != COUNT or groups & excluded
            or len({q.id for q in items}) != COUNT
            or any(not q.id.startswith("mmlu-pro-test-") for q in items)):
        raise ValueError("Amostra incompatível")
    return items, hashlib.sha256(raw).hexdigest()


def collect(folder, name, items, sha, revision, version, activate, *, system=None, concurrency=2):
    path = folder/name/"benchmark.json"
    path.parent.mkdir(exist_ok=True)
    config = dict(model=name, revision=revision, profile=PROFILES[name], server=version,
                  sample_sha256=sha, temperature=0, seed_start=42, max_tokens=MAX_TOKENS,
                  concurrency=concurrency, prompt=system or "tune_mmlu",
                  extractor="choice-v3" if items[0].options else "rational-v1")
    report = json.loads(path.read_text()) if path.exists() else dict(config=config, calls=[])
    calls = report["calls"]
    if report["config"] != config or [x["item"] for x in calls] != [q.id for q in items[:len(calls)]]:
        raise ValueError(f"Cache incompatível para {name}")
    if len(calls) < len(items):
        with activate() as (_, command, _):
            report["command"] = command
            for i in range(len(calls), len(items), concurrency):
                batch = measure(concurrency, items[i:i+concurrency], qwen4.api, qwen4.URL, name,
                                offset=i, max_tokens=MAX_TOKENS, system=system)
                calls.extend(batch["calls"])
                save(path, report)
                print(f"{name} {len(calls)}/{len(items)}", flush=True)
    correct = sum(c["correct"] for c in calls)
    valid = sum(c["answer"] is not None and c["finish"] == "stop" for c in calls)
    return dict(n=len(calls), correct=correct, wrong=valid-correct, invalid=len(calls)-valid,
                truncated=sum(c["finish"] == "length" for c in calls), accuracy=correct/len(calls))


def main():
    folder = qwen4.ROOT/"runs"/"mmlu-pro-test-250"
    folder.mkdir(parents=True, exist_ok=True)
    validation, validation_sha = questions(qwen4.ROOT, qwen4.api)
    items, sha = dataset(folder, {q.group for q in validation})
    original = folder/"summary.json"
    if original.exists() and json.loads(original.read_text())["sample_sha256"] != sha:
        raise ValueError("A amostra difere da coleta anterior")
    if "CUDA0:" not in qwen4.output("llama-server", "--list-devices"):
        raise SystemExit("CUDA indisponível. Execute no host com a GPU.")
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", 18084)) == 0:
            raise SystemExit("Porta 18084 ocupada")
    version = qwen4.output("llama-server", "--version")
    models = {name: qwen4.weights() if name == "qwen4" else prepare(name) for name in PROFILES}
    for label, batch, fingerprint, source in [
        ("validation-28", validation, validation_sha, qwen4.ROOT/"data"/"mmlu-tune-validation.json"),
        ("test-250", items, sha, folder/"sample.json"),
    ]:
        output = folder.parent/f"mmlu-pro-{label}-t{MAX_TOKENS}"
        output.mkdir(exist_ok=True)
        snapshot = output/"sample.json"
        raw = source.read_bytes()
        if hashlib.sha256(raw).hexdigest() != fingerprint or (snapshot.exists() and snapshot.read_bytes() != raw):
            raise ValueError(f"Amostra incompatível em {output}")
        if not snapshot.exists():
            save_snapshot = snapshot.with_suffix(".tmp")
            save_snapshot.write_bytes(raw)
            save_snapshot.replace(snapshot)
        print(label, MAX_TOKENS, "tokens de saída", flush=True)
        results = {}
        for name, profile in PROFILES.items():
            model, revision = models[name]
            results[name] = collect(output, name, batch, fingerprint, revision, version,
                                    lambda: qwen4.serving(output/name, profile, model, name))
            save(output/"summary.json", dict(sample_sha256=fingerprint, max_tokens=MAX_TOKENS,
                                             models=results))
            print(name, results[name], flush=True)
        print(output/"summary.json")


if __name__ == "__main__":
    main()
