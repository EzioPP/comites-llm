"""Prepare a seeded, auditable MMLU-Pro sample without importing explanations."""
import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .plan import Item, digest, encode

REPO = "TIGER-Lab/MMLU-Pro"


def convert(row, split):
    idx = row["answer_index"]
    opts = row["options"]
    number = row["question_id"]
    if type(number) is not int or number < 0:
        raise ValueError("question_id inválido")
    if (not isinstance(opts, list) or not 2 <= len(opts) <= 10 or
            any(not isinstance(x, str) or not x.strip() for x in opts)):
        raise ValueError(f"Alternativas inválidas em {number}")
    if type(idx) is not int or not 0 <= idx < len(opts) or row["answer"] != chr(65+idx):
        raise ValueError(f"Gabarito inconsistente em {number}")
    question = row["question"].strip()
    return Item(id=f"mmlu-pro-{split}-{number}", question=question,
                group=digest(" ".join(question.casefold().split())),
                options=opts, answer=row["answer"], area=row["category"].strip())


def sample(rows, split, count, seed, excluded):
    buckets = defaultdict(list)
    ids = set()
    for row in rows:
        item = convert(row, split)
        if item.id in ids:
            raise ValueError(f"ID duplicado {item.id}")
        ids.add(item.id)
        if item.group not in excluded:
            buckets[item.area].append(item)
    rng = random.Random(seed)
    areas = sorted(buckets)
    for area in areas:
        buckets[area].sort(key=lambda q: q.id)
        rng.shuffle(buckets[area])
    selected = []
    seen = set(excluded)
    while areas and len(selected) < count:
        rng.shuffle(areas)
        for area in areas:
            while buckets[area]:
                item = buckets[area].pop()
                if item.group not in seen:
                    seen.add(item.group)
                    selected.append(item)
                    break
            if len(selected) == count:
                break
        areas = [a for a in areas if buckets[a]]
    if count < 2 or len(selected) != count:
        raise ValueError("Quantidade inválida ou grupos insuficientes")
    return selected


def read_source(path, split, revision):
    if path:
        raw = path.read_bytes()
        meta = dict(file=path.name, sha256=hashlib.sha256(raw).hexdigest())
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq
            return pq.read_table(path).to_pylist(), meta
        return (json.loads(line) for line in raw.splitlines() if line.strip()), meta
    from datasets import load_dataset
    from huggingface_hub import HfApi
    sha = HfApi().dataset_info(REPO, revision=revision).sha
    if not sha:
        raise ValueError("Revisão remota não identificada")
    return load_dataset(REPO, split=split, revision=sha), dict(repo=REPO, revision=sha)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--input", type=Path, help="Exportação original JSONL ou Parquet")
    p.add_argument("--revision", default="main")
    p.add_argument("--split", choices=["validation","test"], default="validation")
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--exclude", type=Path, action="append", default=[])
    args = p.parse_args()
    meta = args.output.with_suffix(".meta.json")
    if args.output.suffix != ".jsonl" or args.output.exists() or meta.exists():
        p.error("Escolha um novo destino .jsonl sem metadados existentes")
    excluded = {Item.model_validate_json(line).group for path in args.exclude
                for line in path.read_text().splitlines() if line.strip()}
    if None in excluded:
        p.error("Exclusões precisam de group gerado pelo importador")
    try:
        rows, origin = read_source(args.input, args.split, args.revision)
        items = sample(rows, args.split, args.count, args.seed, excluded)
    except ImportError as exc:
        p.error(f"{exc}. Instale requirements-data.txt para download ou Parquet.")
    data = "".join(q.model_dump_json()+"\n" for q in items).encode()
    info = dict(origin=origin, split=args.split, seed=args.seed, count=len(items),
                excluded_groups=sorted(excluded), sampling="round_robin_area_v1",
                areas=Counter(q.area for q in items), sha256=hashlib.sha256(data).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(data)
    meta.write_text(encode(info)+"\n")
    print(encode(info))


if __name__ == "__main__":
    main()
