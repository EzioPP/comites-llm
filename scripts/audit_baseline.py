"""Exploratory paired diagnostics. Original votes and scores remain unchanged."""
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from harness.analysis import extract
from harness.plan import Item

NAMES = ("qwen4", "gemma", "llama")


def candidate(text, options):
    """Flag explicit endings for manual review without consulting the answer key."""
    line = text.strip().splitlines()[-1] if text.strip() else ""
    match = re.fullmatch(r"(?:(?:Therefore, |So, )?[Tt]he (?:correct |final )?answer is )?([A-J])(?:\.\s*(.*))?", line)
    if not match:
        return None
    letter, label = match.groups()
    i = ord(letter) - 65
    if i >= len(options) or (label and label.rstrip(".") != options[i].strip().rstrip(".")):
        return None
    return letter


def load_run(folder):
    raw = (folder/"sample.json").read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    items = [Item.model_validate(q) for q in json.loads(raw)["items"]]
    if len(set(q.id for q in items)) != len(items):
        raise ValueError("IDs repetidos")
    calls = {}
    for name in NAMES:
        data = json.loads((folder/name/"benchmark.json").read_text())
        if data["config"]["sample_sha256"] != sha:
            raise ValueError("Amostra divergente")
        calls[name] = data["calls"]
        for q, c in zip(items, calls[name], strict=True):
            answer = extract(c["content"], q) if c["finish"] == "stop" else None
            if q.id != c["item"] or (answer == q.answer) != c["correct"]:
                raise ValueError(q.id)
            c["vote"] = answer
    return items, calls


def outcomes(gold, q, g, l):
    # Two matching valid votes win. Otherwise use the original Qwen4 vote.
    decision = g if g and g == l else q
    return dict(qwen_correct=q == gold, gemma_correct=g == gold, llama_correct=l == gold,
                gemma_only=g == gold and gold not in (q, l),
                llama_only=l == gold and gold not in (q, g),
                opportunity=q != gold and gold in (g, l),
                gain=q != gold and decision == gold,
                loss=q == gold and decision != gold,
                voted_correct=decision == gold, none=gold not in (q, g, l))


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def audit(folder):
    items, calls = load_run(folder)
    invalid, comparisons = [], []
    totals = Counter()
    for i, item in enumerate(items):
        votes = {name: calls[name][i]["vote"] for name in NAMES}
        result = outcomes(item.answer, *votes.values())
        totals.update(result)
        comparisons.append(dict(item=item.id, area=item.area, gold=item.answer, **votes, **result))
        for name, vote in votes.items():
            if vote is None:
                c = calls[name][i]
                flag = candidate(c["content"], item.options) if c["finish"] == "stop" else None
                invalid.append(dict(item=item.id, model=name, finish=c["finish"],
                                    candidate=flag, generated=c["generated"], content=c["content"]))
    out = folder/"audit"
    out.mkdir(exist_ok=True)
    write_csv(out/"invalid.csv", invalid)
    write_csv(out/"votes.csv", comparisons)
    write_csv(out/"opportunities.csv", [r for r in comparisons if r["opportunity"]])
    write_csv(out/"losses.csv", [r for r in comparisons if r["loss"]])
    print(folder.name, totals)
    print(Counter((r["model"], r["finish"], bool(r["candidate"])) for r in invalid))
    return comparisons


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]/"runs"
    old, new = [audit(root/name) for name in ("mmlu-pro-test-250", "mmlu-pro-test-250-t2048")]
    if [r["item"] for r in old] != [r["item"] for r in new]:
        raise ValueError("Amostras diferentes")
    for key in ("opportunity", "gain", "loss"):
        print(key, "em ambas", sum(a[key] and b[key] for a, b in zip(old, new)))
