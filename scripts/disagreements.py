"""Compare the same disagreements across two output budgets, without rescoring."""
import json
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

from scripts.audit_baseline import NAMES, load_run, outcomes, write_csv


def classify(gold, votes):
    if not all(votes):
        return "incomplete", "invalid"
    if len(set(votes)) != 2:
        return ("unanimous" if len(set(votes)) == 1 else "three_distinct"), "other"
    for a,b in combinations(range(3),2):
        if votes[a] == votes[b]:
            category = "pair" if votes[a] == gold else "single" if gold in votes else "neither"
            return f"{NAMES[a]}+{NAMES[b]}", category


def flags(q):
    joined = ' '.join([q.question, *q.options])
    if re.search(r'previous (problem|exercise|question)', q.question, re.I):
        return "previous_problem"
    if re.search(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', joined):
        return "control_character"
    return ""


def run(root):
    new = root/"mmlu-pro-test-250-t2048"
    old_items, old = load_run(root/"mmlu-pro-test-250")
    items, current = load_run(new)
    if old_items != items:
        raise ValueError("Amostras divergentes")
    summary = {}
    cases, flagged, patterns = [], [], []
    for limit, calls in [(512, old), (2048, current)]:
        splits, affected = {}, {}
        sensitivity = {k:Counter() for k in ("all","without_previous_problem","without_flags")}
        for i,q in enumerate(items):
            v = [calls[m][i]["vote"] for m in NAMES]
            result = outcomes(q.answer, *v)
            who, hit = classify(q.answer, v)
            splits.setdefault(who, Counter())[hit] += 1
            tag = flags(q)
            for subset in sensitivity:
                if (subset == "without_flags" and tag) or (
                        subset == "without_previous_problem" and tag == "previous_problem"):
                    continue
                sensitivity[subset].update(dict(n=1, **result))
            if limit == 2048 and tag:
                flagged.append(dict(item=q.id, reason=tag, area=q.area, **result))
            if result["opportunity"] or result["loss"]:
                affected[q.id] = "loss" if result["loss"] else "gain" if result["gain"] else "missed"
            if limit == 2048:
                patterns.append(dict(item=q.id, pair=who, outcome=hit, flag=tag,
                                     **{m:vote for m,vote in zip(NAMES,v)}, gold=q.answer))
                if q.id in affected:
                    cases.append(dict(item=q.id, area=q.area, flag=tag, category=affected[q.id],
                        previous=summary[512]["affected"].get(q.id, "other"), gold=q.answer,
                        question=q.question, options=q.options, **{m:dict(vote=v[j],
                        content=calls[m][i]["content"]) for j,m in enumerate(NAMES)}))
        summary[limit] = dict(patterns=splits, affected=affected, sensitivity=sensitivity)
    out = new/"disagreements"
    out.mkdir(exist_ok=True)
    write_csv(out/"patterns.csv",patterns)
    write_csv(out/"flags.csv",flagged)
    (out/"cases.json").write_text(json.dumps(cases,ensure_ascii=False,indent=2))
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(len(cases), Counter((x["previous"],x["category"]) for x in cases))
    print(Counter((x["category"],x["area"]) for x in cases))
    print(summary[2048]["patterns"])


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[1]/"runs")
