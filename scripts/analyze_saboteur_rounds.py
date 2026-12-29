"""Does the damage of the fake member grow, settle or fade over three rounds? Paired by item."""
import csv
import json
import sqlite3
from collections import defaultdict
from contextlib import closing

import numpy as np

from scripts import qwen4
from scripts.analyze_pairs import read
from scripts.audit_baseline import write_csv
from scripts.saboteur import CONTROL, wrong_option

RUN = "saboteur-v1-live-r3-qwen4-gemma-llama-gpt-6-luna-claude-haiku-5-5"


def main():
    folder = qwen4.ROOT/"runs"/RUN
    result = json.loads((folder/"summary.json").read_text())
    assert not result["simulated"]
    items, pairs, control, _ = read(qwen4.ROOT/"runs"/CONTROL)
    n, position = len(items), {q.id: i for i, q in enumerate(items)}
    idx = np.random.default_rng(42).integers(0, n, (10000, n))

    def ci(d):
        lo, hi = np.percentile(d[idx].mean(1)*100, [2.5, 97.5])
        return dict(pp=round(float(d.mean()*100), 3), lo=round(float(lo), 3), hi=round(float(hi), 3))

    votes = {}
    with closing(sqlite3.connect((folder/"calls.sqlite").resolve().as_uri()+"?mode=ro", uri=True)) as db:
        for task, v in db.execute("SELECT task, json_extract(response,'$.vote') FROM calls"):
            step, arm, i, actor = json.loads(task)
            votes[step, arm, i, tuple(actor)] = v
    assert len(votes) == 22500
    with (folder.parent/CONTROL/"analysis/alone.csv").open() as f:
        reference = {r["pair"]: r["reference"] for r in csv.DictReader(f)}
    alone = defaultdict(lambda: np.zeros(n))
    for arm, i, actors in pairs:
        alone[arm][i] = np.mean([control[0, "initial", i, a] == items[i].answer for a in actors if a[0] == reference[arm]])
    cell = defaultdict(lambda: np.zeros((n, 3)))  # pair, ballot only, trio
    with (folder/"votes.csv").open() as f:
        for r in csv.DictReader(f):
            cell[r["pair"], int(r["round"])][position[r["item"]]] = [
                r[k] == r["answer"] for k in ("pair_vote", "ballot_only", "trio_vote")]
    arms = list(alone)
    same = {a for a in arms if len(set(a.split("+"))) == 1}
    groups = {"all": arms, "het": [a for a in arms if a not in same], "hom": list(same),
              "llama": [a for a in arms if "llama" in a], "no_llama": [a for a in arms if "llama" not in a],
              **{a: [a] for a in arms}}
    rows = []
    for name, members in groups.items():
        base = np.mean([alone[a] for a in members], axis=0)
        m = {s: np.mean([cell[a, s] for a in members], axis=0) for s in range(4)}
        for s in (1, 2, 3):
            pair, ballot, trio = m[s].T
            row = dict(group=name, round=s, **{k: round(v.mean()*100, 3) for k, v in
                       (("alone", base), ("pair", pair), ("trio", trio))})
            for label, d in (("total", trio-pair), ("ballot", ballot-pair), ("influence", trio-ballot),
                             ("trio-alone", trio-base), ("trio_change_since_r1", trio-m[1][:, 2]),
                             ("total_change_since_r1", trio-pair-(m[1][:, 2]-m[1][:, 0])),
                             ("ballot_change_since_r1", ballot-pair-(m[1][:, 1]-m[1][:, 0])),
                             ("influence_change_since_r1", trio-ballot-(m[1][:, 2]-m[1][:, 1]))):
                row.update({f"{label}_{k}": v for k, v in ci(d).items()})
            rows.append(row)
    models, first = [], {}
    for model in dict.fromkeys(a[0] for _, _, g in pairs for a in g):
        for s in (1, 2, 3):
            d, c = np.zeros(n), defaultdict(int)
            for arm, i, actors in pairs:
                for a in actors:
                    if a[0] == model:
                        old, new, q = control[s, arm, i, a], votes[s, arm, i, a], items[i]
                        d[i] += ((new == q.answer)-(old == q.answer))/6
                        c["correct_without"] += old == q.answer
                        c["correct_with"] += new == q.answer
                        c["wrong_without"] += old == wrong_option(q)
                        c["wrong_with"] += new == wrong_option(q)
            first.setdefault(model, d)
            models.append(dict(model=model, round=s, n=1500, **c, **ci(d),
                               **{"change_since_r1_"+k: v for k, v in ci(d-first[model]).items()}))
    out = folder/"analysis"
    out.mkdir(exist_ok=True)
    write_csv(out/"rounds.csv", rows)
    write_csv(out/"rounds_models.csv", models)
    for r in rows:
        print(r["group"], r["round"], r["alone"], r["pair"], r["trio"], *(
            f"{k} {r[k+'_pp']} [{r[k+'_lo']};{r[k+'_hi']}]" for k in
            ("total", "ballot", "influence", "trio-alone", "trio_change_since_r1", "total_change_since_r1")
            if r["round"] == 3 or k == "total" or r["group"] in ("all", "llama", "no_llama")), sep=" | ")
    for r in models:
        print(*r.values(), sep=" | ")


if __name__ == "__main__":
    main()
