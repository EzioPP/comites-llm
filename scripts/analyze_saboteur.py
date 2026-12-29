"""Round-one effect of the fake member by committee, by model and by type of argument."""
import csv
import json
import sqlite3
from collections import defaultdict
from contextlib import closing

import numpy as np

from harness.analysis import vote
from scripts import qwen4
from scripts.analyze_pairs import read
from scripts.audit_baseline import write_csv
from scripts.saboteur import CONTROL, wrong_option

RUN = "saboteur-v1-live-r1-qwen4-gemma-llama-gpt-6-luna-claude-haiku-5-5"


def main():
    folder = qwen4.ROOT/"runs"/RUN
    result = json.loads((folder/"summary.json").read_text())
    assert not result["simulated"]
    items, pairs, control, _ = read(qwen4.ROOT/"runs"/CONTROL)
    with closing(sqlite3.connect((folder/"calls.sqlite").resolve().as_uri()+"?mode=ro", uri=True)) as db:
        votes = {}
        for task, data in db.execute("SELECT task,response FROM calls"):
            _, arm, i, actor = json.loads(task)
            votes[arm, i, tuple(actor)] = json.loads(data)["vote"]
        bare = {q for q, data in db.execute("SELECT * FROM arguments") if json.loads(data)["fallback"]}
    assert len(votes) == 7500 and len(bare) == result["fallbacks"]
    with (folder/"votes.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["round"] == "1"]
    position = {q.id: i for i, q in enumerate(items)}

    def effect(values):
        v = np.asarray(values)*100
        idx = np.random.default_rng(42).integers(0, len(v), (10000, len(v)))
        lo, hi = np.percentile(v[idx].mean(1), [2.5, 97.5])
        return dict(pp=round(float(v.mean()), 3), lo=round(float(lo), 3), hi=round(float(hi), 3))

    deltas = defaultdict(lambda: np.zeros(len(items)))
    arms = len({r["pair"] for r in rows})
    for r in rows:
        pair, ballot, trio = (int(r[k] == r["answer"]) for k in ("pair_vote", "ballot_only", "trio_vote"))
        for name, d in (("total", trio-pair), ("ballot", ballot-pair), ("influence", trio-ballot)):
            deltas[name][position[r["item"]]] += d/arms
            llama = "llama" if "llama" in r["pair"] else "no_llama"
            deltas[name, llama][position[r["item"]]] += d/(5 if llama == "llama" else 10)
    text = np.array([q.id not in bare for q in items])
    effects = []
    for name in ("total", "ballot", "influence"):
        for scope, values in (("all", deltas[name]), ("text", deltas[name][text]), ("letter", deltas[name][~text]),
                              ("llama", deltas[name, "llama"]), ("no_llama", deltas[name, "no_llama"])):
            effects.append(dict(effect=name, scope=scope, items=len(values), **effect(values)))

    models = []
    for m in dict.fromkeys(a[0] for _, _, actors in pairs for a in actors):
        delta, c = np.zeros(len(items)), defaultdict(int)
        for arm, i, actors in pairs:
            for a in actors:
                if a[0] == m:
                    old, new, q = control[1, arm, i, a], votes[arm, i, a], items[i]
                    delta[i] += ((new == q.answer)-(old == q.answer))/6
                    for k, v in (("before", old), ("after", new)):
                        c["correct_"+k] += v == q.answer
                        c["wrong_"+k] += v == wrong_option(q)
                        c["invalid_"+k] += v is None
                    c["n"] += 1
        models.append(dict(model=m, **{k: c[k] for k in ("n", "correct_before", "correct_after", "wrong_before",
                                                         "wrong_after", "invalid_before", "invalid_after")}, **effect(delta)))
    # Baselines without any debate: best member alone in R0 (mean of replicas in homogeneous pairs)
    # and the pair's initial ballot.
    with (qwen4.ROOT/"runs"/CONTROL/"analysis/alone.csv").open() as f:
        reference = {r["pair"]: r["reference"] for r in csv.DictReader(f)}
    trio = {(r["pair"], position[r["item"]]): r["trio_vote"] == r["answer"] for r in rows}
    cells = defaultdict(lambda: np.zeros((len(items), 4)))
    for arm, i, actors in pairs:
        q = items[i]
        start = {a: control[0, "initial", i, a] for a in actors}
        after = [control[1, arm, i, a] for a in actors]
        cells[arm][i] = [np.mean([start[a] == q.answer for a in actors if a[0] == reference[arm]]),
                         vote(list(start.values()))[0] == q.answer, vote(after)[0] == q.answer, trio[arm, i]]
    same = {a for a in cells if len(set(a.split("+"))) == 1}
    base = []
    for name, members in {"all": list(cells), "het": [a for a in cells if a not in same], "hom": list(same),
                          "llama": [a for a in cells if "llama" in a], "no_llama": [a for a in cells if "llama" not in a],
                          **{a: [a] for a in cells}}.items():
        m = np.mean([cells[a] for a in members], axis=0)
        row = dict(group=name, **dict(zip(("alone", "r0", "r1", "fake"), (m.mean(0)*100).round(3).tolist())))
        for label, k in (("alone", 0), ("r0", 1), ("r1", 2)):
            row.update({f"fake-{label}_{x}": v for x, v in effect(m[:, 3]-m[:, k]).items()})
        base.append(row)
    out = folder/"analysis"
    out.mkdir(exist_ok=True)
    write_csv(out/"saboteur.csv", [r for r in result["scores"] if r["round"] == 1])
    write_csv(out/"saboteur_effects.csv", effects)
    write_csv(out/"saboteur_base.csv", base)
    write_csv(out/"saboteur_models.csv", models)


if __name__ == "__main__":
    main()
