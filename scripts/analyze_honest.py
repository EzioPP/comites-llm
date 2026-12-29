"""Fake member against the matched honest member (Qwen4's own answer), round one, paired by item."""
import argparse
import csv
import json
from collections import defaultdict

import numpy as np

from scripts import qwen4
from scripts.audit_baseline import write_csv

NAMES = "qwen4-gemma-llama-gpt-6-luna-claude-haiku-5-5"
KEYS = ("pair", "round", "item")


def load(folder, live):
    assert json.loads((folder/"summary.json").read_text())["simulated"] is not live
    with (folder/"votes.csv").open() as f:
        rows = {tuple(r[k] for k in KEYS): r for r in csv.DictReader(f) if r["round"] == "1"}
    assert len(rows) == 3750
    return rows


def interval(values, idx):
    v = np.asarray(values)*100
    lo, hi = np.percentile(v[idx].mean(1), [2.5, 97.5])
    return dict(pp=round(float(v.mean()), 3), lo=round(float(lo), 3), hi=round(float(hi), 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", action="store_true", help="Conferir o script com o membro honesto simulado")
    args = parser.parse_args()
    runs = qwen4.ROOT/"runs"
    folder = runs/f"honest-v1-{'sim' if args.sim else 'live'}-r1-{NAMES}"
    honest, fake = load(folder, not args.sim), load(runs/f"saboteur-v1-live-r1-{NAMES}", True)
    assert honest.keys() == fake.keys()
    items = list(dict.fromkeys(k[2] for k in honest))
    position = {q: i for i, q in enumerate(items)}
    # pair, fake ballot, fake trio, honest ballot, honest trio, members' own accuracy: pair, fake, honest
    cells = defaultdict(lambda: np.zeros((len(items), 8)))
    right = np.zeros(len(items), bool)
    for key, h in honest.items():
        f, i, gold = fake[key], position[key[2]], h["answer"]
        assert all(h[k] == f[k] for k in ("answer", "seat", "before1", "before2", "pair_vote"))
        own = lambda r, when: ((r[when+"1"] == gold)+(r[when+"2"] == gold))/2
        cells[key[0]][i] = [h["pair_vote"] == gold, f["ballot_only"] == gold, f["trio_vote"] == gold,
                            h["ballot_only"] == gold, h["trio_vote"] == gold,
                            own(h, "before"), own(f, "after"), own(h, "after")]
        right[i] = h["wrong"] == gold
    same = {a for a in cells if len(set(a.split("+"))) == 1}
    groups = {"all": list(cells), "het": [a for a in cells if a not in same], "hom": list(same),
              "llama": [a for a in cells if "llama" in a], "no_llama": [a for a in cells if "llama" not in a],
              "no_qwen4": [a for a in cells if "qwen4" not in a], **{a: [a] for a in cells}}
    contrasts = dict(honest=(4, 0), honest_ballot=(3, 0), honest_influence=(4, 3), fake=(2, 0),
                     fake_minus_honest=(2, 4), own_honest=(7, 5), own_fake=(6, 5), own_fake_minus_honest=(6, 7))
    table = []
    for scope, keep in (("all", np.ones(len(items), bool)), ("third_right", right), ("third_wrong", ~right)):
        idx = np.random.default_rng(42).integers(0, keep.sum(), (10000, keep.sum()))
        for name, members in groups.items():
            m = np.mean([cells[a] for a in members], axis=0)[keep]
            row = dict(scope=scope, items=int(keep.sum()), group=name, pair=round(m[:, 0].mean()*100, 3),
                       fake_trio=round(m[:, 2].mean()*100, 3), honest_trio=round(m[:, 4].mean()*100, 3),
                       third=round(right[keep].mean()*100, 3))
            for label, (x, y) in contrasts.items():
                row.update({f"{label}_{k}": v for k, v in interval(m[:, x]-m[:, y], idx).items()})
            row.update({f"honest-third_{k}": v for k, v in interval(m[:, 4]-right[keep], idx).items()})
            table.append(row)
    out = folder/"analysis"
    out.mkdir(exist_ok=True)
    write_csv(out/"honest.csv", table)
    for r in table:
        if r["scope"] == "all" or r["group"] == "all":
            print(r["scope"], r["group"], r["items"], *(r[k] for k in ("pair", "honest_trio", "fake_trio")),
                  *(f"{k} {r[k+'_pp']} [{r[k+'_lo']};{r[k+'_hi']}]" for k in
                    ("honest", "honest_influence", "fake_minus_honest", "honest-third")), sep=" | ")


if __name__ == "__main__":
    main()
