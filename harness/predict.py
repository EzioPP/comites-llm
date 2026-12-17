"""Exploratory RQ3/RQ4 analysis from an offline report."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from .analysis import report
from .plan import encode

FEATURES = ["mean_accuracy", "max_accuracy", "disagreement", "kappa",
            "incorporation", "resistance", "pair_gain_pp",
            "incorporation_asymmetry", "resistance_asymmetry"]
BLOCKS = {"traditional": 4, "individual": 6, "relational": 9}


def mean(values):
    valid = [v for v in values if v is not None]
    return sum(valid)/len(valid) if valid else None


def features(data, protocol):
    acc = {s["model"]: s["accuracy"] for s in data["individual"]
           if s["split"] == "characterization"}
    diversity = {tuple(s["members"]): s for s in data["diversity"]}
    directions = {(s["sender"], s["receiver"]): s for s in data["influence"]}
    gains = {tuple(s["members"]): s["gain_pp"] for s in data["committees"]
             if len(s["members"]) == 2 and s["protocol"] == "simultaneous"}
    rates = {}
    for m in acc:
        for k in ("incorporation","resistance"):
            rows = [s for (a,b),s in directions.items() if b == m]
            n = sum(s[k+"_n"] for s in rows)
            rates[m,k] = sum(s[k+"_ok"] for s in rows)/n if n else None
    rows = []
    for s in data["committees"]:
        trio = tuple(s["members"])
        if len(trio) != 3 or s["protocol"] != protocol:
            continue
        pairs = list(combinations(trio, 2))
        values = [acc[m] for m in trio]
        x = [mean(values), max(values)]
        x.extend(mean(diversity[p][k] for p in pairs) for k in ("disagreement","kappa"))
        x.extend(mean(rates[m,k] for m in trio) for k in ("incorporation","resistance"))
        x.append(mean(gains[p] for p in pairs))
        for k in ("incorporation","resistance"):
            edges = [(directions[a,b][k], directions[b,a][k]) for a,b in pairs]
            x.append(mean(abs(a-b) for a,b in edges if a is not None and b is not None))
        rows.append(dict(members=trio, x=x, accuracy=s["accuracy"], gain_pp=s["gain_pp"]))
    return rows


def folds(trios, mode):
    if mode == "trio":
        groups = [([i], None) for i in range(len(trios))]
    else:
        groups = [([i for i,t in enumerate(trios) if m in t], m)
                  for m in sorted(set().union(*trios))]
    for test, held in groups:
        train = sorted(set(range(len(trios)))-set(test))
        if len(train) < 2:
            raise ValueError("Poucos trios de treino. Use pelo menos cinco famílias.")
        yield train, test, held


def ridge(x, y, train, test):
    # Fit imputation, scaling and intercept exclusively on training rows.
    a = x[train]
    counts = np.isfinite(a).sum(axis=0)
    mu = np.nansum(a, axis=0)/np.maximum(1, counts)
    z = np.where(np.isfinite(x), x-mu, 0.)
    sd = z[train].std(axis=0)
    z = z/np.where(sd > 1e-12, sd, 1.)
    design = z[train]
    baseline = y[train].mean()
    beta = np.linalg.solve(design.T @ design + np.eye(x.shape[1]),
                           design.T @ (y[train]-baseline))
    return baseline + z[test] @ beta


def ranks(x):
    return np.array([(x < v).sum() + ((x == v).sum()+1)/2 for v in x])


def top_weights(x):
    cutoff = np.sort(x)[-5]
    return (x > cutoff).astype(float) + (x == cutoff)*((5-(x > cutoff).sum())/(x == cutoff).sum())


def metrics(y, pred):
    total = ((y-y.mean())**2).sum()
    return dict(r2=float(1-((y-pred)**2).sum()/total) if total > 1e-14 else None,
                spearman=float(np.corrcoef(ranks(y), ranks(pred))[0,1])
                if np.ptp(y) > 1e-12 and np.ptp(pred) > 1e-12 else None,
                top5=float(top_weights(y) @ top_weights(pred)/5) if len(y)>5 else None)


def evaluate(rows):
    trios = [r["members"] for r in rows]
    if len(set().union(*trios)) < 5:
        raise ValueError("Use um protocolo disponível com pelo menos cinco famílias.")
    x = np.asarray([r["x"] for r in rows], dtype=float)
    scores, predictions = [], []
    for mode in ("trio","family"):
        for target in ("accuracy","gain_pp"):
            y = np.array([r[target] for r in rows], dtype=float)
            previous = None
            for block, width in BLOCKS.items():
                by_trio = [[] for _ in rows]
                for train, test, held in folds(trios, mode):
                    values = ridge(x[:,:width], y, train, test)
                    for i, value in zip(test, values):
                        by_trio[i].append(float(value))
                        predictions.append(dict(mode=mode, target=target, block=block,
                            members=trios[i], held=held, observed=float(y[i]), predicted=float(value)))
                stats = metrics(y, np.array([mean(v) for v in by_trio]))
                delta = {k: v-previous[k] if previous and v is not None and previous[k] is not None
                         else None for k,v in stats.items()}
                scores.append(dict(mode=mode, target=target, block=block, delta=delta, **stats))
                previous = stats
    return dict(features=FEATURES, rows=rows, scores=scores, predictions=predictions)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--protocol", choices=["simultaneous","short","sequential"], default="simultaneous")
    args = p.parse_args()
    data = report(args.directory)
    result = evaluate(features(data, args.protocol))
    result.update(protocol=args.protocol, live=data["live"])
    path = args.directory / f"predictions-{args.protocol}.json"
    path.write_text(encode(result)+"\n")
    print(path)


if __name__ == "__main__":
    main()
