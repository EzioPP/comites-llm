"""Exploratory paired MMLU-Pro diagnostics for the 2048-token baseline."""
import json
from collections import defaultdict
from itertools import combinations
from math import sqrt
from pathlib import Path

import numpy as np

from scripts.audit_baseline import NAMES, load_run, write_csv

RUN = Path(__file__).resolve().parents[1]/"runs"/"mmlu-pro-test-250-t2048"
SEED = 42
REPLICATES = 10000


def pair_stats(rows):
    """Input triples are (gold, vote_a, vote_b), with None for invalid votes."""
    n = len(rows)
    both = sum(a == b == gold for gold, a, b in rows)
    left = sum(a == gold != b for gold, a, b in rows)
    right = sum(b == gold != a for gold, a, b in rows)
    neither = n - both - left - right
    valid = sum(a is not None and b is not None for _, a, b in rows)
    wrong_match = sum(a is not None and a == b != gold for gold, a, b in rows)
    # A vote letter has a different meaning on each item. Compute chance
    # agreement on binary correctness, never on pooled option letters.
    expected = (both+left)*(both+right) + (neither+left)*(neither+right)
    scale = sqrt((both+left)*(both+right)*(neither+left)*(neither+right))
    return dict(n=n, both_correct=both, only_a=left, only_b=right, neither_correct=neither,
                oracle_accuracy=(n-neither)/n if n else None,
                correctness_agreement=(both+neither)/n if n else None,
                kappa_correct=(n*(both+neither)-expected)/(n*n-expected) if n*n != expected else None,
                error_phi=(both*neither-left*right)/scale if scale else None,
                both_valid=valid, same_wrong_choice=wrong_match,
                choice_agreement_valid=(both+wrong_match)/valid if valid else None)


def phi_interval(rows, areas):
    """Resample paired observations within each area, preserving area counts."""
    groups = defaultdict(list)
    for i, area in enumerate(areas):
        groups[area].append(i)
    errors = np.asarray([(a != g, b != g) for g, a, b in rows])
    n = len(errors)
    rng = np.random.default_rng(SEED)
    totals = np.zeros((3, REPLICATES), dtype=float)
    for group in groups.values():
        indexes = rng.choice(group, size=(REPLICATES, len(group)))
        a, b = errors[indexes].transpose(2, 0, 1)
        totals += [a.sum(axis=1), b.sum(axis=1), (a & b).sum(axis=1)]
    a, b, ab = totals
    scale = np.sqrt(a*b*(n-a)*(n-b))
    defined = scale > 0
    phi = (n*ab-a*b)[defined]/scale[defined]
    low, high = np.quantile(phi, [.025, .975]).tolist() if len(phi) else (None, None)
    return dict(phi_low95=low, phi_high95=high, defined_replicates=len(phi))


def area_stats(items, calls):
    areas = defaultdict(list)
    for i, q in enumerate(items):
        areas[q.area].append(i)
    for area, indexes in sorted(areas.items()):
        for model in NAMES:
            entries = [calls[model][i] for i in indexes]
            correct = sum(c["correct"] for c in entries)
            invalid = sum(c["vote"] is None for c in entries)
            unique = sum(calls[model][i]["correct"] and
                         sum(calls[m][i]["correct"] for m in NAMES) == 1 for i in indexes)
            yield dict(area=area, model=model, n=len(entries), correct=correct,
                       invalid=invalid, accuracy=correct/len(entries), unique_correct=unique)


def main():
    items, calls = load_run(RUN)
    out = RUN/"diversity"
    out.mkdir(exist_ok=True)
    areas = [q.area for q in items]
    complete = [i for i in range(len(items)) if all(calls[m][i]["vote"] is not None for m in NAMES)]
    pairs = []
    for a, b in combinations(NAMES, 2):
        rows = [(q.answer, x["vote"], y["vote"])
                for q, x, y in zip(items, calls[a], calls[b], strict=True)]
        paired = [i for i, row in enumerate(rows) if None not in row]
        for scope, indexes in (("all", range(len(rows))), ("valid_pair", paired), ("valid_trio", complete)):
            subset = [rows[i] for i in indexes]
            pairs.append(dict(model_a=a, model_b=b, scope=scope, **pair_stats(subset),
                              **phi_interval(subset, [areas[i] for i in indexes])))
    write_csv(out/"pairs.csv", pairs)
    write_csv(out/"areas.csv", list(area_stats(items, calls)))
    meta = dict(source=RUN.name, n=len(items), areas=len(set(areas)),
                all="Invalid votes count as errors in accuracy, binary kappa and error correlation.",
                valid_pair="Exclude rows unless both votes are valid. Subsets vary by pair.",
                valid_trio="Common subset where all three models returned valid votes.",
                agreement="choice_agreement_valid always uses both_valid as denominator.",
                phi="Pearson correlation of binary error indicators.",
                interval="Exploratory paired bootstrap within area, 2.5 and 97.5 percentiles, excluding constant draws.",
                seed=SEED, replicates=REPLICATES)
    (out/"method.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(out)


if __name__ == "__main__":
    main()
