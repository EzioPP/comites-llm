"""Exploratory voting on frozen individual responses. Run python -m scripts.voting."""
import argparse
import json
from collections import Counter
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

from harness.analysis import vote as majority
from harness.providers import ALIASES, KEYS
from scripts.committees import groups_for, initial_votes, model_names
from scripts.audit_baseline import NAMES, load_run, write_csv

SEED = 42
REPLICATES = 10000


def calibration(items, calls):
    # Counts are proportional to accuracy because all denominators match.
    if not items or any(len(calls[m]) != len(items) for m in NAMES):
        raise ValueError("Validação incompleta")
    return {m: sum(c["vote"] == q.answer for c, q in zip(calls[m], items)) for m in NAMES}


def vote(answers, scores, weighted):
    ranking = sorted(answers, key=lambda m: (-scores[m], m))
    totals = Counter()
    for m in ranking:
        if answers[m] is not None:
            totals[answers[m]] += scores[m] if weighted else 1
    # Counter retains insertion order for tied counts.
    return totals.most_common(1)[0][0] if totals else None


def exact_mcnemar(gains, losses):
    n = gains + losses
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(gains, losses) + 1)) / 2**n)


def paired_indices(areas, replicates=REPLICATES):
    rng = np.random.default_rng(SEED)
    areas = np.asarray(areas)
    groups = [np.flatnonzero(areas == area) for area in np.unique(areas)]
    return np.concatenate([rng.choice(g, (replicates, len(g))) for g in groups], axis=1)


def compare(pred, gold, baseline, indices):
    correct = np.asarray(pred, dtype=object) == gold
    diff = correct.astype(int) - baseline
    gains, losses = int((diff > 0).sum()), int((diff < 0).sum())
    # With zero discordance, percentile resampling would imply spurious certainty.
    low, high = (np.percentile(diff[indices].mean(axis=1)*100, [2.5, 97.5])
                 if gains + losses else (None, None))
    return dict(n=len(pred), correct=int(correct.sum()), abstentions=pred.count(None),
                accuracy_pct=round(100*correct.mean(), 4), gains=gains, losses=losses,
                delta_pp=round(100*diff.mean(), 4), ci_low_pp=None if low is None else round(low, 4),
                ci_high_pp=None if high is None else round(high, 4),
                mcnemar_p=exact_mcnemar(gains, losses))


def checked_run(folder, count):
    items, calls = load_run(folder)
    configs = {}
    for m in NAMES:
        cfg = json.loads((folder/m/"benchmark.json").read_text())["config"]
        cfg.pop("sample_sha256")
        if len(items) != count or cfg["max_tokens"] != 2048 or cfg["model"] != m:
            raise ValueError(f"Execução incompatível em {folder}")
        configs[m] = cfg
    return items, calls, configs


def offline(runs, names):
    """Unweighted votes with the same tie order as the debate controls."""
    from scripts.remote_gsm import DATASETS

    out = runs/("votes-" + "-".join(names))
    out.mkdir(exist_ok=True)
    scores = []
    for dataset, (source, _, count) in DATASETS.items():
        items, calls = initial_votes(runs/source, names)
        if len(items) != count:
            raise ValueError(f"Amostra incompleta para {dataset}")
        rows = [dict(item=q.id, **{m:calls[m][i]["vote"] for m in names})
                for i, q in enumerate(items)]
        for group in groups_for(names):
            label = "+".join(group)
            correct = abstentions = ties = 0
            for q, row in zip(items, rows):
                decision, tie = majority([row[m] for m in group])
                row[label] = decision
                correct += decision == q.answer
                abstentions += decision is None
                ties += tie
            scores.append(dict(dataset=dataset, members=label, n=count, correct=correct,
                               accuracy=correct/count, ties=ties, abstentions=abstentions))
        write_csv(out/(dataset+".csv"), rows)
    write_csv(out/"summary.csv", scores)
    print(out/"summary.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=[*NAMES, *ALIASES, *KEYS],
                        help="Votação simples nos quatro benchmarks, desempate na ordem indicada")
    args = parser.parse_args()
    runs = Path(__file__).resolve().parents[1]/"runs"
    if args.models:
        return offline(runs, model_names(parser, args.models))
    validation = runs/"mmlu-pro-validation-28-t2048"
    test = runs/"mmlu-pro-test-250-t2048"
    val, val_calls, val_cfg = checked_run(validation, 28)
    scores = calibration(val, val_calls)
    items, calls, cfg = checked_run(test, 250)
    if cfg != val_cfg or {q.group for q in items} & {q.group for q in val}:
        raise ValueError("Configurações incompatíveis ou enunciados repetidos")

    predictions = {m: [c["vote"] for c in calls[m]] for m in NAMES}
    for size in (2, 3):
        for group in combinations(NAMES, size):
            for method in ("simple", "weighted"):
                key = method + "_" + "_".join(group)
                predictions[key] = [vote({m: predictions[m][i] for m in group},
                                         scores, method == "weighted") for i in range(len(items))]
    gold = np.array([q.answer for q in items], dtype=object)
    reference = np.array(predictions["qwen4"], dtype=object) == gold
    indices = paired_indices([q.area for q in items])
    results = []
    for key, pred in predictions.items():
        row = dict(strategy=key, **compare(pred, gold, reference, indices))
        results.append(row)
        print(key, row["correct"], row["gains"], row["losses"], row["delta_pp"],
              row["ci_low_pp"], row["ci_high_pp"], row["mcnemar_p"])

    out = test/"voting"
    out.mkdir(exist_ok=True)
    write_csv(out/"comparison.csv", results)
    write_csv(out/"predictions.csv", [dict(item=q.id, area=q.area, gold=q.answer,
              **{k: v[i] for k, v in predictions.items()}) for i, q in enumerate(items)])
    meta = dict(validation=validation.name, test=test.name, validation_n=len(val),
                validation_correct=scores, reference="qwen4",
                weights="Simple uses unit weights. Weighted uses validation accuracy.",
                tie="Highest validation accuracy among tied options, then alphabetical model name.",
                invalid="Abstain. If all abstain, count incorrect.",
                ci="95% paired percentile bootstrap of delta in percentage points, stratified by area. "
                   "Fixed validation weights. Omitted if no discordant outcomes.",
                replicates=REPLICATES, seed=SEED,
                p="Exploratory exact two-sided McNemar, unadjusted for multiple comparisons.")
    (out/"methods.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    main()
