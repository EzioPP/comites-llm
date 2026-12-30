"""Put the trained Llama in a trio with two generalists, against the same trio with the untrained Llama.

Every member answers alone first (R0). Then each trio debates in simultaneous rounds. All members are local.
Tie-break order rotates by item, so no member always wins a three-way split.
"""
import argparse
import hashlib
import json
import random
import socket
import sqlite3
from collections import defaultdict
from contextlib import closing, nullcontext
from pathlib import Path

from harness.analysis import committee_extract, vote
from harness.plan import Item, digest
from scripts import qwen4
from scripts.audit_baseline import write_csv
from scripts.baseline import PROFILES
from scripts.individual import CHOICE
from scripts.pilot_models import prepare
from scripts.review import SYSTEM, execute, payload
from scripts.tune_mmlu import save

SPECIALIST, UNTRAINED = "specialist", "llama"


def select(rows, per_kind, seed=42):
    items = [Item.model_validate(r) for r in rows]
    random.Random(seed).shuffle(items)
    kinds = defaultdict(list)
    for q in items:
        kinds[q.difficulty].append(q)
    return [q for kind in sorted(kinds) for q in kinds[kind][:per_kind]]


def seats(q, members):
    k = int(digest([42, "specialist", q.id])[:8], 16) % len(members)
    return (*members[k:], *members[:k])


def score(items, history, arms, members, rounds):
    """Accuracy per kind for every member alone and for each trio, with gains and losses against its first member."""
    rows, votes = [], []
    kinds = {"all": items, **{k: [q for q in items if q.difficulty == k] for k in dict.fromkeys(q.difficulty for q in items)}}
    index = {q.id: i for i, q in enumerate(items)}

    def decide(arm, step, i):
        return vote([history[step, arm if step else None, m, i]["vote"] for m in seats(items[i], arms[arm])])[0]

    for kind, chosen in kinds.items():
        ids = [index[q.id] for q in chosen]

        def add(arm, step, who, answers):
            rows.append(dict(kind=kind, committee=arm, round=step, who=who, n=len(ids),
                             correct=sum(a == items[i].answer for a, i in zip(answers, ids)),
                             accuracy=round(100*sum(a == items[i].answer for a, i in zip(answers, ids))/len(ids), 1),
                             invalid=answers.count(None)))

        for m in members:
            add("-", 0, m, [history[0, None, m, i]["vote"] for i in ids])
        for arm, trio in arms.items():
            for step in range(rounds+1):
                decisions = [decide(arm, step, i) for i in ids]
                add(arm, step, "voto", decisions)
                alone = [history[0, None, trio[0], i]["vote"] == items[i].answer for i in ids]
                hits = [d == items[i].answer for d, i in zip(decisions, ids)]
                rows[-1].update(gains=sum(h and not a for h, a in zip(hits, alone)),
                                losses=sum(a and not h for h, a in zip(hits, alone)))
                if step:
                    for m in trio:
                        add(arm, step, m, [history[step, arm, m, i]["vote"] for i in ids])
    for arm, trio in arms.items():
        for step in range(rounds+1):
            for i, q in enumerate(items):
                votes.append(dict(item=q.id, kind=q.difficulty, committee=arm, round=step, answer=q.answer,
                                  decision=decide(arm, step, i),
                                  **{f"member{j}": m for j, m in enumerate(trio, 1)},
                                  **{f"vote{j}": history[step, arm if step else None, m, i]["vote"]
                                     for j, m in enumerate(trio, 1)}))
    fields = ["kind", "committee", "round", "who", "n", "correct", "accuracy", "invalid", "gains", "losses"]
    return [{f: r.get(f, "") for f in fields} for r in rows], votes


def experiment(folder, items, others, rounds, live, activate, adapter=None):
    arms = {"com-especialista": (SPECIALIST, *others), "sem-treino": (UNTRAINED, *others)}
    members = (SPECIALIST, UNTRAINED, *others)
    # Rounds stay out of the manifest: a longer run reuses the shorter one.
    config = dict(version=1, live=live, arms={k: list(v) for k, v in arms.items()}, adapter=adapter,
                  items=digest([q.model_dump() for q in items]), initial_prompt=CHOICE, prompt=SYSTEM)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder/"manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Manifesto incompatível. Preserve a execução anterior.")
    save(manifest, config)
    save(folder/"items.json", [q.model_dump() for q in items])
    history = {}
    with closing(sqlite3.connect(folder/"calls.sqlite")) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS calls(id TEXT PRIMARY KEY, task TEXT, request TEXT, response TEXT)")
        for step in range(rounds+1):
            print("R", step, sep="", flush=True)
            for m in members:
                jobs = []
                for arm, trio in arms.items() if step else ((None, (m,)),):
                    if m not in trio:
                        continue
                    for i, q in enumerate(items):
                        previous = {p: history[step-1, arm if step > 1 else None, p, i] for p in trio} if step else None
                        jobs.append(((step, arm, m, i), q, payload(q, i, m, trio, previous, SYSTEM if step else CHOICE)))
                history.update(execute(db, jobs, lambda: activate(m), live, 1, parse=committee_extract))
    rows, votes = score(items, history, arms, members, rounds)
    write_csv(folder/"summary.csv", rows)
    write_csv(folder/"votes.csv", votes)
    save(folder/"summary.json", dict(simulated=not live, rounds=rounds, scores=rows))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Pasta specialists")
    parser.add_argument("--adapter", type=Path, help="adapter.gguf do especialista")
    parser.add_argument("--per-kind", type=int, default=100)
    parser.add_argument("--rounds", type=int, choices=(1, 2, 3), default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    others = ("qwen4", "gemma")
    items = select([json.loads(x) for x in (args.data/"test.jsonl").read_text().splitlines()], args.per_kind)
    n = len(items)
    counts = {SPECIALIST: n*(1+args.rounds), UNTRAINED: n*(1+args.rounds), **{m: n*(1+2*args.rounds) for m in others}}
    print(n, "questões", counts, "total", sum(counts.values()), flush=True)
    if args.plan:
        return
    name = args.data.resolve().parent.name
    folder = qwen4.ROOT/"runs"/f"specialist-committee-{name}-{'live' if args.live else 'sim'}-{args.per_kind}"
    adapter = None

    def activate(m):
        return nullcontext()

    if args.live:
        if not args.adapter or not args.adapter.is_file():
            parser.error("--live requer --adapter")
        if "CUDA0:" not in qwen4.output("llama-server", "--list-devices"):
            raise SystemExit("CUDA indisponível")
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", 18084)) == 0:
                raise SystemExit("Porta 18084 ocupada")
        adapter = hashlib.sha256(args.adapter.read_bytes()).hexdigest()
        models = {"qwen4": qwen4.weights()[0], "gemma": prepare("gemma")[0], UNTRAINED: prepare("llama")[0]}

        def activate(m):
            base = UNTRAINED if m == SPECIALIST else m
            return qwen4.serving(folder/m, PROFILES[base], models[base], m, single_slot=True,
                                 extra=("--lora", str(args.adapter)) if m == SPECIALIST else ())
    try:
        for r in experiment(folder, items, others, args.rounds, args.live, activate, adapter):
            if r["who"] == "voto" or r["round"] == 0:
                print(r["kind"], r["committee"], f"R{r['round']}", r["who"], r["accuracy"])
    except KeyboardInterrupt:
        print("Interrompido. Repita o comando para retomar.")


if __name__ == "__main__":
    main()
