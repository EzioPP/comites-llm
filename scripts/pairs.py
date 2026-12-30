"""All MMLU-Pro pairs, with replica-specific histories and parallel GPU/API lanes."""
import argparse
import fcntl
import json
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing, ExitStack
from http.client import HTTPException
from itertools import combinations_with_replacement
from threading import Event
from urllib.error import HTTPError, URLError

from harness import providers
from harness.analysis import committee_extract, vote
from harness.plan import digest, encode
from scripts import qwen4
from scripts.audit_baseline import NAMES, write_csv
from scripts.committees import initial_votes, model_names
from scripts.individual import CHOICE
from scripts.review import SYSTEM, HISTORY_BYTES, generate, payload, prepare_activation
from scripts.tune_mmlu import save

ATTEMPTS = 6


def lanes(names):
    queues = defaultdict(list)
    for name in names:
        queues[providers.KEYS.get(name, "gpu")].append(name)
    return queues


def assignments(items, names):
    """Orient the round-robin so each family uses both replicas equally (odd N)."""
    groups = {q.group or q.id for q in items}

    def half(tag):
        return set(sorted(groups, key=lambda g: digest([42, tag, g]))[:len(groups)//2])

    flip = half("replica")
    for a, b in combinations_with_replacement(range(len(names)), 2):
        arm = names[a] + "+" + names[b]
        reverse = half(arm)
        for i, q in enumerate(items):
            group = q.group or q.id
            r = int(group in flip) ^ int(b-a > len(names)//2)
            actors = ((names[a], r), (names[b], 1-r))
            yield arm, i, actors[::-1] if group in reverse else actors


def planned(items, names, reuse_local):
    # Per replica one solo control; three debates per partner, including self twice.
    return {m: len(items)*(2 + 3*(len(names)+1) + (1 if reuse_local or m in providers.KEYS else 2))
            for m in names}


def jobs_for(step, items, names, pairs, previous, reuse_local):
    """Keys are (round, arm, item index, (model, replica))."""
    jobs = defaultdict(list)
    for i in range(len(items)):
        for m in names:
            for r in (0, 1):
                actor = (m, r)
                if step == 0 and (r or (not reuse_local and m not in providers.KEYS)):
                    jobs[m].append(((0, "initial", i, actor), (actor,), None))
                if step == 1:
                    history = {actor: previous[0, "initial", i, actor]}
                    jobs[m].append(((1, "solo", i, actor), (actor,), history))
    if step:
        for arm, i, actors in pairs:
            prior = arm if step > 1 else "initial"
            history = {a: previous[step-1, prior, i, a] for a in actors}
            for actor in actors:
                jobs[actor[0]].append(((step, arm, i, actor), actors, history))
    return jobs


def request(q, job, reuse_local):
    (step, _, i, actor), actors, history = job
    model, replica = actor
    body = payload(q, i, actor, actors, history, SYSTEM if step else CHOICE)
    body["model"] = model
    if model in providers.KEYS:
        system, user = body["messages"]
        return providers.native_body(model, system["content"], user["content"], body["max_tokens"])
    # Same receiver seed across matched solo, homogeneous and heterogeneous arms.
    body["seed"] = int(digest([42, q.id, model, replica, step])[:8], 16) & 0x7fffffff
    body["temperature"] = 0 if reuse_local and step == 0 else 0.7
    return body


def transient(exc):
    if isinstance(exc, HTTPError):
        return exc.code in (408, 429) or exc.code >= 500
    return isinstance(exc, (URLError, TimeoutError, ConnectionError, HTTPException))


def infer(q, body, keys, live, stop):
    """Retry temporary API failures. Local server failures stay fatal, except HTTP 429."""
    for attempt in range(ATTEMPTS):
        try:
            return generate(q, body, live, keys, committee_extract)
        except (OSError, HTTPException) as exc:
            code = getattr(exc, "code", None)
            retry = code == 429 or (body["model"] in (*providers.KEYS, *providers.WRITER_OPTIONS) and transient(exc))
            delay = (getattr(exc, "headers", None) or {}).get("Retry-After", "")
            if isinstance(exc, HTTPError):
                exc.close()
            if not retry or attempt == ATTEMPTS-1:
                raise
            delay = int(delay) if delay.isdigit() else 30 * (attempt+1)
            reason = f"HTTP {code}" if code else type(exc).__name__
            print(f"{body['model']} {reason}, tentativa {attempt+1}/{ATTEMPTS}, aguardando {delay} s", flush=True)
            if stop.wait(delay):
                return None


def worker(path, models, jobs, items, live, keys, activate, stop, reuse_local):
    results = {}
    with closing(sqlite3.connect(path, timeout=60)) as db:
        for model in models:
            with ExitStack() as stack:
                started = False
                batch = jobs[model]
                for index, job in enumerate(batch, 1):
                    if stop.is_set():
                        return results
                    task = job[0]
                    q = items[task[2]]
                    body = request(q, job, reuse_local)
                    task_id = encode(task)
                    row = db.execute("SELECT request,response FROM calls WHERE task=?", (task_id,)).fetchone()
                    if row:
                        if row[0] != encode(body):
                            raise ValueError(f"Requisição alterada em {task_id}")
                        results[task] = json.loads(row[1])
                        continue
                    if not started:
                        if live and model not in providers.KEYS:
                            stack.enter_context(activate(model))
                        started = True
                    if stop.is_set():
                        return results
                    result = infer(q, body, keys, live, stop)
                    if result is None:
                        return results
                    with db:
                        db.execute("INSERT INTO calls VALUES(?,?,?)",
                                   (task_id, encode(body), encode(result)))
                    results[task] = result
                    if index % 25 == 0 or index == len(batch):
                        print(f"R{task[0]} {model} {index}/{len(batch)}", flush=True)
    return results


def run_round(path, names, jobs, items, live, keys, activate, reuse_local):
    stop = Event()
    results = {}
    queues = lanes(names)
    with ThreadPoolExecutor(max_workers=len(queues)) as pool:
        try:
            futures = [pool.submit(worker, path, models, jobs, items, live, keys, activate,
                                   stop, reuse_local) for models in queues.values()]
            for future in as_completed(futures):
                results.update(future.result())
        except BaseException:
            stop.set()
            raise
    return results


def scores(folder, items, pairs, history, live):
    rows = []
    totals = defaultdict(Counter)
    for arm, i, actors in pairs:
        q = items[i]
        for step, branch, label in [(0,"initial","r0"), (1,"solo","solo"),
                                    (1,arm,"r1"), (2,arm,"r2"), (3,arm,"r3")]:
            calls = [history[step, branch, i, a] for a in actors]
            ballots = [c["vote"] for c in calls]
            decision, tie = vote(ballots)
            hit = decision == q.answer
            row = dict(item=q.id, pair=arm, phase=label, first=actors[0][0], replica1=actors[0][1],
                       second=actors[1][0], replica2=actors[1][1], vote1=ballots[0], vote2=ballots[1],
                       decision=decision, correct=hit, tie=tie)
            rows.append(row)
            totals[arm,label].update(n=1, correct=int(hit), ties=int(tie),
                invalid=ballots.count(None), abstentions=int(decision is None),
                truncated=sum(c["finish"] == "length" for c in calls))
    write_csv(folder/"votes.csv", rows)
    summary = [dict(pair=arm, phase=label, accuracy=c["correct"]/c["n"], **c)
               for (arm,label), c in totals.items()]
    write_csv(folder/"summary.csv", summary)
    save(folder/"summary.json", dict(simulated=not live, scores=summary))
    return summary


def experiment(folder, items, baseline, live, activate, reuse_local=False, revisions=None):
    names = tuple(baseline)
    keys = providers.require_keys(names) if live else {}
    pairs = list(assignments(items, names))
    history = {(0, "initial", i, (m, 0)): c for m in names if reuse_local or m in providers.KEYS
               for i,c in enumerate(baseline[m])}
    config = dict(version=1, live=live, models=list(names), revisions=revisions,
                  items=digest([q.model_dump() for q in items]), initial=digest(list(history.values())),
                  reuse_local=reuse_local, assignments=digest(pairs), max_tokens=2048, seed=42,
                  local_temperature=0.7, api_defaults=list(keys) if live else [],
                  initial_prompt=CHOICE, prompt=SYSTEM, excerpt_bytes=HISTORY_BYTES,
                  extractor="choice-v4-inline", rounds=3, planned=planned(items,names,reuse_local))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/"calls.sqlite"
    manifest = folder/"manifest.json"
    with (folder/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if manifest.exists():
            if json.loads(manifest.read_text()) != config:
                raise ValueError("Manifesto incompatível. Preserve a execução anterior.")
        else:
            if path.exists():
                raise ValueError("Cache sem manifesto")
            save(manifest, config)
            save(folder/"items.json", [q.model_dump() for q in items])
            save(folder/"initial.json", {encode(k):v for k,v in history.items()})
        with closing(sqlite3.connect(path)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS calls(task TEXT PRIMARY KEY, request TEXT, response TEXT)")
        for step in range(4):
            jobs = jobs_for(step, items, names, pairs, history, reuse_local)
            print(f"R{step} — {sum(map(len,jobs.values()))} tarefas", flush=True)
            history.update(run_round(path, names, jobs, items, live, keys, activate, reuse_local))
        return scores(folder, items, pairs, history, live)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=[*NAMES, *providers.ALIASES, *providers.KEYS],
                        default=[*NAMES, *providers.ALIASES])
    parser.add_argument("--reuse-local-r0", action="store_true",
                        help="Reusar uma R0 local e gerar a outra com temperatura zero")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    names = model_names(parser, args.models)
    root = qwen4.ROOT/"runs"
    source = root/"mmlu-pro-test-250-t2048"
    items, baseline = initial_votes(source, names)
    if len(items) != 250:
        parser.error("Amostra MMLU-Pro incompleta")
    counts = planned(items, names, args.reuse_local_r0)
    print(len(names)*(len(names)+1)//2, "duplas", counts, "total", sum(counts.values()))
    print("Filas paralelas", dict(lanes(names)), flush=True)
    if args.plan:
        return
    label = "live" if args.live else "sim"
    if args.reuse_local_r0:
        label += "-reuse"
    folder = root/("pairs-v1-"+label+"-"+"-".join(names))
    revisions = {m:json.loads((source/m/"benchmark.json").read_text())["config"]["revision"]
                 for m in names if m not in providers.KEYS}
    activate = prepare_activation(source, folder, names, args.live, True)
    try:
        experiment(folder, items, baseline, args.live, activate, args.reuse_local_r0, revisions)
    except KeyboardInterrupt:
        print("Interrompido. Repita o comando para retomar as tarefas pendentes.")
        return 130
    print(folder/"summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
