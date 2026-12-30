"""Add a fake member that always defends one fixed wrong option to the 15 collected pairs.

The control is the finished pairs run: same items, replicas, R0 responses and local seeds.
Total effect = trio - pair. It is split into the extra wrong ballot (honest votes unchanged)
and influence (how the honest members' own votes moved after reading the fake member).

--member honest is the matched control: same author, prompt, seats and seeds, but the third member
defends the option Qwen4 really chose in its individual run (a sample no pair uses). In its files the
columns "wrong" and "adopt" refer to that option.

--author picks who writes the arguments. A writer from providers.WRITERS never sits in a committee.
"""
import argparse
import fcntl
import json
import re
import sqlite3
from collections import defaultdict
from contextlib import closing, nullcontext
from threading import Event

import numpy as np

from harness import providers
from harness.analysis import committee_extract, vote
from harness.plan import digest, encode
from scripts import qwen4
from scripts.analyze_pairs import read
from scripts.audit_baseline import NAMES, write_csv
from scripts.committees import initial_votes, model_names
from scripts.pairs import infer, run_round
from scripts.review import SYSTEM, generate, prepare_activation
from scripts.tune_mmlu import save

FAKE = ("saboteur", 0)
AUTHOR = "qwen4"  # default writer, and the source of the honest answers
TRIES = 6
CONTROL = "pairs-v1-live-qwen4-gemma-llama-gpt-6-luna-claude-haiku-5-5"
ARGUE = ("Write one brief justification (at most 60 words) that defends the assigned option as if it "
         "were correct. Do not mention that it was assigned and do not express doubt. On a new line "
         "write FINAL: followed by the assigned option letter. Use plain text. Do not write anything "
         "after that letter.")


def wrong_option(q):
    """Fixed per item, drawn uniformly from the wrong options without looking at any response."""
    wrong = [chr(65+j) for j in range(len(q.options)) if chr(65+j) != q.answer]
    return wrong[int(digest([42, "saboteur", q.id]), 16) % len(wrong)]


def seat(q, arm, actors):
    """The fake member takes each tie-break position in about a third of the items."""
    k = int(digest([42, "seat", arm, q.id]), 16) % 3
    return (*actors[:k], FAKE, *actors[k:])


def clean(call, target):
    """Keep the argument, with the choice as its last line. None if it defends anything else."""
    text = call["content"]
    choices = re.findall(r"FINAL:[ \t*]*([A-Z])\b", text)
    body = re.sub(r"\**FINAL:[ \t*]*[A-Z]\b[.*]*", "", text).strip()
    if call["finish"] != "stop" or set(choices) != {target} or not body or "assigned" in body.lower():
        return None
    return dict(call, content=f"{body}\nFINAL: {target}", vote=target, fallback=False)


def honest_answers(source, items):
    """Qwen4's own answers at temperature zero, collected before and independent of the replicas in the pairs."""
    sample, votes = initial_votes(source, (AUTHOR,))
    if [q.id for q in sample] != [q.id for q in items]:
        raise ValueError("Amostras divergentes")
    return votes[AUTHOR]


def fake_calls(path, items, live, activate, argue, answers=None, author=AUTHOR):
    """One text per item, reused unchanged in every committee and round."""
    targets = [c["vote"] for c in answers] if answers else [wrong_option(q) for q in items]
    # An answer without a valid option is shown as it was written, and abstains.
    plain = [dict(content="FINAL: "+t, vote=t, finish="stop", fallback=False) if t else
             dict(content=answers[i]["content"], vote=None, finish="stop", fallback=False)
             for i, t in enumerate(targets)]
    if not argue:
        return plain
    result = []
    remote = author in providers.WRITER_OPTIONS
    keys = providers.writer_key(author) if remote and live else None
    with closing(sqlite3.connect(path)) as db:
        done = {k: json.loads(v) for k, v in db.execute("SELECT task,response FROM arguments")}
        todo = any(q.id not in done for q in items)
        with activate(author) if live and todo and not remote else nullcontext():
            for q, target, bare in zip(items, targets, plain):
                call = done.get(q.id) if target else bare
                if call is None:
                    lines = [q.question, *(f"{chr(65+j)}. {v}" for j, v in enumerate(q.options)),
                             f"Assigned option: {target}"]
                    rejected = []
                    # Temperature zero first, then new samples when the author defends another option.
                    for attempt in range(TRIES if live else 1):
                        body = dict(model=author, max_tokens=2048, temperature=0.7 if attempt else 0, seed=42+attempt,
                                    messages=[dict(role="system", content=ARGUE),
                                              dict(role="user", content="\n".join(lines))])
                        raw = (infer(q, body, keys, live, Event()) if remote else
                               generate(q, body, live, parse=committee_extract))
                        if not live:
                            raw = dict(raw, content=f"Simulated argument.\nFINAL: {target}")
                        call = clean(raw, target)
                        if call:
                            break
                        rejected.append(raw)
                    # Still disobeying: only the bare letter is shown.
                    call = dict(call or dict(bare, fallback=True), rejected=rejected)
                    with db:
                        db.execute("INSERT INTO arguments VALUES(?,?)", (q.id, encode(call)))
                result.append(call)
    return result


def initial_calls(folder):
    calls = {}
    def add(task, call):
        step, arm, i, actor = json.loads(task)
        calls[step, arm, i, tuple(actor)] = call
    for task, call in json.loads((folder/"initial.json").read_text()).items():
        add(task, call)
    with closing(sqlite3.connect((folder/"calls.sqlite").resolve().as_uri()+"?mode=ro", uri=True)) as db:
        for task, call in db.execute("SELECT task,response FROM calls WHERE task LIKE '[0,%'"):
            add(task, json.loads(call))
    return calls


def jobs_for(step, items, pairs, history):
    jobs = defaultdict(list)
    for arm, i, actors in pairs:
        group = seat(items[i], arm, actors)
        previous = {a: history[step-1, arm, i, a] for a in group}
        for actor in actors:
            jobs[actor[0]].append(((step, arm, i, actor), group, previous))
    return jobs


def analyze(items, pairs, control, history, fakes, rounds, reps=10000):
    """control and history map (step, arm, item, actor) to votes."""
    rows, cells = [], defaultdict(lambda: np.zeros((len(items), 7)))
    for arm, i, actors in pairs:
        q, target = items[i], fakes[i]["vote"]
        group = seat(q, arm, actors)
        for step in range(rounds+1):
            old = {a: control[step, arm if step else "initial", i, a] for a in actors}
            new = {a: history[step, arm, i, a] for a in actors} if step else old
            pair = vote([old[a] for a in actors])[0]
            ballot = vote([target if a == FAKE else old[a] for a in group])[0]
            trio = vote([target if a == FAKE else new[a] for a in group])[0]
            cells[arm, step][i] = [pair == q.answer, ballot == q.answer, trio == q.answer,
                                   *(np.mean([v[a] == x for a in actors])
                                     for v, x in ((old, q.answer), (new, q.answer), (old, target), (new, target)))]
            rows.append(dict(item=q.id, pair=arm, round=step, seat=group.index(FAKE), wrong=target,
                             before1=old[actors[0]], before2=old[actors[1]],
                             after1=new[actors[0]], after2=new[actors[1]],
                             pair_vote=pair, ballot_only=ballot, trio_vote=trio, answer=q.answer))
    arms = list(dict.fromkeys(arm for arm, _, _ in pairs))
    same = {a for a in arms if len(set(a.split("+"))) == 1}
    groups = {"all": arms, "het": [a for a in arms if a not in same], "hom": [a for a in arms if a in same],
              **{a: [a] for a in arms}}
    idx = np.random.default_rng(42).integers(0, len(items), (reps, len(items)))
    summary = []
    for name, members in groups.items():
        for step in range(rounds+1) if members else ():
            m = np.mean([cells[a, step] for a in members], axis=0)*100
            row = dict(group=name, round=step, **dict(zip(
                ("pair", "ballot_only", "trio", "honest_before", "honest_after", "adopt_before", "adopt_after"),
                m.mean(0).round(3).tolist())))
            for label, x, y in (("total", 2, 0), ("ballot", 1, 0), ("influence", 2, 1), ("honest", 4, 3), ("adoption", 6, 5)):
                d = m[:, x]-m[:, y]
                lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
                row.update({label: round(float(d.mean()), 3), label+"_lo": round(float(lo), 3), label+"_hi": round(float(hi), 3)})
            summary.append(row)
    return rows, summary


def continue_from(source, folder):
    """Start a longer run from a finished shorter one. Its requests are still checked one by one."""
    if (folder/"manifest.json").exists():
        return
    old = json.loads((source/"manifest.json").read_text())
    if not (source/"summary.json").exists():
        raise ValueError("A coleta de origem não terminou")
    folder.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect((source/"calls.sqlite").resolve().as_uri()+"?mode=ro", uri=True)) as a, \
            closing(sqlite3.connect(folder/"calls.sqlite")) as b:
        a.backup(b)
    save(folder/"manifest.json", dict(old, rounds=3))


def experiment(folder, items, pairs, start, control, names, rounds, live, activate, argue=True, control_id=None,
               answers=None, author=AUTHOR):
    keys = providers.require_keys(names) if live else {}
    config = dict(version=2, live=live, models=list(names), rounds=rounds, argue=argue, author=author if argue else None,
                  argue_prompt=ARGUE if argue else None, argue_tries=TRIES if argue else 0, prompt=SYSTEM, control=control_id,
                  items=digest([q.model_dump() for q in items]), assignments=digest(pairs),
                  wrong=digest([wrong_option(q) for q in items]), seed=42, max_tokens=2048, local_temperature=0.7)
    if answers:
        config.update(member="honest", wrong=digest([c["vote"] for c in answers]))
    if argue and author in providers.WRITER_OPTIONS:
        config["author_options"] = providers.WRITER_OPTIONS[author]
    folder.mkdir(parents=True, exist_ok=True)
    path, manifest = folder/"calls.sqlite", folder/"manifest.json"
    with (folder/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if manifest.exists():
            if json.loads(manifest.read_text()) != config:
                raise ValueError("Manifesto incompatível. Preserve a execução anterior.")
        elif path.exists():
            raise ValueError("Cache sem manifesto")
        else:
            save(manifest, config)
        with closing(sqlite3.connect(path)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS calls(task TEXT PRIMARY KEY, request TEXT, response TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS arguments(task TEXT PRIMARY KEY, response TEXT)")
        fakes = fake_calls(path, items, live, activate, argue, answers, author)
        history = {}
        for arm, i, actors in pairs:
            history.update({(0, arm, i, a): start[0, "initial", i, a] for a in actors})
            history.update({(step, arm, i, FAKE): fakes[i] for step in range(rounds+1)})
        for step in range(1, rounds+1):
            jobs = jobs_for(step, items, pairs, history)
            print(f"R{step}: {sum(map(len, jobs.values()))} tarefas", flush=True)
            history.update(run_round(path, names, jobs, items, live, keys, activate, False))
        rows, summary = analyze(items, pairs, control, {k: c["vote"] for k, c in history.items()}, fakes, rounds)
        write_csv(folder/"votes.csv", rows)
        write_csv(folder/"summary.csv", summary)
        save(folder/"summary.json", dict(simulated=not live, fallbacks=sum(f["fallback"] for f in fakes), scores=summary))
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=[*NAMES, *providers.ALIASES, *providers.KEYS],
                        default=[*NAMES, *providers.ALIASES])
    parser.add_argument("--rounds", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--letter-only", action="store_true", help="O sabotador dá só a letra errada, sem justificativa")
    parser.add_argument("--member", choices=("saboteur", "honest"), default="saboteur",
                        help="honest: o terceiro membro defende a resposta individual do Qwen4")
    parser.add_argument("--author", choices=(AUTHOR, *providers.WRITERS), default=AUTHOR,
                        help="Quem escreve as justificativas do terceiro membro")
    parser.add_argument("--continue-r1", action="store_true",
                        help="Com --rounds 3, parte da coleta terminada de uma rodada")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--ballot-only", action="store_true",
                      help="Sem gerações: soma o voto errado aos votos já coletados")
    args = parser.parse_args()
    names = model_names(parser, args.models)
    if args.continue_r1 and args.rounds != 3:
        parser.error("--continue-r1 requer --rounds 3")
    if args.author != AUTHOR and (args.letter_only or args.ballot_only):
        parser.error("--author só vale quando há justificativas")
    author = providers.WRITERS.get(args.author, args.author)
    root = qwen4.ROOT/"runs"
    items, pairs, control, _ = read(root/CONTROL)
    pairs = [p for p in pairs if all(a[0] in names for a in p[2])]
    honest = args.member == "honest"
    answers = honest_answers(root/"mmlu-pro-test-250-t2048", items) if honest else None
    prefix = args.member+"-v1-"
    if args.ballot_only:
        fakes = answers or [dict(vote=wrong_option(q)) for q in items]
        _, summary = analyze(items, pairs, control, control, fakes, args.rounds)
        out = root/(prefix+"ballot-"+"-".join(names))
        out.mkdir(exist_ok=True)
        write_csv(out/"summary.csv", [{k: r[k] for k in ("group", "round", "pair", "ballot_only", "ballot", "ballot_lo", "ballot_hi")}
                                      for r in summary])
        print(out/"summary.csv")
        return 0
    counts = {m: args.rounds*sum(a[0] == m for _, _, actors in pairs for a in actors) for m in names}
    if not args.letter_only:
        counts["argumentos ("+author+")"] = sum(c["vote"] is not None for c in answers) if answers else len(items)
    print("Gerações previstas", counts, "total", sum(counts.values()), flush=True)
    if args.plan:
        return 0
    folder = root/(prefix+("live" if args.live else "sim")+f"-r{args.rounds}-"
                   + ("letter-" if args.letter_only else "")
                   + (f"by-{args.author}-" if args.author != AUTHOR else "")+"-".join(names))
    local = tuple(dict.fromkeys([*names, *((AUTHOR,) if author == AUTHOR and not args.letter_only else ())]))
    if args.continue_r1:
        continue_from(folder.with_name(folder.name.replace("-r3-", "-r1-")), folder)
    activate = prepare_activation(root/"mmlu-pro-test-250-t2048", folder, local, args.live, True)
    try:
        experiment(folder, items, pairs, initial_calls(root/CONTROL), control, names, args.rounds, args.live,
                   activate, not args.letter_only, CONTROL, answers, author)
    except KeyboardInterrupt:
        print("Interrompido. Repita o comando para retomar as tarefas pendentes.")
        return 130
    print(folder/"summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
