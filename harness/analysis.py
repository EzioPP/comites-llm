import json
import re
import sqlite3
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

from .providers import KEYS
from .plan import Config, Item, Task, encode, plan


def normalize(s, q):
    s = s.strip()
    if q.options:
        return s.upper() if re.fullmatch("[A-Za-z]", s) and ord(s.upper())-65 < len(q.options) else None
    s = s.strip("$").strip()
    if s.startswith(r"\boxed{") and s.endswith("}"):
        s = s[7:-1]
    s = re.sub(r"\\[dt]?frac\{(-?\d+)\}\{(\d+)\}", r"\1/\2", s)
    if not re.fullmatch(r"[+-]?(?:\d+/\d+|\d+(?:[.,]\d*)?|[.,]\d+)", s):
        return None
    try:
        return str(Fraction(s.replace(",", ".")))
    except (ValueError, ZeroDivisionError):
        return None


def extract(text, q):
    if q.options:
        # Accept the final field only, including a letter on its own line.
        def unbold(s):
            return s[2:-2].strip() if s.startswith("**") and s.endswith("**") else s
        lines = text.rstrip().rsplit("\n", 2)
        line = unbold(lines[-1].strip())
        if len(lines) >= 2 and lines[-2].strip() == "FINAL:" and not line.startswith("FINAL:"):
            line = "FINAL: " + line
        if not line.startswith("FINAL:"):
            return None
        value = unbold(line[6:].strip())
        letter, dot, label = value.partition(".")
        answer = normalize(letter, q)
        if answer and dot and label.strip():
            option = q.options[ord(answer)-65]
            if label.strip() != option.strip():
                return None
        return answer
    match = re.search(r"(?:^|\n)FINAL:\s*([^\n]+)\s*\Z", text)
    if match:
        return normalize(match[1], q)
    if not q.options:
        boxed = re.search(r"(\\boxed\{.*\})\s*\Z", text)
        if boxed:
            return normalize(boxed[1], q)
    return None


def committee_extract(text, q):
    """Also accept the audited single, terminal inline FINAL marker."""
    value = extract(text, q)
    if value is not None or not q.options or text.count("FINAL:") != 1:
        return value
    match = re.search(r"(?<!\w)(?:\*\*)?FINAL:[ \t]*([A-Z])(?:\*\*)?\s*\Z", text)
    return normalize(match[1], q) if match else None


def vote(values):
    counts = Counter(v for v in values if v is not None)
    if not counts:
        return None, False
    best = max(counts.values())
    return next(v for v in values if v is not None and counts[v] == best), sum(
        x == best for x in counts.values()) > 1


def report(directory, output_dir=None):
    directory = Path(directory)
    output = Path(output_dir) if output_dir else directory
    output.mkdir(parents=True,exist_ok=True)
    manifest = json.loads((directory / "manifest.json").read_text())
    cfg = Config.model_validate(manifest["config"])
    split = manifest["split"]
    items = {v["id"]: Item.model_validate(v) for v in manifest["items"]}
    gold = {i: normalize(q.answer, q) for i, q in items.items()}
    if None in gold.values():
        raise ValueError("Gabarito não suportado. Use letras ou números racionais.")
    names = [m.name for m in cfg.models]
    parse = committee_extract if KEYS.keys() & set(names) else extract
    scores = defaultdict(Counter)
    influence = defaultdict(Counter)
    diversity = defaultdict(Counter)
    quality = defaultdict(Counter)
    individual = Counter()
    by_group = defaultdict(Counter)
    committees = defaultdict(Counter)
    db = sqlite3.connect((directory / "run.sqlite").resolve().as_uri()+"?mode=ro", uri=True)
    # Read each successful generation once. Keep only normalized values for scoring.
    answers = {}
    try:
        attempts = dict(db.execute("SELECT status,count(*) FROM attempts GROUP BY status"))
        for raw, response, elapsed in db.execute(
                "SELECT task,response,seconds FROM attempts WHERE status='ok'"):
            i, phase, members, actor, step, replica = json.loads(raw)
            t = Task(i, phase, tuple(members), actor, step, replica)
            data = json.loads(response)
            choice = data["choices"][0]
            val = (parse(choice["message"]["content"], items[i])
                   if choice.get("finish_reason", "stop") == "stop" else None)
            answers[t] = val
            stat = quality[actor]
            stat["calls"] += 1
            stat["invalid"] += int(val is None)
            stat["truncated"] += int(choice.get("finish_reason") == "length")
            stat["seconds"] += elapsed
            for k, v in (data.get("usage") or {}).items():
                if isinstance(v, int):
                    stat[k] += v
            if split[i] and phase == "initial":
                individual[actor] += int(val == gold[i])
                by_group[items[i].group or i][actor] += int(val == gold[i])
    finally:
        db.close()
    missing = sum(t not in answers for t, _ in plan(cfg, split))
    if missing:
        raise ValueError(f"Execução incompleta, faltam {missing} respostas. Retome com run.")
    with (output / "results.jsonl").open("w") as out:
        for i, char in split.items():
            subset = "characterization" if char else "evaluation"
            def initial(m):
                return answers[Task(i, "initial", (m,), m)]
            def consistency(m):
                return vote([answers[Task(i, "sample", (m,), m, 0, r+1)]
                             for r in range(cfg.self_consistency_samples)])[0]
            for m in names:
                s = scores[subset, m]
                s["n"] += 1
                s["correct"] += int(initial(m) == gold[i])
                s["consistency_correct"] += int(consistency(m) == gold[i])
            if char:
                for a, b in combinations(names, 2):
                    x, y = initial(a), initial(b)
                    d = diversity[a, b]
                    if x is None or y is None:
                        d["excluded"] += 1
                        continue
                    d["n"] += 1
                    d["different"] += int(x != y)
                    d["a_correct"] += int(x == gold[i])
                    d["b_correct"] += int(y == gold[i])
                    d["same_status"] += int((x == gold[i]) == (y == gold[i]))
                for a in names:
                    for b in names:
                        if a == b:
                            continue
                        s = influence[a, b]
                        if None in (initial(a), initial(b)):
                            s["excluded"] += 1
                        elif (initial(a) == gold[i]) != (initial(b) == gold[i]):
                            metric = "incorporation" if initial(a) == gold[i] else "resistance"
                            s[metric+"_n"] += 1
                            s[metric+"_ok"] += int(answers[Task(i,"influence",(a,b),b)] == gold[i])
                            if cfg.neutral_control:
                                s[metric+"_neutral_ok"] += int(answers[Task(i,"neutral",(b,),b)] == gold[i])
            # Exclude the current problem family when ranking pair members.
            excluded = by_group[items[i].group or i] if char else Counter()
            for t, _ in plan(cfg, {i: char}):
                if not t.step or t.actor != t.members[0]:
                    continue
                last = next(p.revision_rounds for p in cfg.protocols if p.name == t.phase)
                if t.step != last:
                    continue
                rank = sorted(t.members, key=lambda m: excluded[m]-individual[m])
                votes = {m: answers[t._replace(actor=m)] for m in rank}
                final, tie = vote(list(votes.values()))
                baseline, _ = vote([initial(m) for m in rank])
                row = dict(item=i, protocol=t.phase, members=t.members, votes=votes,
                           reference=rank[0], final=final, tie=tie, correct=final == gold[i],
                           initial_correct=baseline == gold[i], best_correct=initial(rank[0]) == gold[i],
                           consistency_correct=consistency(rank[0]) == gold[i])
                row["rounds"] = [{m: initial(m) for m in rank}] + [
                    {m: answers[t._replace(actor=m, step=r)] for m in rank}
                    for r in range(1, last+1)]
                out.write(encode(row)+"\n")
                s = committees[t.phase,t.members]
                s["n"] += 1
                counts = s.setdefault("correct_majority_by_round", [0]*(last+1))
                for r, ballots in enumerate(row["rounds"]):
                    counts[r] += int(sum(v == gold[i] for v in ballots.values()) > len(rank)/2)
                for key in ("correct","tie","initial_correct","best_correct","consistency_correct"):
                    s[key] += int(row[key])
    for d in diversity.values():
        n = d["n"]
        d["disagreement"] = d["different"]/n if n else None
        a, b = d["a_correct"], d["b_correct"]
        expected = a*b + (n-a)*(n-b)
        d["kappa"] = ((n*d["same_status"]-expected)/(n*n-expected)
                      if n*n != expected else None)
    for s in influence.values():
        for k in ("incorporation","resistance"):
            n = s[k+"_n"]
            s[k+"_n"], s[k+"_ok"] = n, s[k+"_ok"]
            s[k] = s[k+"_ok"]/n if n else None
            if cfg.neutral_control:
                s[k+"_delta"] = (s[k+"_ok"]-s[k+"_neutral_ok"])/n if n else None
    for s in committees.values():
        s["accuracy"] = s["correct"]/s["n"]
        s["gain_pp"] = 100*(s["correct"]-s["best_correct"])/s["n"]
        s["debate_pp"] = 100*(s["correct"]-s["initial_correct"])/s["n"]
    extractor = "choice-v4-inline" if parse is committee_extract else "choice-v3"
    result = dict(extractor=extractor, live=manifest["live"], attempts=attempts, quality=quality,
                  individual=[dict(split=k,model=m,accuracy=s["correct"]/s["n"],**s)
                              for (k,m),s in scores.items()],
                  diversity=[dict(members=ms,**s) for ms,s in diversity.items()],
                  influence=[dict(sender=a,receiver=b,**s) for (a,b),s in influence.items()],
                  committees=[dict(protocol=p,members=ms,**s) for (p,ms),s in committees.items()])
    (output / "report.json").write_text(encode(result)+"\n")
    return result
