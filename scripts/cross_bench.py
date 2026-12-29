"""Paired analysis of fixed individual runs. Writes aggregates only."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import json
import numpy as np

from harness.analysis import vote
from scripts.audit_baseline import NAMES, write_csv
from scripts.diversity import pair_stats
from scripts.voting import checked_run, calibration

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {"MMLU-Pro":("mmlu-pro-test-250",250), "GSM-Symbolic":("individual-gsm",250),
           "MATH-5-racional":("individual-math5-rational",250), "GPQA-Diamond":("individual-gpqa",198)}
REPS = 20000
SEED = 42


def sign_test(deltas):
    """Exact two-sided sign permutation of paired sums by independent unit."""
    counts = Counter({0:1})
    for d in deltas:
        if d:
            nxt = Counter()
            for k,n in counts.items():
                nxt[k+d] += n
                nxt[k-d] += n
            counts = nxt
    return sum(n for k,n in counts.items() if abs(k)>=abs(sum(deltas))) / sum(counts.values())


def holm(values):
    result = [0.]*len(values)
    upper = 0
    for i,j in enumerate(sorted(range(len(values)),key=values.__getitem__)):
        upper = max(upper, (len(values)-i)*values[j])
        result[j] = min(1.,upper)
    return result


def inference(items, delta, rng):
    groups = defaultdict(lambda:defaultdict(list))
    for q,d in zip(items,delta,strict=True):
        groups[q.area][q.group or q.id].append(d)
    sums = np.zeros(REPS)
    sizes = np.zeros(REPS)
    units = []
    for block in groups.values():
        ds = [sum(x) for x in block.values()]
        units.extend(ds)
        idx = rng.integers(0,len(ds),(REPS,len(ds)))
        sums += np.asarray(ds)[idx].sum(axis=1)
        sizes += np.asarray([len(x) for x in block.values()])[idx].sum(axis=1)
    lo,hi = np.percentile(sums/sizes*100,[2.5,97.5])
    return dict(units=len(units),delta_pp=100*sum(delta)/len(delta),
                low95_pp=float(lo),high95_pp=float(hi),p=sign_test(units))


def score(rows):
    stats = Counter()
    changes = []
    for gold,a,b,c in rows:
        pick = vote([a,b,c])[0]
        hit = pick == gold
        gain = hit and a != gold
        loss = not hit and a == gold
        changes.append(int(gain)-int(loss))
        stats.update(dict(n=1,qwen4=a==gold,gemma=b==gold,llama=c==gold,trio=hit,
            gains=gain,losses=loss,invalid_qwen=a is None,
            gains_on_invalid=gain and a is None, gains_on_valid=gain and a is not None,
            gemma_only=b==gold and gold not in (a,c),llama_only=c==gold and gold not in (a,b),
            both_cover=a!=gold and b==c==gold,oracle=gold in (a,b,c),
            fallback=next((x for x in (a,b,c) if x is not None),None)==gold,
            override=a is not None and b is not None and b==c!=a,
            no_correct=gold not in (a,b,c)))
    return dict(stats),changes


def main():
    out = ROOT/"runs"/"cross-bench"
    out.mkdir(exist_ok=True)
    val,vc,configs = checked_run(ROOT/"runs"/"mmlu-pro-validation-28-t2048",28)
    ranking = calibration(val,vc)
    if tuple(sorted(ranking,key=ranking.get,reverse=True))!=NAMES:
        raise ValueError("Ordem de desempate mudou")
    primary, pairs, sensitivity, quality = [], [], [], []
    domains, consistency = [], []
    rng = np.random.default_rng(SEED)
    for label,(slug,n) in SOURCES.items():
        folder = ROOT/"runs"/(slug+"-t2048")
        items,calls,cfg = checked_run(folder,n)
        if any(cfg[m]["revision"]!=configs[m]["revision"] or cfg[m]["temperature"]!=0
               or cfg[m]["seed_start"]!=42 for m in NAMES):
            raise ValueError("Configuração inesperada")
        if {q.group for q in items} & {q.group for q in val}:
            raise ValueError("Sobreposição com validação")
        rows = [(q.answer,*(calls[m][i]["vote"] for m in NAMES)) for i,q in enumerate(items)]
        if len({q.group for q in items}) != (100 if label=="GSM-Symbolic" else n):
            raise ValueError("Número de grupos inesperado")
        for area in sorted({q.area for q in items}):
            subset = [r for q,r in zip(items,rows) if q.area==area]
            domains.append(dict(benchmark=label,area=area,**score(subset)[0]))
        if label=="GSM-Symbolic":
            for name in NAMES:
                hits = defaultdict(list)
                for q,c in zip(items,calls[name]):
                    hits[q.group].append(c["correct"])
                consistency.append(dict(model=name,groups=len(hits),
                    always=sum(all(x) for x in hits.values()),
                    mixed=sum(any(x) and not all(x) for x in hits.values()),
                    never=sum(not any(x) for x in hits.values())))
        stat,d = score(rows)
        primary.append(dict(benchmark=label,**stat,**inference(items,d,rng)))
        for name in NAMES:
            valid = [c for c in calls[name] if c["vote"] is not None]
            correct = sum(c["correct"] for c in valid)
            quality.append(dict(benchmark=label,model=name,n=n,correct=correct,invalid=n-len(valid),
                        truncated=sum(c["finish"]=="length" for c in calls[name]),
                        pct=100*correct/n,valid_pct=100*correct/len(valid)))
        complete = [r for r in rows if None not in r]
        for scope,subset in (("all",rows),("valid_trio",complete)):
            for i,j in combinations(range(1,4),2):
                observations = [(r[0],r[i],r[j]) for r in subset]
                ps = pair_stats(observations)
                decisions = sum(vote([a,b])[0]==g for g,a,b in observations)
                pairs.append(dict(benchmark=label,scope=scope,a=NAMES[i-1],b=NAMES[j-1],
                                  pair_vote=decisions,**ps))
        for scope,subset in (("valid_trio",complete),
                             ("valid_qwen",[r for r in rows if r[1] is not None])):
            sensitivity.append(dict(benchmark=label,scope=scope,**score(subset)[0]))
        if label=="GPQA-Diamond":
            clean = [r for r,q in zip(rows,items) if len(set(" ".join(x.split()) for x in q.options))==4]
            sensitivity.append(dict(benchmark=label,scope="unique_options",**score(clean)[0]))
    for row,p in zip(primary,holm([r["p"] for r in primary])):
        row["p_holm"] = p
        print(row)
    for stem,records in (("vote",primary),("pairs",pairs),("sensitivity",sensitivity),("quality",quality),
                         ("areas",domains),("gsm_groups",consistency)):
        write_csv(out/(stem+".csv"),records)
    (out/"method.json").write_text(json.dumps(dict(sources=SOURCES,validation=ranking,
        seed=SEED,replicates=REPS,reference="qwen4",ties=NAMES,
        ci="Paired percentile bootstrap within area, resample entire source groups",
        p="Two-sided exact paired sign permutation by source group, Holm over four tests"),indent=2))


if __name__=="__main__":
    main()
