"""Paired, exploratory diagnostics on the completed five-family MMLU-Pro run."""
import csv
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np

from harness.analysis import committee_extract, vote
from harness.plan import Item, digest
from scripts.audit_baseline import write_csv
from scripts.pairs import assignments

PHASES = ('r0','solo','r1','r2','r3')


def read(folder):
    cfg = json.loads((folder/'manifest.json').read_text())
    items = [Item.model_validate(q) for q in json.loads((folder/'items.json').read_text())]
    assert cfg['live'] and len(items) == len({q.group or q.id for q in items}) == 250
    assert digest([q.model_dump() for q in items]) == cfg['items']
    pairs = list(assignments(items, cfg['models']))
    assert digest(pairs) == cfg['assignments']
    calls = {}
    def add(task, data):
        step, arm, i, actor = json.loads(task)
        c = json.loads(data) if isinstance(data, str) else data
        val = committee_extract(c['content'],items[i]) if c['finish']=='stop' else None
        assert val == c['vote']
        key = step,arm,i,tuple(actor)
        assert key not in calls
        calls[key] = val
    initial = json.loads((folder/'initial.json').read_text())
    assert digest(list(initial.values())) == cfg['initial']
    for key,c in initial.items():
        add(key,c)
    with closing(sqlite3.connect((folder/'calls.sqlite').resolve().as_uri()+'?mode=ro',uri=True)) as db:
        for task,data in db.execute('select task,response from calls'):
            add(task,data)
    assert len(calls)-len(initial) == sum(cfg['planned'].values()) == 27000
    with (folder/'votes.csv').open() as f:
        saved = {(r['pair'],r['item'],r['phase']):r for r in csv.DictReader(f)}
    assert len(saved) == len(pairs)*5
    return items,pairs,calls,saved


def main():
    root = Path(__file__).resolve().parents[1]
    folder = root/'runs/pairs-v1-live-qwen4-gemma-llama-gpt-6-luna-claude-haiku-5-5'
    items,pairs,calls,saved = read(folder)
    by_pair = defaultdict(list)
    individual = defaultdict(list)
    changes = defaultdict(Counter)
    initial = defaultdict(list)
    origins = defaultdict(Counter)
    members = defaultdict(list)
    for arm,i,actors in pairs:
        q = items[i]
        kind = 'hom' if actors[0][0] == actors[1][0] else 'het'
        scores, expected, ties, consensus = [], [], [], []
        for phase,step in zip(PHASES,[0,1,1,2,3]):
            branch = {'r0':'initial','solo':'solo'}.get(phase,arm)
            a,b = [calls[step,branch,i,actor] for actor in actors]
            dec,tie = vote([a,b])
            r = saved[arm,q.id,phase]
            assert (a or '',b or '',dec or '',str(dec==q.answer),str(tie)) == tuple(
                r[k] for k in ('vote1','vote2','decision','correct','tie'))
            scores.append(int(dec == q.answer))
            expected.append((int(dec==q.answer) + int(vote([b,a])[0]==q.answer))/2)
            ties.append(tie)
            consensus.append(int(a == b == q.answer))
            for actor,v in zip(actors,(a,b)):
                individual[kind,actor[0],phase].append((v == q.answer,v is None))
        # R0 and solo hits per member, in the order of the pair name (hom: by replica).
        ordered = sorted(actors,key=lambda a: (arm.split('+').index(a[0]),a[1]))
        members[arm].append([int(calls[step,branch,i,a]==q.answer)
                             for step,branch in ((0,'initial'),(1,'solo')) for a in ordered])
        by_pair[arm].append(scores+expected+ties+consensus)
        if kind == "het":
            start = [calls[0,"initial",i,a] for a in actors]
            solo_pair = [calls[1,"solo",i,a] for a in actors]
            initial[arm].append([int(calls[0,"initial",i,next(a for a in actors if a[0]==m)]==q.answer)
                                 for m in arm.split("+")])
            for label,phase,results in [("r0",0,start),("solo",1,solo_pair)]:
                group = "invalid" if None in results else "valid"
                origins[label,group].update(n=1,gains=int(scores[4]>scores[phase]),
                                             losses=int(scores[4]<scores[phase]))
        for actor,peer in (actors,actors[::-1]):
            before = calls[0,'initial',i,actor]
            partner = calls[0,'initial',i,peer]
            solo = calls[1,'solo',i,actor]
            after = calls[1,arm,i,actor]
            if not before or not partner or (before==q.answer)==(partner==q.answer):
                continue
            direction = 'correct' if partner==q.answer else 'protect'
            c = changes[peer[0],actor[0],direction]
            c.update(n=1,solo=int(solo==q.answer),r1=int(after==q.answer),
                     invalid=int(after is None),adopted=int(after==partner))
    summary, contrasts = [], []
    rng = np.random.default_rng(42)
    idx = rng.integers(0,len(items),(10000,len(items)))
    def compare(group,contrast,delta):
        lo,hi = np.percentile(delta[idx].mean(axis=1)*100,[2.5,97.5])
        contrasts.append(dict(group=group,contrast=contrast,pp=round(delta.mean()*100,3),
                              lo=round(float(lo),3),hi=round(float(hi),3)))
    arrays = defaultdict(list)
    for arm, rows in by_pair.items():
        mat = np.array(rows)
        a,b = arm.split('+')
        kind = 'hom' if a == b else 'het'
        arrays[kind].append(mat)
        if 'llama' not in arm:
            arrays[kind+'_no_llama'].append(mat)
        base,solo,r1,r2,r3 = mat[:,:5].T
        summary.append(dict(pair=arm,**dict(zip(PHASES,mat[:,:5].sum(0).astype(int))),
            gain=int((r3>base).sum()),loss=int((r3<base).sum()),
            gain_vs_solo=int((r3>solo).sum()),loss_vs_solo=int((r3<solo).sum()),
            r3_tie_average_pct=round(mat[:,9].mean()*100,2)))
        if kind == 'het':
            start = np.array(initial[arm])
            best = start.mean(0).argmax()
            compare(arm,'r3-higher_observed_r0',r3-start[:,best])
            print(arm, start.sum(0), r3.sum())
        compare(arm,'r3-solo',r3-solo)
        compare(arm,'r3-r0',r3-base)
    for kind,values in arrays.items():
        mat = np.mean(values,axis=0)
        print(kind, np.round(mat.mean(0)*100,2))
        for x,y in [(2,1),(4,0),(4,1),(4,2),(7,6),(9,6),(9,7)]:
            compare(kind,PHASES[x%5]+'-'+PHASES[y%5]+('_tie_average' if x>=5 else ''),mat[:,x]-mat[:,y])
    for x in (0,1,2,4,9):
        compare('het-hom',PHASES[x%5]+('_tie_average' if x>=5 else ''),
                np.mean(arrays['het'],0)[:,x]-np.mean(arrays['hom'],0)[:,x])
    # Pair vote vs one model alone. Heterogeneous reference: member with more R0 hits (chosen on
    # the same items). Homogeneous reference: mean of the two replicas.
    alone = []
    gaps = defaultdict(list)
    for arm,rows in by_pair.items():
        mat,single = np.array(rows),np.array(members[arm])
        a,b = arm.split('+')
        start,solo = single[:,:2],single[:,2:]
        if a == b:
            ref,ref_solo,name = start.mean(1),solo.mean(1),a
        else:
            k = start.sum(0).argmax()
            ref,ref_solo,name = start[:,k],solo[:,k],(a,b)[k]
        kinds = ['hom'] if a == b else ['het']
        if 'llama' not in arm:
            kinds.append(kinds[0]+'_no_llama')
        for x,phase in ((0,'r0'),(2,'r1'),(4,'r3')):
            for kind in kinds:
                gaps[kind,phase+'-best_alone'].append(mat[:,x]-ref)
                gaps[kind,phase+'-mean_alone'].append(mat[:,x]-start.mean(1))
                gaps[kind,phase+'-best_alone_solo'].append(mat[:,x]-ref_solo)
        delta = mat[:,4]-ref
        lo,hi = np.percentile(delta[idx].mean(axis=1)*100,[2.5,97.5])
        alone.append(dict(pair=arm,first=int(start[:,0].sum()),second=int(start[:,1].sum()),
            reference=name,alone=float(ref.sum()),r0=int(mat[:,0].sum()),r1=int(mat[:,2].sum()),
            r3=int(mat[:,4].sum()),pp=round(delta.mean()*100,3),
            lo=round(float(lo),3),hi=round(float(hi),3)))
    for (kind,contrast),values in gaps.items():
        compare(kind,contrast,np.mean(values,axis=0))
    for suffix in ('','_no_llama'):
        diff = np.mean(arrays['het'+suffix],0)-np.mean(arrays['hom'+suffix],0)
        compare('het-hom'+suffix,'r1-solo',diff[:,2]-diff[:,1])
    print(origins)
    out = folder/'analysis'
    out.mkdir(exist_ok=True)
    write_csv(out/'contrasts.csv',contrasts)
    write_csv(out/'pairs.csv',summary)
    write_csv(out/'alone.csv',alone)
    write_csv(out/'individual.csv',[dict(kind=k,model=m,phase=p,n=len(v),correct=sum(a for a,b in v),
              invalid=sum(b for a,b in v)) for (k,m,p),v in sorted(individual.items())])
    write_csv(out/'directions.csv',[dict(sender=s,receiver=r,condition=d,**v)
             for (s,r,d),v in sorted(changes.items())])


if __name__ == '__main__':
    main()
