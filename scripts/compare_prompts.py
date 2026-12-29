"""Paired comparison of real validation responses, keeping simulations separate."""
import json
import sqlite3
from contextlib import closing

from harness.plan import digest
from scripts.audit_baseline import NAMES, load_run, write_csv
from scripts.review import SYSTEM, payload, qwen4


def read_validation(folder, items, baseline, words):
    manifest = json.loads((folder/"manifest.json").read_text())
    system = SYSTEM.replace("60 words", f"{words} words")
    if (not manifest["live"] or manifest["debate"] or manifest["system"] != system
            or manifest["initial"] != digest(baseline)
            or manifest["items"] != digest([q.model_dump() for q in items])):
        raise ValueError(f"Validação incompatível em {folder}")
    calls = {name:[None]*len(items) for name in NAMES}
    with closing(sqlite3.connect((folder/"calls.sqlite").resolve().as_uri()+"?mode=ro",uri=True)) as db:
        for task, request, response in db.execute("SELECT task,request,response FROM calls"):
            _, _, name, i = json.loads(task)
            expected = payload(items[i],i,name,NAMES,None,system)
            if json.loads(request) != expected or calls[name][i] is not None:
                raise ValueError(f"Chamada incompatível para {name} em {i}")
            call = json.loads(response)
            call["generated"] = call["usage"]["completion_tokens"]
            calls[name][i] = call
    if any(None in rows for rows in calls.values()):
        raise ValueError(f"Validação incompleta em {folder}")
    return calls


def compare(root, items, baseline, limits):
    runs = {"original":baseline}
    for words in limits:
        prefix = "review-v2-" if words == 60 else "review-v2-200w-"
        folder = root/(prefix+"validation-28-live")
        runs[str(words)] = read_validation(folder,items,baseline,words)
    rows = []
    print("Prompt | Modelo | Acertos | Inválidas | Truncadas | Tokens | Ganhos/perdas vs. original")
    for prompt, calls in runs.items():
        for name in (*NAMES, "total"):
            models = NAMES if name == "total" else [name]
            pairs = [(q,baseline[m][i],calls[m][i]) for m in models for i,q in enumerate(items)]
            row = dict(prompt=prompt,model=name,n=len(pairs),
                       correct=sum(c["vote"]==q.answer for q,b,c in pairs),
                       invalid=sum(c["vote"] is None for q,b,c in pairs),
                       truncated=sum(c["finish"]=="length" for q,b,c in pairs),
                       tokens=sum(c["generated"] for q,b,c in pairs),
                       gains=sum(c["vote"]==q.answer!=b["vote"] for q,b,c in pairs),
                       losses=sum(b["vote"]==q.answer!=c["vote"] for q,b,c in pairs))
            rows.append(row)
            print("{prompt} | {model} | {correct}/{n} | {invalid} | {truncated} | {tokens} | +{gains}/-{losses}".format(**row))
    out = root/"prompt-comparison"
    out.mkdir(exist_ok=True)
    write_csv(out/f"through-{limits[-1]}.csv",rows)
    return rows


if __name__ == "__main__":
    root = qwen4.ROOT/"runs"
    items, baseline = load_run(root/"mmlu-pro-validation-28-t2048")
    latest = root/"review-v2-200w-validation-28-live"/"calls.sqlite"
    compare(root,items,baseline,(60,200) if latest.exists() else (60,))
