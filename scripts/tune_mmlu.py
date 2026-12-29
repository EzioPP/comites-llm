"""Paired Qwen4 hardware comparison on validation questions only."""
import concurrent.futures
import hashlib
import json
import statistics
import subprocess
import time

from harness.analysis import extract
from harness.mmlu import sample
from harness.plan import Item

SOURCE = ("https://datasets-server.huggingface.co/rows?dataset=TIGER-Lab%2FMMLU-Pro"
          "&config=default&split=validation&offset=0&length=100")
COUNT = 28


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(path)


def questions(root, api):
    path = root/"data"/"mmlu-tune-validation.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print("Baixando validação MMLU-Pro do Hugging Face...",flush=True)
        try:
            data = api(SOURCE)
        except (OSError,ValueError):
            raw = subprocess.check_output(["curl","-fsSL","--retry","3","--max-time","90",SOURCE])
            data = json.loads(raw)
        rows = data["rows"]
        if len(rows) != data["num_rows_total"] or any(x.get("truncated_cells") for x in rows):
            raise ValueError("Amostra incompleta recebida do Hugging Face")
        items = sample([x["row"] for x in rows], "validation", COUNT, 42, set())
        save(path, dict(source=SOURCE,seed=42,items=[q.model_dump() for q in items]))
    raw = path.read_bytes()
    items = [Item.model_validate(d) for d in json.loads(raw)["items"]]
    if len(items) != COUNT or len({q.group for q in items}) != COUNT:
        raise ValueError("Amostra de validação inválida")
    return items, hashlib.sha256(raw).hexdigest()


def measure(n, items, api, url, alias="qwen4", *, offset=0, max_tokens=512, system=None):
    def one(entry):
        i, q = entry
        opts = [f"{chr(65+j)}. {s}" for j,s in enumerate(q.options)]
        payload = dict(model=alias,temperature=0,seed=42+i,max_tokens=max_tokens,
                       messages=[dict(role="system",content=system or "Give a brief justification. End with FINAL: followed by one option letter."),
                                 dict(role="user",content="\n".join([q.question,*opts]))])
        start = time.monotonic()
        data = api(url+"/v1/chat/completions",payload)
        choice, usage = data["choices"][0], data["usage"]
        text = choice["message"]["content"] or ""
        answer = extract(text,q)
        return dict(item=q.id,area=q.area,seconds=time.monotonic()-start,
                    prompt=usage["prompt_tokens"],generated=usage["completion_tokens"],
                    finish=choice["finish_reason"],answer=answer,correct=answer==q.answer and choice["finish_reason"]=="stop",
                    content=text)

    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(n) as pool:
        calls = list(pool.map(one,enumerate(items, offset)))
    elapsed = time.monotonic()-start
    return metrics(n,calls,elapsed)


def metrics(n,calls,elapsed):
    valid = sum(c["answer"] is not None and c["finish"]=="stop" for c in calls)
    return dict(concurrency=n,seconds=elapsed,calls=calls,valid=valid,
                truncated=sum(c["finish"]=="length" for c in calls),
                correct=sum(c["correct"] for c in calls),valid_per_minute=60*valid/elapsed,
                mean_latency=statistics.mean(c["seconds"] for c in calls),
                output_tokens_per_second=sum(c["generated"] for c in calls)/elapsed)


def summary(reports):
    rows = []
    for name, report in reports.items():
        result = report["results"][0]
        rows.append(dict(profile=name,peak_mib=report["peak_total_vram_mib"],
                         **{k:v for k,v in result.items() if k!="calls"}))
    if not rows:
        return rows, None
    base = rows[0]
    for row in rows:
        row["gain_pct"] = (100*(row["valid_per_minute"]/base["valid_per_minute"]-1)
                           if base["valid_per_minute"] else None)
    eligible = [r for r in rows if r["valid"] == COUNT and r["correct"] >= base["correct"]]
    best = max(eligible,key=lambda r:r["valid_per_minute"]) if eligible else None
    return rows, best["profile"] if best else None


def tune(folder, params, profiles, run_profile, output, api, root):
    items, fingerprint = questions(root,api)
    print("MMLU-Pro, validação:",len(items),"questões de",len({q.area for q in items}),"áreas",flush=True)
    reports, errors = {}, {}
    for name,(mib,slots) in profiles.items():
        try:
            free = int(output("nvidia-smi","--id=0","--query-gpu=memory.free",
                              "--format=csv,noheader,nounits"))
            # Previous resident footprint ~3 GiB, leave at least another GiB.
            required = mib + 4096 + (512 if slots==4 else 0)
            if free < required:
                raise RuntimeError(f"VRAM livre {free} MiB, mínimo estimado {required} MiB")
            reports[name] = run_profile(folder/name,name,*params,items=items)
        except (SystemExit, OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            errors[name] = str(exc)
            print(name, exc, flush=True)
            if not reports:
                raise
        rows, best = summary(reports)
        save(folder/"tuning.json",dict(sample_sha256=fingerprint,rows=rows,
                                       errors=errors,candidate=best))
    print("Perfil | tokens/s | válidas/min | válidas | truncadas | acertos | pico MiB")
    for row in rows:
        print("{profile} | {output_tokens_per_second:.2f} | {valid_per_minute:.2f} | "
              "{valid} | {truncated} | {correct} | {peak_mib}".format(**row))
    print("Candidato para repetir a medição:",best or "nenhum")
    print(folder/"tuning.json")
    if errors:
        raise SystemExit("Comparação parcial. Consulte tuning.json.")


def rescore(folder, sample_file):
    raw = sample_file.read_bytes()
    prior = json.loads((folder/"tuning.json").read_text())
    if hashlib.sha256(raw).hexdigest() != prior["sample_sha256"]:
        raise ValueError("A amostra não corresponde à execução")
    items = [Item.model_validate(d) for d in json.loads(raw)["items"]]
    reports, changes = {}, []
    for row in prior["rows"]:
        name = row["profile"]
        report = json.loads((folder/name/"benchmark.json").read_text())
        result, = report["results"]
        calls = result["calls"]
        if [c["item"] for c in calls] != [q.id for q in items]:
            raise ValueError("Ordem de itens incompatível")
        for call, q in zip(calls,items):
            answer = extract(call["content"],q)
            if answer != call["answer"]:
                changes.append(dict(profile=name,item=q.id,old=call["answer"],new=answer))
            call.update(answer=answer,correct=answer==q.answer and call["finish"]=="stop")
        report["results"] = [metrics(result["concurrency"],calls,result["seconds"])]
        reports[name] = report
    rows, best = summary(reports)
    updated = dict(prior,rows=rows,candidate=best,changes=changes,extractor="choice-v3")
    save(folder/"tuning-rescored.json",updated)
    return updated


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description="Reavaliar o benchmark local sem inferência")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    result = rescore(args.folder,Path("data/mmlu-tune-validation.json"))
    for row in result["rows"]:
        print("{profile}: {valid} válidas, {correct} acertos, {valid_per_minute:.2f}/min, "
              "{gain_pct:+.1f}%".format(**dict(row,gain_pct=row["gain_pct"] or 0)))
    print("Candidato:",result["candidate"])
