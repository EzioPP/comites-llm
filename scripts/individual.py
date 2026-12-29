"""Run the three remaining individual benchmarks, preserving the MMLU-Pro runs."""
import argparse
import hashlib
import json
import socket
import subprocess
import sys

from harness.analysis import normalize
from harness.benchmarks import SOURCES
from harness.plan import Item
from scripts import qwen4
from scripts.baseline import PROFILES, MAX_TOKENS, collect
from scripts.pilot_models import prepare
from scripts.tune_mmlu import save

FILES = {"gsm_symbolic":"gsm", "math":"math5-rational", "gpqa_diamond":"gpqa"}
CHOICE = "Give a brief justification. End with FINAL: followed by one option letter."
NUMBER = ("Give a brief justification. End on a separate line with FINAL: followed by "
          "the exact number only. Use an integer, decimal with a decimal point or a "
          "fraction a/b. Do not include units or thousands separators.")


def sample(root, dataset):
    path = root/"data"/(FILES[dataset]+".jsonl")
    meta = path.with_suffix(".meta.json")
    if not path.exists() and not meta.exists():
        subprocess.run([sys.executable,"-m","harness.benchmarks",dataset,str(path)],
                       check=True,cwd=root)
    raw = path.read_bytes()
    info = json.loads(meta.read_text())
    sha = hashlib.sha256(raw).hexdigest()
    items = [Item.model_validate_json(line) for line in raw.splitlines() if line.strip()]
    _,_,split,n = SOURCES[dataset]
    if (info["dataset"] != dataset or info["expected_source_split"] != split
            or info["sha256"] != sha or info["count"] != n or len(items) != n
            or len({q.id for q in items}) != n or any(
                len(q.options) != (4 if dataset=="gpqa_diamond" else 0)
                or normalize(q.answer,q) != q.answer for q in items)):
        raise ValueError(f"Amostra incompatível em {path}")
    return items,info


def evaluate(root, dataset, items, info, models, version):
    folder = root/"runs"/f"individual-{FILES[dataset]}-t{MAX_TOKENS}"
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = folder/"sample.json"
    if snapshot.exists():
        frozen = json.loads(snapshot.read_text())
        if frozen["meta"] != info or frozen["items"] != [q.model_dump() for q in items]:
            raise ValueError(f"Amostra alterada em {folder}")
    else:
        save(snapshot,dict(meta=info,items=[q.model_dump() for q in items]))
    sha = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    single = dataset=="gpqa_diamond"
    results = {}
    for name,profile in PROFILES.items():
        model,revision = models[name]
        results[name] = collect(folder,name,items,sha,revision,version,
            lambda: qwen4.serving(folder/name,profile,model,name,single_slot=single),
            system=CHOICE if single else NUMBER, concurrency=1 if single else 2)
        save(folder/"summary.json",dict(dataset=dataset,sample_sha256=sha,
             max_tokens=MAX_TOKENS,models=results))
        print(dataset,name,results[name],flush=True)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",choices=FILES,nargs="+")
    p.add_argument("--prepare-only",action="store_true")
    args = p.parse_args()
    root = qwen4.ROOT
    ready,failed = {},[]
    for key in dict.fromkeys(args.dataset or FILES):
        try:
            ready[key] = sample(root,key)
            print(key,len(ready[key][0]),"itens verificados",flush=True)
        except (OSError,ValueError,KeyError,subprocess.CalledProcessError) as exc:
            print(f"{key} pendente: {exc}",file=sys.stderr)
            failed.append(key)
    if ready and not args.prepare_only:
        if "CUDA0:" not in qwen4.output("llama-server","--list-devices"):
            raise SystemExit("CUDA indisponível. Execute no host com GPU.")
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1",18084)) == 0:
                raise SystemExit("Porta 18084 ocupada")
        version = qwen4.output("llama-server","--version")
        models = {m:qwen4.weights() if m=="qwen4" else prepare(m) for m in PROFILES}
        for key,(items,info) in ready.items():
            evaluate(root,key,items,info,models,version)
    if failed:
        raise SystemExit("Pendentes: "+", ".join(failed)+". Repita o comando após resolver o acesso.")


if __name__=="__main__":
    main()
