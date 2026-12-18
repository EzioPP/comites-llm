"""Sequential local validation of the two smaller committee members."""
import argparse
import json
import re
import socket
import subprocess
import time

from scripts import qwen4 as server
from scripts.tune_mmlu import questions, save

MODELS = {
    "llama": ("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"),
    "gemma": ("unsloth/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-Q4_K_M.gguf"),
}


def prepare(alias):
    repo, name = MODELS[alias]
    directory = server.ROOT/"data"/name.removesuffix(".gguf")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/"revision.json"
    if not path.exists():
        data = server.api(f"https://huggingface.co/api/models/{repo}?blobs=true")
        found = [s["lfs"] for s in data["siblings"] if s["rfilename"] == name and s.get("lfs")]
        if len(found) != 1 or not re.fullmatch("[a-f0-9]{40}",data["sha"]):
            raise ValueError(f"Arquivo ou revisão indisponível em {repo}")
        save(path,dict(repo=repo,name=name,sha=data["sha"],info=found[0]))
    meta = json.loads(path.read_text())
    if (meta["repo"],meta["name"]) != (repo,name):
        raise ValueError("Metadados incompatíveis")
    sha = meta["sha"]
    server.download_file(directory/name,meta["info"],f"https://huggingface.co/{repo}/resolve/{sha}/{name}")
    return directory/name, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    try:
        gpu = server.output("nvidia-smi","--query-gpu=name,memory.total,memory.free","--format=csv")
        devices = server.output("llama-server","--list-devices")
    except (OSError,subprocess.CalledProcessError):
        parser.error("Execute no CachyOS com nvidia-smi e llama-server disponíveis.")
    if not re.search(r"CUDA\d+:",devices):
        parser.error("CUDA indisponível")
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1",18084)) == 0:
            parser.error("Encerre o servidor anterior na porta 18084")
    version = server.output("llama-server","--version")
    items, fingerprint = questions(server.ROOT,server.api)
    folder = server.ROOT/"runs"/time.strftime("pilot-models-%Y%m%d-%H%M%S")
    folder.mkdir(parents=True)
    summary = dict(sample_sha256=fingerprint,models={})
    for alias in ([args.model] if args.model else MODELS):
        model, sha = prepare(alias)
        report = server.run_profile(folder/alias,alias,model,sha,gpu,devices,version,
                                    items=items,alias=alias)
        row = {k:v for k,v in report["results"][0].items() if k!="calls"}
        row.update(revision=sha,peak_mib=report["peak_total_vram_mib"])
        summary["models"][alias] = row
        save(folder/"summary.json",summary)
        print(alias, row, flush=True)
    print(folder/"summary.json")


if __name__ == "__main__":
    main()
