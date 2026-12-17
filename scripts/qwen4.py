"""CachyOS local Qwen4 server and HTTP benchmark. Python 3.11+."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import time
import urllib.request

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
BASE = "Qwen4-35B-A3B-UD-Q4_K_M"
ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "data" / BASE
URL = "http://127.0.0.1:18084"


def output(*args):
    return sp.check_output(args, text=True, stderr=sp.STDOUT).strip()


def api(url, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, body, {"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=300) as response:
        return json.load(response)


def weights():
    MODELS.mkdir(parents=True, exist_ok=True)
    meta = MODELS / "revision.json"
    if not meta.exists():
        data = api(f"https://huggingface.co/api/models/{REPO}?blobs=true")
        files = {s["rfilename"]:s["lfs"] for s in data["siblings"]
                 if s["rfilename"].startswith("UD-Q4_K_M/") and s.get("lfs")}
        meta.write_text(json.dumps(dict(sha=data["sha"], files=files)))
    manifest = json.loads(meta.read_text())
    sha = manifest["sha"]
    if not re.fullmatch("[a-f0-9]{40}", sha):
        raise ValueError("Revisão inválida")
    paths = []
    for i in (1,2):
        name = f"{BASE}-{i:05d}-of-00002.gguf"
        remote = "UD-Q4_K_M/" + name
        info = manifest["files"][remote]
        dest = MODELS / name
        part = dest.with_suffix(".partial")
        if not dest.exists():
            done = part.stat().st_size if part.exists() else 0
            if shutil.disk_usage(MODELS).free < info["size"]-done+2**30:
                raise SystemExit("Espaço insuficiente no disco")
            if done < info["size"]:
                sp.run(["curl","-fL","--retry","3","-C","-","-o",str(part),
                        f"https://huggingface.co/{REPO}/resolve/{sha}/{remote}"],check=True)
        src = dest if dest.exists() else part
        with src.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest() != info["sha256"]:
                raise SystemExit(f"SHA-256 incorreto. Verifique {src}")
        if src == part:
            part.rename(dest)
        paths.append(dest)
    return paths[0], sha


def ask(i):
    payload = dict(model="qwen4", temperature=0, max_tokens=256, seed=42+i,
                   messages=[dict(role="user",content=f"Starting at {100+i}, list the next 150 consecutive integers, separated by commas. Output only numbers.")])
    start = time.monotonic()
    data = api(URL+"/v1/chat/completions",payload)
    usage = data["usage"]
    if usage["completion_tokens"] <= 0:
        raise ValueError("Sem tokens gerados")
    return dict(seconds=time.monotonic()-start, prompt=usage["prompt_tokens"],
                generated=usage["completion_tokens"], finish=data["choices"][0]["finish_reason"])


def bench(n):
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(n) as pool:
        calls = list(pool.map(ask,range(n*10,n*10+6)))
    elapsed = time.monotonic()-start
    return dict(concurrency=n, seconds=elapsed, calls_per_second=len(calls)/elapsed,
                output_tokens_per_second=sum(c["generated"] for c in calls)/elapsed, calls=calls)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--install", action="store_true",help="Instalar pacotes do CachyOS via pacman")
    p.add_argument("--serve", action="store_true",help="Manter servidor ativo após medir")
    args = p.parse_args()
    if os.geteuid() == 0:
        p.error("Execute como usuário comum")
    try:
        gpu = output("nvidia-smi","--query-gpu=name,memory.total,memory.free","--format=csv")
    except (OSError, sp.CalledProcessError):
        raise SystemExit("GPU indisponível. Execute no terminal do CachyOS com nvidia-smi funcional.")
    print(gpu,flush=True)
    if args.install:
        sp.run(["sudo","pacman","-S","--needed","llama-cpp","ggml-cuda","curl"],check=True)
    if not shutil.which("llama-server"):
        p.error("llama-server ausente. Use --install")
    devices = output("llama-server","--list-devices")
    if not re.search(r"CUDA\d+:",devices):
        raise SystemExit("Backend CUDA indisponível\n"+devices)
    version = output("llama-server","--version")
    model, revision = weights()
    folder = ROOT/"runs"/time.strftime("qwen4-%Y%m%d-%H%M%S")
    folder.mkdir(parents=True)
    print("Logs e resultados em",folder,flush=True)
    cmd = ["llama-server","-m",str(model),"--alias","qwen4","--host","127.0.0.1",
           "--port","18084","-c","8192","-np","2","-ngl","99","--cpu-moe",
           "-ot","per_layer_token_embd=CPU"]
    with (folder/"server.log").open("w") as log:
        server = sp.Popen(cmd,stdout=log,stderr=sp.STDOUT)
        try:
            start = time.monotonic()
            while True:
                if server.poll() is not None or time.monotonic()-start > 600:
                    raise SystemExit(f"Falha ao iniciar. Veja {folder}/server.log")
                try:
                    if api(URL+"/health").get("status") == "ok":
                        break
                except OSError:
                    pass
                time.sleep(2)
            startup = time.monotonic()-start
            time.sleep(1)
            if server.poll() is not None:
                raise SystemExit("Servidor encerrou durante a inicialização")
            ask(0)
            with (folder/"gpu.csv").open("w") as trace:
                monitor = sp.Popen(["nvidia-smi","--query-gpu=memory.used,utilization.gpu",
                                    "--format=csv,noheader,nounits","-lms","500"],stdout=trace)
                try:
                    results = [bench(n) for n in (1,2)]
                finally:
                    monitor.terminate()
                    monitor.wait()
            samples = (folder/"gpu.csv").read_text().splitlines()
            peak = max(int(row.split(",")[0]) for row in samples if row.split(",")[0].strip().isdigit())
            report = dict(gpu=gpu,devices=devices,version=version,revision=revision,command=cmd,
                          startup_seconds=startup,peak_total_vram_mib=peak,results=results)
            (folder/"benchmark.json").write_text(json.dumps(report,indent=2))
            for r in results:
                print(r["concurrency"], "requisições concorrentes,",round(r["output_tokens_per_second"],2),"tokens/s")
            print("Pico total de VRAM em MiB",peak)
            if args.serve:
                print(URL+"/v1/chat/completions",flush=True)
                server.wait()
        finally:
            if server.poll() is None:
                server.terminate()
                server.wait()


if __name__ == "__main__":
    main()
