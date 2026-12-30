"""CachyOS local Qwen4 server and HTTP benchmark. Python 3.11+."""
import argparse
from contextlib import contextmanager
import concurrent.futures
import hashlib
import errno
import json
import os
from pathlib import Path
import re
import shutil
import socket
import sys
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


def holes(path):
    """Return sparse byte ranges, with exclusive ends, on supporting filesystems."""
    size = path.stat().st_size
    result = []
    with path.open("rb") as stream:
        pos = 0
        while pos < size:
            try:
                start = stream.seek(pos, os.SEEK_HOLE)
                if start >= size:
                    break
                pos = stream.seek(start, os.SEEK_DATA)
            except OSError as exc:
                if exc.errno == errno.ENXIO:
                    pos = size
                elif exc.errno in (errno.EINVAL, errno.ENOTSUP):
                    return []
                else:
                    raise
            result.append((start, pos))
    return result


def fetch_range(url, start, end, size):
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        chunk = Path(tmp)/"range"
        span = f"{start}-{end-1}"
        header = output("curl", "-fsSL", "--retry", "3", "--max-filesize",
                        str(end-start), "--range", span, "-o", str(chunk),
                        "-w", "%{http_code} %header{content-range}", url)
        if header != f"206 bytes {span}/{size}" or chunk.stat().st_size != end-start:
            raise SystemExit("Intervalo HTTP inválido. Arquivo original preservado.")
        return chunk.read_bytes()


def verify_shard(path, info, url):
    size = info["size"]
    if path.stat().st_size != size:
        raise SystemExit(f"Tamanho incorreto para SHA-256 em {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() == info["sha256"]:
            return
    gaps = holes(path) if path.suffix == ".partial" else []
    missing = sum(end-start for start,end in gaps)
    if not 0 < missing <= 64*1024**2 or len(gaps) > 32:
        raise SystemExit(f"SHA-256 incorreto, sem lacuna pequena recuperável em {path}")
    print(f"Recuperando {missing} bytes de {path.name}", flush=True)
    chunks = [(a, fetch_range(url, a, b, size)) for a,b in gaps]
    # Check a virtual reconstruction before modifying any downloaded bytes.
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for start, data in chunks + [(size, b"")]:
            while stream.tell() < start:
                block = stream.read(min(4*1024**2, start-stream.tell()))
                if not block:
                    raise SystemExit("Arquivo alterado durante verificação")
                digest.update(block)
            digest.update(data)
            stream.seek(len(data), os.SEEK_CUR)
    if digest.hexdigest() != info["sha256"]:
        raise SystemExit("A reconstrução falhou no SHA-256. Arquivo original preservado.")
    with path.open("r+b") as stream:
        for start, data in chunks:
            stream.seek(start)
            stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
        stream.seek(0)
        if hashlib.file_digest(stream, "sha256").hexdigest() != info["sha256"]:
            raise SystemExit("Falha de integridade após gravação")
    print("Arquivo recuperado e SHA-256 confirmado.", flush=True)


def download_file(dest, info, url):
    part = dest.with_suffix(".partial")
    if not dest.exists():
        done = part.stat().st_size if part.exists() else 0
        if shutil.disk_usage(dest.parent).free < info["size"]-done+2**30:
            raise SystemExit("Espaço insuficiente no disco")
        if done < info["size"]:
            sp.run(["curl","-fL","--retry","3","-C","-","-o",str(part),
                    url],check=True)
    src = dest if dest.exists() else part
    verify_shard(src, info, url)
    if src == part:
        part.rename(dest)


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
        url = f"https://huggingface.co/{REPO}/resolve/{sha}/{remote}"
        dest = MODELS / name
        download_file(dest, info, url)
        paths.append(dest)
    return paths[0], sha


def ask(i, alias="qwen4"):
    payload = dict(model=alias, temperature=0, max_tokens=256, seed=42+i,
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


PROFILES = {
    "baseline": ["--cpu-moe"],
    "fixed": ["--n-cpu-moe", "25"],
    "cache": ["--cpu-moe", "--moe-cache-mib", "8192"],
}


TUNING = {"8g-2": (8192,2), "8g-4": (8192,4), "9g-2": (9216,2),
          "9g-4": (9216,4), "10g-2": (10240,2)}


def profile_flags(profile):
    if profile in TUNING:
        mib, slots = TUNING[profile]
        # Smaller GPUs: changes where experts are kept, not the weights.
        mib = int(os.environ.get("QWEN_CACHE_MIB") or mib)
        return ["-c",str(4096*slots),"-np",str(slots),"-ngl","99",
                "--cpu-moe","--moe-cache-mib",str(mib),"--reasoning","off"]
    return ["-c","8192","-np","2","-ngl","99",*PROFILES[profile]]


@contextmanager
def serving(folder, profile, model, alias, *, single_slot=False, extra=()):
    folder.mkdir(parents=True, exist_ok=True)
    print("Perfil", profile, "em", folder, flush=True)
    flags = profile_flags(profile) if alias=="qwen4" else [
        "-c","8192","-np","2","-ngl","99","--reasoning","off"]
    if single_slot:
        flags[flags.index("-np")+1] = "1"
    cmd = ["llama-server","-m",str(model),"--alias",alias,"--host","127.0.0.1",
           "--port","18084",*flags,*extra]
    if alias=="qwen4":
        cmd.extend(["-ot","per_layer_token_embd=CPU"])
    with (folder/"server.log").open("a") as log:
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
            yield server, cmd, startup
        finally:
            if server.poll() is None:
                server.terminate()
                server.wait()


def run_profile(folder, profile, model, revision, gpu, devices, version,
                serve=False, serve_only=False, items=None, alias="qwen4"):
    with serving(folder,profile,model,alias) as (server,cmd,startup):
        if serve_only:
            print(URL+"/v1/chat/completions",flush=True)
            server.wait()
            return
        ask(0, alias)
        with (folder/"gpu.csv").open("w") as trace:
            monitor = sp.Popen(["nvidia-smi","--query-gpu=memory.used,utilization.gpu",
                                "--format=csv,noheader,nounits","-lms","500"],stdout=trace)
            try:
                if items is None:
                    results = [bench(n) for n in (1,2)]
                else:
                    from scripts.tune_mmlu import measure
                    n = TUNING[profile][1] if alias=="qwen4" else 2
                    results = [measure(n, items, api, URL, alias)]
            finally:
                monitor.terminate()
                monitor.wait()
        samples = (folder/"gpu.csv").read_text().splitlines()
        peak = max(int(row.split(",")[0]) for row in samples if row.split(",")[0].strip().isdigit())
        report = dict(profile=profile,gpu=gpu,devices=devices,version=version,revision=revision,command=cmd,
                      startup_seconds=startup,peak_total_vram_mib=peak,results=results)
        (folder/"benchmark.json").write_text(json.dumps(report,indent=2))
        for r in results:
            print(r["concurrency"], "requisições concorrentes,",round(r["output_tokens_per_second"],2),"tokens/s")
        print("Pico total de VRAM em MiB",peak)
        if serve:
            print(URL+"/v1/chat/completions",flush=True)
            server.wait()
        return report


def comparison(reports):
    base = {r["concurrency"]: r["output_tokens_per_second"]
            for r in reports["baseline"]["results"]}
    rows = []
    for name, report in reports.items():
        for r in report["results"]:
            n = r["concurrency"]
            rate = r["output_tokens_per_second"]
            rows.append(dict(profile=name, concurrency=n, tokens_s=rate,
                             gain_pct=100*(rate/base[n]-1),
                             peak_mib=report["peak_total_vram_mib"]))
    return rows


def compare(folder, params):
    reports, errors = {}, {}
    for name in PROFILES:
        try:
            if name != "baseline":
                free = int(output("nvidia-smi", "--id=0", "--query-gpu=memory.free",
                                  "--format=csv,noheader,nounits"))
                # Account for base resident weights, additional experts and headroom.
                if free < 13312:
                    raise RuntimeError(f"Disponíveis {free} MiB. Reserve 13 GiB livres para este teste.")
            reports[name] = run_profile(folder/name, name, *params)
        except (SystemExit, OSError, ValueError, RuntimeError, sp.SubprocessError) as exc:
            if name == "baseline":
                raise
            errors[name] = str(exc)
            print(name, exc, flush=True)
        rows = comparison(reports)
        (folder/"comparison.json").write_text(json.dumps(dict(rows=rows, errors=errors),indent=2))
    print("Perfil | concorrência | tokens/s | ganho | pico total MiB")
    for row in rows:
        print("{profile} | {concurrency} | {tokens_s:.2f} | {gain_pct:+.1f}% | {peak_mib}".format(**row))
    if errors:
        raise SystemExit("Comparação incompleta. Consulte comparison.json e os logs por perfil.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--install", action="store_true",help="Instalar pacotes do CachyOS via pacman")
    p.add_argument("--serve", action="store_true",help="Manter servidor ativo após medir")
    p.add_argument("--serve-only", action="store_true",help="Iniciar servidor sem executar o benchmark")
    p.add_argument("--profile", choices=[*PROFILES,*TUNING], help="Perfil de memória da GPU")
    p.add_argument("--compare", action="store_true", help="Comparar os três perfis e encerrar")
    p.add_argument("--tune",action="store_true",help="Comparar 5 perfis com MMLU-Pro de validação")
    args = p.parse_args()
    if args.tune and (args.serve or args.serve_only or args.profile or args.compare):
        p.error("--tune roda sozinho")
    if args.compare and (args.serve or args.serve_only or args.profile):
        p.error("--compare roda sozinho, sem --serve, --serve-only ou --profile")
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
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1",18084)) == 0:
            p.error("Porta 18084 em uso. Encerre o servidor anterior com Ctrl+C antes de iniciar.")
    folder = ROOT/"runs"/time.strftime("qwen4-%Y%m%d-%H%M%S")
    folder.mkdir(parents=True)
    params = (model,revision,gpu,devices,version)
    if args.tune:
        sys.path.insert(0,str(ROOT))
        from scripts.tune_mmlu import tune
        tune(folder,params,TUNING,run_profile,output,api,ROOT)
    elif args.compare:
        compare(folder, params)
    else:
        run_profile(folder, args.profile or "baseline", *params, args.serve, args.serve_only)


if __name__ == "__main__":
    main()
