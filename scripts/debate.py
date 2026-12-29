"""Ten-item pilot with local and/or native API models."""
from collections import Counter
import argparse
import asyncio
import json
import socket
import subprocess

from harness.analysis import report
from harness.plan import load, plan
from harness.runner import run
from harness.providers import ALIASES, ENDPOINTS, KEYS, require_keys
from scripts.baseline import PROFILES
from scripts.committees import model_names
from scripts import qwen4
from scripts.pilot_models import prepare
from scripts.tune_mmlu import questions, save


def select(items):
    # Deterministic selection independent of responses and gold labels.
    areas = {}
    for item in items:
        areas.setdefault(item.area, item)
    if len(areas) < 10:
        raise ValueError("Necessárias dez áreas para o ensaio")
    return list(areas.values())[:10]


def model_config(name, revision):
    if name in KEYS:
        key = KEYS[name]
        return dict(name=name, family=name, revision=name, endpoint=ENDPOINTS[key], key_env=key)
    return dict(name=name, family=name, revision=revision, endpoint=qwen4.URL+"/v1/chat/completions")


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--plan", action="store_true")
    parser.add_argument("--models", nargs="+", choices=[*PROFILES, *ALIASES, *KEYS],
                        default=["qwen4", "llama", "gemma"])
    args = parser.parse_args()
    names = model_names(parser, args.models)
    local = [name for name in names if name in PROFILES]
    root = qwen4.ROOT
    items, sha = questions(root,qwen4.api)
    chosen = select(items)
    if args.live:
        require_keys(names)
    if args.live and local:
        try:
            devices = qwen4.output("llama-server","--list-devices")
        except (OSError,subprocess.CalledProcessError):
            parser.error("llama-server indisponível")
        if "CUDA0:" not in devices:
            parser.error("Execute no CachyOS com CUDA disponível")
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1",18084)) == 0:
                parser.error("Encerre o servidor da porta 18084 antes de iniciar")
        models = {name:qwen4.weights() if name=="qwen4" else prepare(name) for name in local}
    else:
        models = {name:(None,"mock-v1") for name in local}
    run_id = "debate10-v2" if args.live else "debate10-sim-v2"
    if names != ("qwen4","llama","gemma"):
        run_id += "-" + "-".join(names)
    folder = root/"runs"/run_id
    folder.mkdir(exist_ok=True,parents=True)
    source = folder/"items.jsonl"
    data = "".join(q.model_dump_json()+"\n" for q in chosen)
    if source.exists() and source.read_text()!=data:
        parser.error("A amostra mudou. Preserve o ensaio anterior.")
    source.write_text(data)
    config = dict(run_id=run_id,source=source.name,dataset="mmlu_pro",prompt_version="brief-v2",
                  concurrency=2,split_seed=42,max_tokens=512,temperature=0.7,
                  models=[model_config(n, models[n][1] if n in local else n) for n in names],
                  protocols=[dict(name="simultaneous",revision_rounds=3,
                                  sizes=[2] if len(names)==2 else [2,3])])
    if any(n in KEYS for n in names):
        config["max_tokens"] = 2048
    cfg_path = folder/"config.json"
    if cfg_path.exists() and json.loads(cfg_path.read_text())!=config:
        parser.error("Configuração alterada. Preserve o ensaio anterior.")
    save(cfg_path,config)
    cfg, questions_by_id, split = load(cfg_path)
    counts = Counter(t.actor for t, _ in plan(cfg, split))
    print(run_id, counts.total(), "chamadas planejadas", dict(counts), flush=True)
    if args.plan:
        return
    profiles = {n:PROFILES[n] for n in local}
    save(folder/"environment.json",dict(sample_sha256=sha,profiles=profiles,
        server=qwen4.output("llama-server","--version") if args.live and local else ("api" if args.live else "simulation")))

    def activate(name):
        return qwen4.serving(folder/name,profiles[name],models[name][0],name)

    stats = asyncio.run(run(cfg,questions_by_id,split,root/"runs",args.live,10 if local else None,
                            activate=activate if args.live and local else None))
    result = report(folder)
    print(stats)
    for row in result["committees"]:
        print(row["members"],row["correct"],"acertos em",row["n"],"itens")
    print(folder/"report.json")


if __name__ == "__main__":
    main()
