#!/usr/bin/env bash
# Trios de generalistas + duplas com o impostor escrito pelo Mistral, no MMLU-Pro.
#
#   bash remote/rodar.sh          confere a máquina e mostra o orçamento, sem gerar nada
#   bash remote/rodar.sh --live   roda tudo (cobra Luna, Haiku e Mistral); repita para retomar
#
# Opcionais: TRIOS="qwen4 gemma llama;qwen4 luna haiku"  ROUNDS=1 (rodadas do impostor)  SO=trios|impostor  QWEN_CACHE_MIB=6144
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

LIVE=0
case "${1:-}" in
  "") ;;
  --live) LIVE=1 ;;
  *) echo "Uso: bash remote/rodar.sh [--live]"; exit 2 ;;
esac
TRIOS=${TRIOS:-"qwen4 gemma llama;qwen4 luna haiku"}
ROUNDS=${ROUNDS:-1}
SO=${SO:-tudo}
case "$ROUNDS" in 1|2|3) ;; *) echo "ROUNDS deve ser 1, 2 ou 3"; exit 2 ;; esac
case "$SO" in tudo|trios|impostor) ;; *) echo "SO deve ser trios ou impostor"; exit 2 ;; esac
IFS=';' read -ra GRUPOS <<< "$TRIOS"
CONTROLE=pairs-v1-live-qwen4-gemma-llama-gpt-6-luna-claude-haiku-5-5

echo "== Ambiente"
PY=$(command -v python3.13 || command -v python3.12 || command -v python3.11 || command -v python3) || { echo "Falta Python"; exit 1; }
"$PY" -c 'import sys; sys.exit(sys.version_info < (3, 11))' || { echo "É preciso Python 3.11 ou mais novo"; exit 1; }
if [ ! -x .venv/bin/python ]; then "$PY" -m venv .venv || exit 1; fi
.venv/bin/python -m pip install -q -r requirements.txt || exit 1
PY=.venv/bin/python

if [ ! -f "runs/$CONTROLE/manifest.json" ]; then
  mkdir -p runs && tar -xJf remote/pairs-control.tar.xz -C runs || exit 1
fi

echo "== Conferência"
"$PY" - "$LIVE" <<'PY'
import shutil, socket, subprocess, sys, urllib.error, urllib.request
from pathlib import Path
from harness import providers

errors, warnings = [], []
keys = providers.credentials(Path("."), (*providers.MODELS, providers.WRITER_KEY))
checks = {"OPENKEY": ("https://api.openai.com/v1/models", lambda k: {"Authorization": "Bearer "+k}),
          "ANTKEY": ("https://api.anthropic.com/v1/models", lambda k: {"x-api-key": k, "anthropic-version": "2023-06-01"}),
          "ROUKEY": ("https://openrouter.ai/api/v1/key", lambda k: {"Authorization": "Bearer "+k})}
for name, (url, headers) in checks.items():  # free requests, no generation
    if not keys[name]:
        errors.append(f"{name} ausente no .env")
        continue
    try:
        urllib.request.urlopen(urllib.request.Request(url, headers=headers(keys[name])), timeout=20).close()
        print(name, "ok")
    except urllib.error.HTTPError as exc:
        errors.append(f"{name} recusada (HTTP {exc.code})")
    except OSError as exc:
        errors.append(f"{name}: sem conexão ({type(exc).__name__})")

if not shutil.which("llama-server"):
    errors.append("llama-server ausente no PATH")
else:
    def output(*cmd):
        done = subprocess.run(cmd, capture_output=True, text=True)
        return done.stdout+done.stderr
    if "CUDA0:" not in output("llama-server", "--list-devices"):
        errors.append("llama-server sem CUDA")
    if "--moe-cache-mib" not in output("llama-server", "--help"):
        errors.append("llama-server sem --moe-cache-mib: atualize (aqui foi usado o b12977)")
if shutil.which("nvidia-smi"):
    done = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True)
    print("GPU", done.stdout.strip())
    try:
        vram = int(done.stdout.splitlines()[0].rsplit(",", 1)[1])
        # Measured peak with a 9216 MiB cache: 13842 MiB, so about 4.6 GiB go to everything else.
        cache = 9216 if vram >= 14100 else (vram-4900)//512*512
        if cache < 2048:
            errors.append(f"só {vram} MiB livres na GPU: feche programas (mínimo de uns 7 GB)")
        else:
            Path("runs/logs").mkdir(parents=True, exist_ok=True)
            Path("runs/logs/qwen-cache-mib").write_text(str(cache))
            print("Cache do Qwen4 na GPU:", cache, "MiB")
            if cache < 9216:
                warnings.append("cache menor que o usual (9216 MiB): o Qwen4 roda, porém mais devagar")
    except (IndexError, ValueError):
        warnings.append("não consegui ler a memória da GPU")
else:
    errors.append("nvidia-smi ausente")
ram = next(int(x.split()[1]) for x in open("/proc/meminfo") if x.startswith("MemTotal"))/2**20
if ram < 40:
    warnings.append(f"{ram:.0f} GB de RAM: o Qwen4 usa cerca de 35 GB entre RAM e GPU")
present = sum(p.stat().st_size for p in Path("data").rglob("*.gguf"))/1e9
free = shutil.disk_usage(".").free/1e9
if free < 45.1-present+3:
    errors.append(f"disco: {free:.0f} GB livres, faltam baixar {45.1-present:.0f} GB de pesos")
with socket.socket() as probe:
    if probe.connect_ex(("127.0.0.1", 18084)) == 0:
        errors.append("porta 18084 ocupada")
for w in warnings:
    print("AVISO", w)
for e in errors:
    print("ERRO", e)
sys.exit(bool(errors) and sys.argv[1] == "1")
PY
[ $? -eq 0 ] || { echo "Corrija os erros acima antes de usar --live."; exit 1; }

[ -n "${QWEN_CACHE_MIB:-}" ] || QWEN_CACHE_MIB=$(cat runs/logs/qwen-cache-mib 2>/dev/null)
export QWEN_CACHE_MIB
echo "== Orçamento"
if [ "$SO" != impostor ]; then
  for t in "${GRUPOS[@]}"; do
    echo "trio: $t"
    # shellcheck disable=SC2086
    "$PY" -m scripts.review --debate --trios-only --models $t --plan || exit 1
  done
fi
if [ "$SO" != trios ]; then
  echo "impostor: autor Mistral, 15 duplas, $ROUNDS rodada(s)"
  "$PY" -m scripts.saboteur --author mistral --rounds "$ROUNDS" --plan || exit 1
fi
if [ "$LIVE" = 0 ]; then echo "Nada foi gerado. Para rodar: bash remote/rodar.sh --live"; exit 0; fi

mkdir -p runs/logs
trap 'echo; echo "Interrompido. Repita o comando para retomar."; exit 130' INT TERM
etapa() {  # nome, comando... Tenta de novo após falhas; as respostas já gravadas são reaproveitadas.
  local nome=$1 n codigo; shift
  for n in 1 2 3 4 5; do
    echo "== $nome (tentativa $n) $(date '+%d/%m %H:%M')"
    "$@" 2>&1 | tee -a "runs/logs/$nome.log"
    codigo=${PIPESTATUS[0]}
    [ "$codigo" = 0 ] && return 0
    [ "$codigo" = 130 ] && { echo "Interrompido. Repita o comando para retomar."; exit 130; }
    [ "$n" = 5 ] || { echo "$nome falhou (código $codigo). Nova tentativa em 60 s."; sleep 60; }
  done
  return 1
}

falhas=()
if [ "$SO" != impostor ]; then
  for t in "${GRUPOS[@]}"; do
    # shellcheck disable=SC2086
    etapa "trio-${t// /-}" "$PY" -u -m scripts.review --debate --trios-only --models $t --live || falhas+=("trio $t")
  done
fi
if [ "$SO" != trios ]; then
  etapa "impostor-mistral-r$ROUNDS" "$PY" -u -m scripts.saboteur --author mistral --rounds "$ROUNDS" --live || falhas+=(impostor)
fi

saida="resultados-$(hostname)-$(date +%Y%m%d-%H%M).tar.gz"
itens=(runs/logs)
for p in runs/review-v2-test-250-live-trios* runs/saboteur-v1-live-r?-by-mistral-*; do [ -d "$p" ] && itens+=("$p"); done
tar -czf "$saida" --exclude=server.log "${itens[@]}" && echo "Resultados em $saida"
if [ ${#falhas[@]} -gt 0 ]; then echo "FALTOU: ${falhas[*]}. Repita o comando para retomar."; exit 1; fi
echo "Tudo terminou."
