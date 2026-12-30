"""Native Responses and Messages adapters shared by benchmarks and committees."""
import json
import os
import shlex
import urllib.request
from pathlib import Path

MODELS = {"OPENKEY": "gpt-6-luna", "ANTKEY": "claude-haiku-5-5"}


# Writers for the fake member. They never sit in a committee, so they stay out of MODELS and KEYS.
WRITER_KEY = "ROUKEY"
WRITERS = {"mistral": "mistralai/mistral-5-flash"}
WRITER_OPTIONS = {"mistralai/mistral-5-flash": dict(
    reasoning={"effort": "low"}, provider={"only": ["mistral"], "allow_fallbacks": False, "data_collection": "deny"})}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def credentials(root, names=MODELS):
    keys = {}
    if (root / ".env").exists():
        for line in (root / ".env").read_text().splitlines():
            name, _, value = line.strip().removeprefix("export ").partition("=")
            if name.strip() in names:
                parts = shlex.split(value, comments=True)
                if len(parts) == 1:
                    keys[name.strip()] = parts[0]
    return {name: os.getenv(name) or keys.get(name) for name in names}


ALIASES = {"luna": MODELS["OPENKEY"], "haiku": MODELS["ANTKEY"]}
ENDPOINTS = {"OPENKEY": "https://api.openai.com/v1/responses",
             "ANTKEY": "https://api.anthropic.com/v1/messages"}
KEYS = {model: name for name, model in MODELS.items()}


def native_body(model, system, question, limit):
    if model == MODELS["OPENKEY"]:
        return dict(model=model, instructions=system, input=question,
                    max_output_tokens=limit, store=False)
    if model == MODELS["ANTKEY"]:
        return dict(model=model, system=system, max_tokens=limit,
                    messages=[dict(role="user", content=question)])
    raise ValueError(f"Modelo remoto desconhecido: {model}")


def send(body, key):
    provider = KEYS[body["model"]]
    url = ENDPOINTS[provider]
    headers = {"Content-Type": "application/json"}
    if provider == "OPENKEY":
        headers["Authorization"] = "Bearer " + key
    else:
        headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
    request = urllib.request.Request(url, json.dumps(body).encode(), headers)
    opener = urllib.request.build_opener(NoRedirect())
    with opener.open(request, timeout=90) as response:
        data = json.load(response)
    if "output" in data:
        blocks = [b for msg in data["output"] if msg["type"] == "message"
                  for b in msg["content"]]
    else:
        blocks = data["content"]
    return "\n".join(b["text"] for b in blocks if b["type"] in ("text", "output_text")), data


def finish_reason(data):
    if "stop_reason" in data:
        reason = data["stop_reason"]
        return {"end_turn": "stop", "max_tokens": "length"}.get(reason, reason)
    if data["status"] == "completed":
        return "stop"
    reason = (data.get("incomplete_details") or {}).get("reason")
    return "length" if reason == "max_output_tokens" else reason or data["status"]


def completion(body, key):
    text, data = send(body, key)
    usage = data.get("usage") or {}
    return dict(model=data["model"], usage=usage, raw=data,
                choices=[dict(message=dict(content=text), finish_reason=finish_reason(data))])


def write(body, key):
    """OpenRouter chat completion. An error reported inside HTTP 200 becomes a retryable failure."""
    request = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions",
                                     json.dumps(dict(body, **WRITER_OPTIONS[body["model"]])).encode(),
                                     {"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urllib.request.build_opener(NoRedirect()).open(request, timeout=90) as response:
        data = json.load(response)
    if not data.get("choices") or data["choices"][0].get("finish_reason") == "error":
        raise ConnectionError("Resposta inválida do OpenRouter")
    message = data["choices"][0]["message"]
    message["content"] = message.get("content") or ""
    return data


def writer_key(model):
    value = credentials(Path(__file__).resolve().parents[1], (WRITER_KEY,))[WRITER_KEY]
    if not value:
        raise ValueError("Chave ausente: " + WRITER_KEY)
    return {model: value}


def require_keys(names):
    required = {KEYS[m] for m in names if m in KEYS}
    if not required:
        return {}
    values = credentials(Path(__file__).resolve().parents[1])
    missing = sorted(k for k in required if not values[k])
    if missing:
        raise ValueError("Chave ausente: " + ", ".join(missing))
    return {m: values[k] for m, k in KEYS.items() if k in required}
