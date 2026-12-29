"""Run ten shared GSM-Symbolic items per provider with python3 -m scripts.remote_smoke."""
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from harness import providers
from harness.providers import MODELS
from harness.analysis import extract
from scripts.individual import NUMBER, sample

ROOT = Path(__file__).resolve().parents[1]


def credentials():
    return providers.credentials(ROOT)


def ask(model, key, question, *, system=NUMBER):
    return providers.send(providers.native_body(model, system, question, 2048), key)


def http_diagnostic(exc):
    # Provider messages may echo parts of the credential.
    status = f"HTTP {exc.code}"
    try:
        error = json.loads(exc.read(16384))["error"]
    except (OSError, ValueError, TypeError, KeyError):
        return status
    if isinstance(error, dict):
        for field in ("code", "type"):
            code = error.get(field)
            if code in ("invalid_api_key", "authentication_error", "invalid_request_error",
                        "organization_deactivated", "account_deactivated", "ip_not_authorized",
                        "insufficient_quota", "model_not_found", "rate_limit_exceeded"):
                return f"{status} ({code})"
    return status


def main():
    items, meta = sample(ROOT, "gsm_symbolic")
    keys = credentials()
    failed = False
    for name, model in MODELS.items():
        if not keys[name]:
            print(f"{name} ausente")
            failed = True
            continue
        folder = ROOT / "runs" / "remote-smoke" / meta["sha256"] / model
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for index, item in enumerate(items[:10]):
            path = folder / f"{index}.json"
            if path.exists():
                rows.append(json.loads(path.read_text()))
                continue
            try:
                text, data = ask(model, keys[name], item.question)
            except urllib.error.HTTPError as exc:
                with exc:
                    print(model, item.id, http_diagnostic(exc))
                if exc.code == 401:
                    source = "ambiente do processo" if os.getenv(name) else ".env"
                    print(f"Autenticação recusada. Origem de {name}: {source}")
                failed = True
                break
            except (OSError, ValueError, KeyError) as exc:
                print(model, item.id, str(exc) if isinstance(exc, urllib.error.URLError)
                      else type(exc).__name__)
                failed = True
                break
            prediction = extract(text, item)
            row = dict(id=item.id, model=data.get("model", model), prompt=NUMBER,
                       response=text, usage=data.get("usage"), prediction=prediction,
                       expected=item.answer, correct=prediction == item.answer)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, ensure_ascii=False, indent=2))
            tmp.replace(path)
            rows.append(row)
        print(model, len(rows), "de 10 concluídos,", sum(r["correct"] for r in rows), "acertos")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
