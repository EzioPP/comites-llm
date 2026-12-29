"""Format-only audit. Do not use answer keys, saved scores or item correctness."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from harness.analysis import extract
from scripts.audit_baseline import NAMES, candidate, write_csv

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/"runs"
PILOT = RUNS/"pilot-models-20261217-222127"
TUNING = RUNS/"qwen4-20261217-220800"
MARKER = re.compile(r"\bFINAL\s*:", re.I)
MULTIPLE = re.compile(r"\b[A-J]\s*(?:and|or|/|,|&)\s*[A-J]\b")
DECLARED = re.compile(r"(?:\bFINAL\s*:|\b(?:correct |final )?answer is\s*:?)\s*\**([A-J])\b", re.I)


def diagnose(text, finish, options):
    """Return a category and an optional review suggestion. No score changes."""
    if finish != "stop":
        return ("truncated" if finish == "length" else "interrupted"), None
    if extract(text, SimpleNamespace(options=options)) is not None:
        return "valid", None
    if not text.strip():
        return "empty", None
    line = text.strip().splitlines()[-1].strip()
    declared = {x.upper() for x in DECLARED.findall(text)}
    if MULTIPLE.search(line) or len(declared) > 1 or len(MARKER.findall(text)) > 1:
        return "multiple", None
    if MARKER.search(text):
        match = re.fullmatch(r"#{1,6}\s+FINAL:\s*\*\*([A-J])\*\*", line)
        if match and ord(match[1])-65 < len(options):
            return "decorated_marker", match[1]
        return "invalid_field", None
    choice = candidate(text, options)
    if choice and declared - {choice}:
        return "multiple", None
    if choice:
        return "explicit_no_marker", choice
    if re.search(r"\b(?:closest|closer|would be)\b", line, re.I):
        return "qualified", None
    if re.search(r"\b(?:answer is|option) [A-J]\b|\([A-J]\)|^[A-J]\.", line):
        return "unverified_choice", None
    return "other_no_marker", None


def source(split, limit, name):
    if split == "validation" and limit == 512:
        folder = TUNING if name == "qwen4" else PILOT
        profile = "9g-2" if name == "qwen4" else name
        summary = folder/("tuning.json" if name == "qwen4" else "summary.json")
        sha = json.loads(summary.read_bytes())["sample_sha256"]
        data = json.loads((folder/profile/"benchmark.json").read_bytes())
        return ROOT/"data"/"mmlu-tune-validation.json", sha, data["results"][0]["calls"]
    label = "validation-28" if split == "validation" else "test-250"
    folder = RUNS/("mmlu-pro-"+label+("-t2048" if limit == 2048 else ""))
    data = json.loads((folder/name/"benchmark.json").read_bytes())
    config = data["config"]
    if config["max_tokens"] != limit or config["model"] != name:
        raise ValueError(folder)
    return folder/"sample.json", config["sample_sha256"], data["calls"]


def main():
    output = RUNS/"format-audit"
    output.mkdir(exist_ok=True)
    summaries = []
    for split in ("validation", "test"):
        fingerprint = None
        for limit in (512, 2048):
            rows = []
            for name in NAMES:
                path, sha, calls = source(split, limit, name)
                raw = path.read_bytes()
                if hashlib.sha256(raw).hexdigest() != sha or fingerprint not in (None, sha):
                    raise ValueError(path)
                fingerprint = sha
                items = [(q["id"], q["options"]) for q in json.loads(raw)["items"]]
                counts = Counter()
                for (key, options), c in zip(items, calls, strict=True):
                    if key != c["item"]:
                        raise ValueError(key)
                    text = c["content"]
                    cat, proposed = diagnose(text, c["finish"], options)
                    counts[cat] += 1
                    if cat == "valid":
                        continue
                    marked = bool(MARKER.search(text))
                    counts["missing_final_stop"] += c["finish"] == "stop" and not marked
                    counts["candidates"] += proposed is not None
                    rows.append(dict(model=name, item=key, finish=c["finish"], category=cat,
                                     marker=marked, candidate=proposed, content=text))
                fields = ("valid", "truncated", "interrupted", "empty", "multiple", "decorated_marker",
                          "invalid_field", "explicit_no_marker", "qualified", "unverified_choice",
                          "other_no_marker", "missing_final_stop", "candidates")
                summaries.append(dict(split=split, limit=limit, model=name, n=len(items),
                                      **{k: counts[k] for k in fields}))
            write_csv(output/f"{split}-{limit}.csv", rows)
    write_csv(output/"summary.csv", summaries)
    print(output/"summary.csv")


if __name__ == "__main__":
    main()
