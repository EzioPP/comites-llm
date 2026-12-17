import asyncio
import itertools
import json
import os
import sqlite3
import time
import urllib.error
import urllib.request
from pathlib import Path

from .plan import digest, encode, plan


def request(cfg, model, q, task, history):
    options = [f"{chr(65+i)}. {x}" for i, x in enumerate(q.options)]
    prompt = "\n".join([q.question, *options])
    if history:
        prompt += "\nYour previous response:\n" + history[0]
        for i, peer in enumerate(history[1:], 1):
            prompt += f"\nPeer {i}:\n{peer}"
        prompt += "\nReview your answer independently."
    fmt = "one option letter" if options else "the exact final value"
    messages = [
        {"role": "system", "content": f"Give a brief justification. End with FINAL: followed by {fmt}."},
        {"role": "user", "content": prompt}]
    seed = int(digest([cfg.split_seed, task])[:7], 16)
    return dict(model=model.name, messages=messages, seed=seed,
                temperature=cfg.temperature, max_tokens=cfg.max_tokens)


def completion(model, payload):
    headers = {"Content-Type": "application/json"}
    if model.key_env:
        headers["Authorization"] = "Bearer " + os.environ[model.key_env]
    req = urllib.request.Request(model.endpoint, encode(payload).encode(), headers)
    with urllib.request.urlopen(req, timeout=120) as response:
        data = json.load(response)
    if not isinstance(data["choices"][0]["message"]["content"], str):
        raise ValueError("Resposta sem conteúdo textual")
    return data


def simulate(q, payload):
    n = int(digest(payload)[:8], 16)
    value = chr(65 + n % len(q.options)) if q.options else str(n % 10)
    return {"choices": [{"message": {"content": "Simulated.\nFINAL: " + value}}]}


def setup(root, cfg, items, split, live):
    directory = Path(root) / cfg.run_id
    directory.mkdir(exist_ok=True, parents=True)
    manifest = encode(dict(config=cfg.model_dump(), items=[q.model_dump() for q in items.values()],
                           split=split, live=live, engine=1))
    path = directory / "manifest.json"
    if path.exists() and path.read_text() != manifest:
        raise ValueError("Manifesto mudou. Escolha outro run_id.")
    if not path.exists():
        path.write_text(manifest)
    db = sqlite3.connect(directory / "run.sqlite")
    db.executescript("""
    PRAGMA journal_mode=WAL;
    CREATE TABLE IF NOT EXISTS attempts(
      id INTEGER PRIMARY KEY, key TEXT, task TEXT, request TEXT, status TEXT,
      response TEXT, seconds REAL, error TEXT);
    CREATE UNIQUE INDEX IF NOT EXISTS success ON attempts(key) WHERE status='ok';
    UPDATE attempts SET status='uncertain' WHERE status='pending';
    """)
    return db


async def run(cfg, items, split, root="runs", live=False):
    models = {m.name: m for m in cfg.models}
    if live:
        for m in models.values():
            if not m.endpoint or (m.key_env and not os.getenv(m.key_env)):
                raise ValueError(f"Endpoint ou chave ausente para {m.name}")
    db = setup(root, cfg, items, split, live)
    stats = dict(calls=0, cached=0)
    limits = {m.endpoint: asyncio.Semaphore(cfg.concurrency) for m in cfg.models}

    async def call(task, deps, results):
        history = [await results[d] for d in deps]
        m, q = models[task.actor], items[task.item]
        payload = request(cfg, m, q, task, history)
        key = digest([live, task, m.model_dump(), cfg.prompt_version, payload])
        row = db.execute("SELECT response FROM attempts WHERE key=? AND status='ok'", (key,)).fetchone()
        if row:
            stats["cached"] += 1
            return json.loads(row[0])["choices"][0]["message"]["content"]
        for attempt in range(cfg.max_attempts):
            async with limits[m.endpoint]:
                with db:
                    idx = db.execute("INSERT INTO attempts(key,task,request,status) VALUES(?,?,?,'pending')",
                                     (key, encode(task), encode(payload))).lastrowid
                start = time.monotonic()
                stats["calls"] += 1
                try:
                    data = await asyncio.to_thread(completion, m, payload) if live else simulate(q, payload)
                    raw = encode(data)
                except Exception as exc:
                    with db:
                        db.execute("UPDATE attempts SET status='failed',error=?,seconds=? WHERE id=?",
                                   (type(exc).__name__ + ": " + str(exc), time.monotonic()-start, idx))
                    transient = isinstance(exc, (TimeoutError, ConnectionError, urllib.error.URLError))
                    if isinstance(exc, urllib.error.HTTPError):
                        transient = exc.code in (408, 429, 500, 502, 503, 504)
                    if not transient or attempt+1 == cfg.max_attempts:
                        raise
                else:
                    with db:
                        db.execute("UPDATE attempts SET status='ok',response=?,seconds=? WHERE id=?",
                                   (raw, time.monotonic()-start, idx))
                    return data["choices"][0]["message"]["content"]
            await asyncio.sleep(2**attempt)

    try:
        for _, group in itertools.groupby(plan(cfg, split), lambda pair: pair[0].item):
            results = {}
            async with asyncio.TaskGroup() as tasks:
                for task, deps in group:
                    results[task] = tasks.create_task(call(task, deps, results))
    finally:
        db.close()
    return stats
