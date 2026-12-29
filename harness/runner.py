import asyncio
from contextlib import nullcontext
import itertools
import json
import os
import sqlite3
import time
import urllib.error
import urllib.request
from pathlib import Path
from graphlib import TopologicalSorter

from . import providers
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
    if cfg.prompt_version == "brief-v2":
        messages[0]["content"] = (
            "Give a short justification in at most two sentences (60 words total). "
            "Do not repeat the options. End on a separate line with FINAL: followed by "
            f"{fmt}. Use plain text without Markdown.")
    if model.name in providers.KEYS:
        return providers.native_body(model.name, messages[0]["content"], prompt, cfg.max_tokens)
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


def model_batches(cfg, split, batch_items):
    """Keep the original global order of sequential debates across batch boundaries."""
    groups = itertools.groupby(plan(cfg, split), lambda pair: pair[0].item)
    while True:
        graph = {}
        for _, group in itertools.islice(groups, batch_items):
            graph.update(group)
        if not graph:
            return
        sorter = TopologicalSorter(graph)
        sorter.prepare()
        waves = []
        while sorter.is_active():
            ready = sorter.get_ready()
            actors = {}
            for task in ready:
                actors.setdefault(task.actor, []).append((task, graph[task]))
            waves.extend(actors.values())
            sorter.done(*ready)
        yield waves


async def run(cfg, items, split, root="runs", live=False, batch_items=None, activate=None):
    if activate and not batch_items:
        raise ValueError("Troca de servidor requer batch_items")
    if batch_items is not None and batch_items < 1:
        raise ValueError("batch_items deve ser positivo")
    models = {m.name: m for m in cfg.models}
    keys = providers.require_keys(models) if live else {}
    if live:
        for m in models.values():
            if m.name in keys:
                provider = providers.KEYS[m.name]
                if m.endpoint != providers.ENDPOINTS[provider] or m.key_env != provider:
                    raise ValueError(f"Endpoint ou chave incompatível para {m.name}")
                continue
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
                    if not live:
                        data = simulate(q, payload)
                    elif m.name in keys:
                        data = await asyncio.to_thread(providers.completion, payload, keys[m.name])
                    else:
                        data = await asyncio.to_thread(completion, m, payload)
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
        if batch_items is None:
            batches = ([list(group)] for _, group in
                       itertools.groupby(plan(cfg, split), lambda pair: pair[0].item))
        else:
            batches = model_batches(cfg, split, batch_items)
        for batch in batches:
            results = {}
            for group in batch:
                actor = group[0][0].actor
                context = activate(actor) if activate and actor not in providers.KEYS else nullcontext()
                with context:
                    async with asyncio.TaskGroup() as tasks:
                        for task, deps in group:
                            results[task] = tasks.create_task(call(task, deps, results))
    finally:
        db.close()
    return stats
