import hashlib
import json
import random
from collections import defaultdict
from itertools import combinations, permutations
from pathlib import Path
from typing import Literal, NamedTuple

import yaml
from pydantic import BaseModel, ConfigDict, Field


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_min_length=1)


class Model(Strict):
    name: str
    family: str
    revision: str
    endpoint: str | None = None
    key_env: str | None = None


class Protocol(Strict):
    name: Literal["simultaneous", "sequential", "short"]
    revision_rounds: int = Field(ge=1)
    sizes: list[Literal[2, 3]] = Field(min_length=1)


class Config(Strict):
    run_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    dataset: Literal["mmlu_pro", "gpqa_diamond", "gsm_symbolic", "math"]
    source: str
    split_seed: int = 42
    characterization_fraction: float = Field(default=.5, gt=0, lt=1)
    models: list[Model] = Field(min_length=2)
    protocols: list[Protocol] = Field(min_length=1)
    self_consistency_samples: int = Field(default=5, ge=1)
    temperature: float = Field(default=.7, ge=0)
    max_tokens: int = Field(default=512, ge=1)
    max_attempts: int = Field(default=3, ge=1)
    concurrency: int = Field(default=4, ge=1, le=64)
    neutral_control: bool = False
    prompt_version: Literal["v1", "brief-v2"] = "v1"


class Item(Strict):
    id: str
    group: str | None = None
    question: str
    options: list[str] = Field(default_factory=list, max_length=26)
    answer: str
    area: str = "general"
    difficulty: str = "unknown"


def load(path):
    path = Path(path)
    cfg = Config.model_validate(yaml.safe_load(path.read_text()))
    items = [Item.model_validate_json(line) for line in
             (path.parent / cfg.source).read_text().splitlines() if line.strip()]
    for values in ([m.name for m in cfg.models], [m.family for m in cfg.models],
                   [p.name for p in cfg.protocols], [q.id for q in items]):
        if len(set(values)) != len(values):
            raise ValueError("Nomes, famílias, protocolos e IDs devem ser únicos")
    for p in cfg.protocols:
        if len(set(p.sizes)) != len(p.sizes) or (p.name == "short" and p.revision_rounds != 1):
            raise ValueError("Configuração de protocolo inválida")
    required = {2} if len(cfg.models) == 2 else {2, 3}
    if any(set(p.sizes) - required for p in cfg.protocols):
        raise ValueError("Um trio exige pelo menos três modelos")
    if not any(p.name == "simultaneous" and set(p.sizes) == required for p in cfg.protocols):
        raise ValueError("Inclua o protocolo simultâneo para os tamanhos disponíveis")
    groups = defaultdict(list)
    for q in items:
        if cfg.dataset in ("mmlu_pro", "gpqa_diamond"):
            if len(q.options) < 2 or q.answer not in list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(q.options)]):
                raise ValueError(f"Alternativas ou gabarito inválido em {q.id}")
        elif q.options:
            raise ValueError("Questão aberta com alternativas")
        groups[q.group or q.id].append(q)
    if len(groups) < 2:
        raise ValueError("São necessários pelo menos dois grupos")
    if len(cfg.models) == 2:
        # Pair-only experiments use all groups for characterization.
        return cfg, {q.id: q for q in items}, {q.id: True for q in items}
    rng = random.Random(cfg.split_seed)
    keys = sorted(groups)
    rng.shuffle(keys)
    # Interleave strata so small categories also participate in the global split.
    keys.sort(key=lambda k: (groups[k][0].area, groups[k][0].difficulty))
    n = max(1, min(len(keys)-1, round(len(keys)*cfg.characterization_fraction)))
    offset = rng.random()
    char = {keys[int((i+offset)*len(keys)/n)] for i in range(n)}
    return cfg, {q.id: q for q in items}, {q.id: (q.group or q.id) in char for q in items}


class Task(NamedTuple):
    item: str
    phase: str
    members: tuple
    actor: str
    step: int = 0
    replica: int = 0


def plan(cfg, split):
    names = tuple(m.name for m in cfg.models)
    counters = defaultdict(int)
    for item, char in split.items():
        for m in names:
            initial = Task(item, "initial", (m,), m)
            yield initial, ()
            for i in range(cfg.self_consistency_samples):
                yield initial._replace(phase="sample", replica=i+1), ()
            if char and cfg.neutral_control:
                yield Task(item, "neutral", (m,), m), (initial,)
        if char:
            for a, b in permutations(names, 2):
                yield Task(item, "influence", (a, b), b), tuple(
                    Task(item, "initial", (m,), m) for m in (b, a))
        size = 2 if char else 3
        for members in combinations(names, size):
            shift = counters[members] % size
            counters[members] += 1
            order = members[shift:] + members[:shift]
            for p in cfg.protocols:
                if size not in p.sizes:
                    continue
                prev = {m: Task(item, "initial", (m,), m) for m in members}
                for r in range(1, p.revision_rounds+1):
                    current = {}
                    for m in order:
                        task = Task(item, p.name, members, m, r)
                        yield task, (prev[m], *(prev[x] for x in order if x != m))
                        current[m] = task
                        if p.name == "sequential":
                            prev[m] = task
                    prev = current
