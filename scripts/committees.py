"""Select committee members and validate frozen individual responses."""
import hashlib
import json
from itertools import combinations

from harness.analysis import committee_extract
from harness.plan import Item
from harness.providers import ALIASES, KEYS
from scripts.audit_baseline import NAMES, load_run


def model_names(parser, values):
    names = tuple(ALIASES.get(v, v) for v in values)
    if len(names) < 2 or len(set(names)) != len(names):
        parser.error("Escolha pelo menos dois modelos distintos")
    return names


def groups_for(names):
    return [group for size in (2, 3) for group in combinations(names, size)]


def initial_votes(source, names):
    """Use the same audited parser for all members of API and mixed committees."""
    if not any(m in KEYS for m in names):
        items, local = load_run(source)
        return items, {m: local[m] for m in names}
    remote = source.parent/("remote-" + source.name.removeprefix("individual-"))
    raw = (remote/"sample.json").read_bytes()
    items = [Item.model_validate(q) for q in json.loads(raw)["items"]]
    if not items or len({q.id for q in items}) != len(items):
        raise ValueError("Amostra vazia ou IDs repetidos")
    if any(m in NAMES for m in names) and (source/"sample.json").read_bytes() != raw:
        raise ValueError("Amostras local e remota divergentes")
    sha = hashlib.sha256(raw).hexdigest()
    baseline = {}
    for name in names:
        directory = remote if name in KEYS else source
        data = json.loads((directory/name/"benchmark.json").read_text())
        config = data["config"]
        if (config["model"] != name or config["sample_sha256"] != sha
                or config["max_tokens"] != 2048):
            raise ValueError(f"Configuração divergente para {name}")
        calls = data["calls"]
        if [c["item"] for c in calls] != [q.id for q in items]:
            raise ValueError(f"Respostas incompletas ou fora de ordem para {name}")
        baseline[name] = []
        for q, call in zip(items, calls):
            value = committee_extract(call["content"], q) if call["finish"] == "stop" else None
            baseline[name].append(dict(call, vote=value, correct=value == q.answer))
    return items, baseline
