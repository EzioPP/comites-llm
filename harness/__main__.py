import argparse
import asyncio
from collections import Counter

from .plan import encode, load, plan
from .runner import run
from .analysis import normalize, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["plan", "run", "report"])
    parser.add_argument("path", help="YAML para plan/run ou diretório da execução para report")
    parser.add_argument("--live", action="store_true", help="Enviar requisições aos endpoints")
    parser.add_argument("--root", default="runs")
    parser.add_argument("--batch-items", type=int, help="Agrupar questões por modelo e dependências")
    args = parser.parse_args()
    if args.action == "report":
        print(encode(report(args.path)))
        return
    cfg, items, split = load(args.path)
    for q in items.values():
        if normalize(q.answer, q) is None:
            parser.error(f"Gabarito não suportado em {q.id}")
    counts = Counter(f"{t.phase}/{len(t.members)}" for t, _ in plan(cfg, split))
    print(encode(dict(characterization=sum(split.values()), evaluation=len(items)-sum(split.values()),
                      phases=counts, total=counts.total(), live=args.live)), flush=True)
    if args.action == "run":
        print(encode(asyncio.run(run(cfg, items, split, args.root, args.live, args.batch_items))))


if __name__ == "__main__":
    main()
