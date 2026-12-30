"""Split one PhantomWiki universe between two specialists and build their training and test sets.

Specialist A learns family and friendship, B learns occupation, hobby and date of birth.
Tests are multiple choice in the harness format. Direct questions use wordings absent from training.
Cross questions need one fact from each side and never appear in any training file.
"""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from scripts.individual import CHOICE

FAMILY = ("mother", "father", "son", "daughter", "husband", "wife", "sister", "brother", "friend")
ATTRIBUTES = {"job": "occupation", "hobby": "hobby", "dob": "date of birth"}
STATEMENTS = ("The {r} of {x} is {y}.", "{x}'s {r} is {y}.", "{y} is the {r} of {x}.")
QUESTIONS = ("What is the {r} of {x}?", "Tell me {x}'s {r}.", "Do you know the {r} of {x}?",
             "I need the {r} of {x}.", "{x}: {r}?", "Name the {r} of {x}.")
HELD_OUT = "Which option gives {x}'s {r}?"
CROSS = "Which option gives the {b} of the {a} of {x}?"
N_OPTIONS = 10


def facts(folder):
    result = defaultdict(list)
    for article in json.loads((folder/"articles.json").read_text()):
        for fact in article["facts"]:
            relation, person, value = re.fullmatch(r'(\w+)\("(.*?)", "(.*?)"\)\.', fact).groups()
            result[relation, person].append(value)
    return dict(result)


def choices(rng, answer, pool, banned):
    wrong = rng.sample(sorted(set(pool)-set(banned)-{answer}), N_OPTIONS-1)
    options = [answer, *wrong]
    rng.shuffle(options)
    return options, chr(65+options.index(answer))


def ask(question, options):
    return "\n".join([question, *(f"{chr(65+j)}. {v}" for j, v in enumerate(options))])


def training(known, relations, pools, rng):
    rows = []
    for (relation, person), values in known.items():
        if relation not in relations:
            continue
        name = ATTRIBUTES.get(relation, relation)
        several = len(values) > 1
        for k, template in enumerate(QUESTIONS):
            joined = ", ".join(rng.sample(values, len(values)))
            fact = (f"The {name}s of {person} are {joined}." if several else
                    STATEMENTS[k % len(STATEMENTS)].format(r=name, x=person, y=joined))
            rows.append(dict(system="Answer briefly.", user=template.format(r=name, x=person), assistant=fact))
            answer = rng.choice(values)
            options, letter = choices(rng, answer, pools[relation], values)
            fact = f"The {name} of {person} is {answer}." if not several else f"One {name} of {person} is {answer}."
            rows.append(dict(system=CHOICE, user=ask(template.format(r=name, x=person), options),
                             assistant=f"{fact}\nFINAL: {letter}"))
    rng.shuffle(rows)
    return rows


def tests(known, pools, rng):
    rows = []

    def add(kind, area, question, relation, values, group):
        options, letter = choices(rng, values[0], pools[relation], values)
        rows.append(dict(id=f"{kind}-{len(rows)}", group=group, question=question, options=options,
                         answer=letter, area=area, difficulty=kind))

    for (relation, person), values in known.items():
        if relation == "gender" or len(values) != 1:
            continue
        name = ATTRIBUTES.get(relation, relation)
        area = "B" if relation in ATTRIBUTES else "A"
        add("direct", area, HELD_OUT.format(r=name, x=person), relation, values, person)
        if area == "A":
            for b, label in ATTRIBUTES.items():
                add("cross", "AB", CROSS.format(b=label, a=name, x=person), b, known[b, values[0]], person)
    return rows


def build(source, out, seed=42):
    known = facts(source)
    pools = defaultdict(list)
    people = sorted({person for _, person in known})
    for (relation, _), values in known.items():
        pools[relation] += values
    for relation in FAMILY:
        pools[relation] = people
    out.mkdir(parents=True, exist_ok=True)
    files = {"train-A": training(known, FAMILY, pools, random.Random(seed)),
             "train-B": training(known, tuple(ATTRIBUTES), pools, random.Random(seed+1)),
             "test": tests(known, pools, random.Random(seed+2))}
    # Control: one model that knows both sides.
    files["train-AB"] = random.Random(seed+3).sample(files["train-A"]+files["train-B"],
                                                     len(files["train-A"])+len(files["train-B"]))
    for name, rows in files.items():
        (out/f"{name}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Pasta gerada pelo pw-generate")
    args = parser.parse_args()
    for name, rows in build(args.source, args.source/"specialists").items():
        print(name, len(rows))


if __name__ == "__main__":
    main()
