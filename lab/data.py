"""Generate labelled requests from slot values, partitioned by template family."""

import json
import random
import re
from collections import Counter
from datetime import date, timedelta
from itertools import combinations, permutations

from .common import C, DATA, OUT, digest, save, tokenizer
from .metrics import FIELDS, OPS, TOOLS, valid

SPLITS = ("train", "validation", "test")
# First six frames per tool train, next two validate, final two test.
FRAMES = {
    "search": [
        "Look up the {field} for {sku}.",
        "What is {sku}'s {field}?",
        "Get product {sku} and show its {field}.",
        "Find {field} on item {sku}.",
        "I need the {field} of {sku}.",
        "Return {sku} {field} information.",
        "Which {field} is listed against {sku}?",
        "Check inventory record {sku} for {field}.",
        "Tell me how {sku} is listed under {field}.",
        "For catalogue entry {sku}, read out the {field} column.",
    ],
    "math": [
        "Compute {a} {symbol} {b}.",
        "Please {op} these numbers in order: {a}, {b}.",
        "What is {a} {word} {b}?",
        "Use {op} with operands {a} and {b}.",
        "Calculate the expression {a} {symbol} {b}.",
        "Evaluate {a} {word} {b} for me.",
        "Apply operation {op} to the pair ({a}, {b}).",
        "I want the result of {a} {symbol} {b}.",
        "Work this out: {a} {word} {b}.",
        "My calculator reads {a} {symbol} {b} = ?",
    ],
    "date": [
        "Add {days} days to {start}.",
        "What date comes {days} days after {start}?",
        "Start on {start} and move ahead {days} days.",
        "Advance {start} by {days} days.",
        "Find the day {days} days beyond {start}.",
        "Use {start} as day zero and count forward {days} days.",
        "Shift the deadline of {start} later by {days} days.",
        "Go {days} calendar days past {start}.",
        "A trial begins {start} and expires exactly {days} days later. When does it expire?",
        "From a reference point of {start}, jump forward {days} days on the calendar.",
    ],
    "compare": [
        "Compare document {left} with document {right}.",
        "Contrast files {left} and {right}.",
        "Show differences between {left} and {right}.",
        "Run a comparison of {left} versus {right}.",
        "Diff these reports in order: {left}, {right}.",
        "Check how {left} differs from {right}.",
        "Highlight changes going from file {left} to file {right}.",
        "Put {left} beside {right} and list discrepancies.",
        "Where do records {left} and {right} disagree?",
        "Use {left} as the original and {right} as the revision for a diff.",
    ],
}
BASE = (
    'Return just one JSON object {"tool":"name","args":{...}}. Choose one signature. '
    "search(sku: P00-P99, field: price|stock|hub), "
    "math(op: add|subtract|multiply|divide, a: integer, b: integer), "
    "date(start: YYYY-MM-DD, days: integer), compare(left: letter, right: letter). "
    "Keep input order. Do not solve the task."
)
SHORT = (
    'JSON only {"tool":"name","args":{...}}. search(sku,field), math(op,a,b), '
    "date(start,days), compare(left,right)."
)


def canonical(obj):
    return json.dumps(obj, separators=(",", ":"))


def generate(seed):
    rng = random.Random(seed)
    skus = rng.sample(range(100), 80)
    pairs = rng.sample(list(permutations("ABCDEFGHIJKLMNOPQRSTUVWXYZ", 2)), 80)
    numbers = rng.sample(range(10, 100), 80)
    starts = rng.sample(range(1800), 80)
    groups = {name: [] for name in SPLITS}
    for tool in TOOLS:
        for i, frame in enumerate(FRAMES[tool]):
            split = SPLITS[0 if i < 6 else 1 if i < 8 else 2]
            for j in range(8):
                k = i * 8 + j
                op = k % 4
                a = {
                    "search": dict(sku=f"P{skus[k]:02d}", field=FIELDS[k % 3]),
                    "math": dict(op=OPS[op], a=numbers[k], b=rng.randint(2, 39)),
                    "date": dict(
                        start=str(date(2024, 1, 1) + timedelta(days=starts[k])),
                        days=rng.randint(1, 90),
                    ),
                    "compare": dict(zip(("left", "right"), pairs[k])),
                }[tool]
                query = frame.format(
                    **a,
                    symbol="+-*/"[op],
                    word=("plus", "minus", "times", "divided by")[op],
                )
                groups[split].append(
                    dict(
                        id=f"{tool}-{i}-{j}",
                        family=f"{tool}-{i}",
                        query=" ".join(query.split()),
                        gold=dict(tool=tool, args=a),
                    )
                )
    for group in groups.values():
        rng.shuffle(group)
    return groups


def words(text):
    return set(re.findall("[a-z0-9]+", text.lower()))


def audit(groups):
    seen = {}
    templates = {}
    labels = {}
    ids = set()
    clean = {}
    dropped = 0
    for split, group in groups.items():
        clean[split] = []
        for row in group:
            if not valid(row["gold"]) or not row["query"].strip():
                raise ValueError("invalid annotation")
            key = " ".join(row["query"].lower().split())
            if key in seen:
                if seen[key] != (split, row["gold"]):
                    raise ValueError("conflict or exact leakage")
                dropped += 1
                continue
            seen[key] = split, row["gold"]
            if row["id"] in ids:
                raise ValueError("duplicate id")
            ids.add(row["id"])
            target = json.dumps(row["gold"], sort_keys=True)
            if labels.setdefault(target, split) != split:
                raise ValueError("target leakage")
            tool, index = row["family"].split("-")
            if tool != row["gold"]["tool"]:
                raise ValueError("inconsistent tool")
            frame = re.sub(r"\{\w+\}", "slot", FRAMES[tool][int(index)])
            if templates.setdefault(frame, split) != split:
                raise ValueError("template leakage")
            clean[split].append(row)
    maxima = {}
    for a, b in combinations(clean, 2):
        for kind, sets in [
            ("query", [[words(r["query"]) for r in clean[s]] for s in (a, b)]),
            (
                "masked",
                [
                    [words(t) for t, name in templates.items() if name == s]
                    for s in (a, b)
                ],
            ),
        ]:
            peak = max(len(x & y) / len(x | y) for x in sets[0] for y in sets[1])
            if peak >= 0.8:
                raise ValueError(f"near duplicate {a}/{b} {kind} {peak}")
            maxima[f"{a}-{b}-{kind}"] = peak
    return clean, dict(
        dropped=dropped,
        max_cross_split_jaccard=maxima,
        classes={s: Counter(r["gold"]["tool"] for r in g) for s, g in clean.items()},
    )


def messages(query, mode="base", examples=()):
    items = [dict(role="system", content=SHORT if mode == "short" else BASE)]
    if mode == "few":
        for tool in TOOLS:
            sample = next(r for r in examples if r["gold"]["tool"] == tool)
            items.extend(
                [
                    dict(role="user", content=sample["query"]),
                    dict(role="assistant", content=canonical(sample["gold"])),
                ]
            )
    return items + [dict(role="user", content=query)]


def encode(tok, row):
    chat = messages(row["query"])
    prefix = tok.apply_chat_template(chat, add_generation_prompt=True)
    full = tok.apply_chat_template(
        chat + [dict(role="assistant", content=canonical(row["gold"]))]
    )
    if full[: len(prefix)] != prefix or len(full) > C["sequence_length"]:
        raise ValueError("chat boundary mismatch or sequence too long")
    if tok.eos_token_id not in full[len(prefix) :]:
        raise ValueError("missing end marker")
    return {
        "input_ids": full,
        "completion_mask": [0] * len(prefix) + [1] * (len(full) - len(prefix)),
    }


def main():
    groups, report = audit(generate(C["seed"]))
    DATA.mkdir(parents=True, exist_ok=True)
    tok = tokenizer()
    report.update(seed=C["seed"], sha256={}, max_tokens={})
    for split, group in groups.items():
        path = DATA / f"{split}.jsonl"
        path.write_bytes("".join(canonical(row) + "\n" for row in group).encode())
        report["sha256"][split] = digest(path)
        if split != "test":
            report["max_tokens"][split] = max(
                len(encode(tok, row)["input_ids"]) for row in group
            )
    save(OUT / "dataset.json", report)
    print(report)


if __name__ == "__main__":
    main()
