"""Audit the immutable first experiment and provide reusable overlap checks."""

import json
import re
from collections import Counter, defaultdict
from itertools import combinations

from lab.common import rows, save
from lab.data import FRAMES, audit
from lab.metrics import valid

from .paths import ROOT


def norm(s):
    return " ".join(s.lower().split())


def terms(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def overlap(a, b):
    left, right = [[terms(x) for x in seq] for seq in (a, b)]
    scores = [len(x & y) / max(1, len(x | y)) for x in left for y in right]
    return dict(
        exact=len(set(map(norm, a)) & set(map(norm, b))),
        peak=max(scores),
        near=sum(v >= 0.8 for v in scores),
    )


def structure(r):
    g = r["gold"]
    return g["tool"] + "." + g["args"].get("op", g["args"].get("field", "default"))


def check_label(r):
    g = r["gold"]
    if not valid(g):
        return False
    t, i = r["family"].split("-")
    if g["tool"] != t:
        return False
    # Invert the frame and compare all independently captured slots, including operand order.
    fields = re.split(r"(\{\w+\})", FRAMES[t][int(i)])
    pat = "".join(
        "(?P<" + p[1:-1] + ">" + ("[0-9]+" if p in ("{a}", "{b}") else ".+?") + ")"
        if p.startswith("{")
        else re.escape(p)
        for p in fields
    )
    m = re.fullmatch(pat, r["query"])
    if not m:
        return False
    slots = m.groupdict()
    for k in ("symbol", "word"):
        if k in slots:
            ops = {
                "+": "add",
                "-": "subtract",
                "*": "multiply",
                "/": "divide",
                "plus": "add",
                "minus": "subtract",
                "times": "multiply",
                "divided by": "divide",
            }
            slots["op"] = ops.get(slots.pop(k))
    return slots == {k: str(v) for k, v in g["args"].items()}


def main():
    groups = {s: rows(s) for s in ("train", "validation", "test")}
    _, report = audit(groups)
    report.update(distribution={}, cross={})
    for name, g in groups.items():
        vals = defaultdict(list)
        for r in g:
            for k, v in r["gold"]["args"].items():
                vals[r["gold"]["tool"] + "." + k].append(v)
        report["distribution"][name] = dict(
            families=len({r["family"] for r in g}),
            incorrect=[r["id"] for r in g if not check_label(r)],
            structures=Counter(map(structure, g)),
            duplicate_targets=len(g)
            - len({json.dumps(r["gold"], sort_keys=True) for r in g}),
            slots={
                k: dict(unique=len(set(v)), min=min(v), max=max(v), counts=Counter(v))
                for k, v in vals.items()
            },
        )
    for x, y in combinations(groups, 2):

        def shared(fn):
            return len(set(map(fn, groups[x])) & set(map(fn, groups[y])))

        report["cross"][x + "-" + y] = dict(
            **overlap(*[[r["query"] for r in groups[s]] for s in (x, y)]),
            families=shared(lambda r: r["family"]),
            tools=shared(lambda r: r["gold"]["tool"]),
            structures=shared(structure),
            targets=shared(lambda r: json.dumps(r["gold"], sort_keys=True)),
            shared_values={
                k: len(
                    set(v["counts"])
                    & set(report["distribution"][y]["slots"][k]["counts"])
                )
                for k, v in report["distribution"][x]["slots"].items()
            },
        )
    print(report["cross"], [d["incorrect"] for d in report["distribution"].values()])
    save(ROOT / "audit.json", report)


if __name__ == "__main__":
    main()
