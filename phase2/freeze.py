"""Freeze case content and prompt inputs without putting public rows in training files."""

import hashlib
import json
from collections import Counter
from itertools import combinations

from lab.data import generate

from .agent_cases import tasks
from .alternatives import alternatives
from .audit import overlap
from .cases import chat, dev, synthetic, training
from .paths import REFERENCE
from .score import bfcl, schema

LOCK = REFERENCE / "design.json"


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def partition(groups):
    owners = {}
    for key, group in groups.items():
        for r in group:
            if owners.setdefault(r["family"], key) != key:
                raise ValueError("family reuse")
    return owners


def design():
    g = dict(
        historical=sum(generate(207).values(), []),
        train=training(),
        dev=dev(),
        synthetic=synthetic(),
        public=bfcl(),
        agent=tasks(),
    )
    partition(g)
    checks = {}
    for a, b in combinations(g, 2):
        stat = overlap(*[[r["query"] for r in g[s]] for s in (a, b)])
        if stat["near"] or stat["exact"]:
            raise ValueError((a, b, stat))
        checks[a + "-" + b] = stat
    for name, cases in g.items():
        if name != "historical":
            if not all(schema(ans, r) for r in cases for ans in r["answers"]):
                raise ValueError(name)
            if len({r["query"] for r in cases}) != len(cases):
                raise ValueError("duplicate")
    return dict(
        hashes={k: fingerprint(v) for k, v in g.items()},
        overlap=checks,
        sizes={name: len(group) for name, group in g.items()},
        counts={
            k: Counter(r.get("category", r.get("gold", {}).get("tool")) for r in v)
            for k, v in g.items()
        },
        families={k: Counter(r["family"] for r in v) for k, v in g.items()},
        ids=[r["id"] for r in g["public"]],
        prompts={
            mode: fingerprint(
                [
                    chat(r, mode)
                    for k in ("dev", "synthetic", "public", "agent")
                    for r in g[k]
                ]
            )
            for mode in ("literal", "basic", "guided", "few")
        },
    )


def supplemental():
    group = alternatives()
    before = (
        sum(generate(207).values(), [])
        + training()
        + dev()
        + synthetic()
        + bfcl()
        + tasks()
    )
    stat = overlap([r["query"] for r in before], [r["query"] for r in group])
    if stat["near"] or stat["exact"]:
        raise ValueError("overlap")
    return dict(hash=fingerprint(group), overlap=stat, rows=group)


def verify():
    if design() != json.loads(LOCK.read_text()):
        raise ValueError("benchmark or prompt changed")
    for key, group in dict(
        train=training(), dev=dev(), synthetic=synthetic(), agent=tasks()
    ).items():
        if json.loads((REFERENCE / "cases" / (key + ".json")).read_text()) != group:
            raise ValueError("case file drift")
    if supplemental() != json.loads((REFERENCE / "alternatives.json").read_text()):
        raise ValueError("supplement changed")


if __name__ == "__main__":
    verify()
    print("Verified frozen design")
