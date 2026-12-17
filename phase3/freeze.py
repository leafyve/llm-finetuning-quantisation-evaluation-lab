from collections import Counter
from itertools import combinations
from pathlib import Path

from lab.common import digest
from lab.data import canonical, generate
from phase2.agent_cases import tasks
from phase2.alternatives import alternatives
from phase2.audit import overlap
from phase2.cases import dev as olddev
from phase2.cases import synthetic
from phase2.cases import training as oldtrain
from phase2.freeze import fingerprint, partition
from phase2.score import bfcl

from .data import MODES, dev, messages, training
from .heldout import final
from .io import REF, read, record
from .scoring import schema, steps


def pair(r):
    return "-".join(c["tool"] for c in steps(r["gold"]))


def design():
    old = (
        sum(generate(207).values(), [])
        + oldtrain()
        + olddev()
        + synthetic()
        + tasks()
        + alternatives()
        + bfcl()
    )
    groups = dict(train=training(), dev=dev(), final=final())
    partition(groups)
    seen = {pair(r) for r in groups["train"] + groups["dev"]}
    seen.update(
        "-".join(c["tool"] for c in steps(g)) for r in old for g in r.get("answers", [])
    )
    if any(pair(r) in seen for r in final() if r["group"] == "novel"):
        raise ValueError("held-out pair reused")
    for rows in groups.values():
        if (
            len(rows) != len({r["query"] for r in rows})
            or len(rows) != len({r["id"] for r in rows})
            or len(rows) != len({canonical(r["gold"]) for r in rows})
        ):
            raise ValueError("duplicate case")
        if not all(schema(r["gold"]) for r in rows):
            raise ValueError("invalid label")

    def targets(rows):
        return {
            canonical(a)
            for r in rows
            for a in (r["answers"] if "answers" in r else [r["gold"]])
        }

    checks = {}
    for (a, u), (b, v) in combinations(dict(old=old, **groups).items(), 2):
        s = overlap([r["query"] for r in u], [r["query"] for r in v])
        s["targets"] = len(targets(u) & targets(v))
        if s["exact"] or s["near"] or s["targets"]:
            raise ValueError((a, b, s))
        checks[a + "-" + b] = s
    return dict(
        protocol=digest(Path("phase3/protocol.md")),
        overlap=checks,
        hashes={k: fingerprint(rows) for k, rows in groups.items()},
        counts={k: Counter(pair(r) for r in rows) for k, rows in groups.items()},
        prompts={
            m: fingerprint([messages(r["query"], m) for r in dev() + final()])
            for m in MODES
        },
    )


def verify():
    if design() != read(REF / "design.json"):
        raise ValueError("frozen study changed")
    for k, rows in dict(train=training(), dev=dev(), final=final()).items():
        if rows != read(REF / (k + ".json")):
            raise ValueError(k)


if __name__ == "__main__":
    design_record = design()
    for k, rows in dict(train=training(), dev=dev(), final=final()).items():
        record(REF / (k + ".json"), rows)
    record(REF / "design.json", design_record)
    verify()
    print(design_record["counts"])
