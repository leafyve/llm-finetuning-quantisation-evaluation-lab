"""Bounded, typed backward references and ordered plan scoring."""

from lab.metrics import parse, valid
from phase2.score import equal


def steps(obj):
    if not isinstance(obj, dict):
        return []
    if set(obj) == {"calls"}:
        seq = obj["calls"]
        if (
            isinstance(seq, list)
            and 2 <= len(seq) <= 3
            and all(isinstance(x, dict) for x in seq)
        ):
            return seq
        return []
    return [obj] if set(obj) == {"tool", "args"} else []


def refs(seq):
    return [
        (i, k, v)
        for i, c in enumerate(seq)
        if isinstance(c.get("args"), dict)
        for k, v in sorted(c["args"].items())
        if isinstance(v, str) and v.startswith("$")
    ]


def numeric(c):
    return c["tool"] == "math" or (
        c["tool"] == "search" and c["args"]["field"] in ("stock", "price")
    )


def schema(obj):
    seq = steps(obj)
    for i, c in enumerate(seq):
        if not isinstance(c.get("args"), dict):
            return False
        args = c["args"].copy()
        for _, key, ref in refs([c]):
            if ref not in [f"${j + 1}" for j in range(i)]:
                return False
            if not numeric(seq[int(ref[1:]) - 1]) or (c.get("tool"), key) not in (
                ("date", "days"),
                ("math", "a"),
                ("math", "b"),
            ):
                return False
            args[key] = 1
        if not valid(dict(c, args=args)):
            return False
    return bool(seq)


def score(text, gold):
    obj = parse(text)
    pred, truth = steps(obj), steps(gold)
    eligible = schema(obj)
    return dict(
        valid=eligible,
        arity=len(pred) == len(truth),
        tools=[c.get("tool") for c in pred] == [c["tool"] for c in truth],
        args=equal([c.get("args") for c in pred], [c["args"] for c in truth]),
        first=bool(pred) and equal(pred[0], truth[0]),
        second=len(pred) > 1 and len(truth) > 1 and equal(pred[1], truth[1]),
        reference=refs(pred) == refs(truth) if refs(truth) else None,
        exact=eligible and equal(obj, gold),
    )
