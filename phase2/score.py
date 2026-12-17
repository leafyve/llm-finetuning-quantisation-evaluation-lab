"""Strict shared protocol. No repair, extraction or tool execution."""

import json
import math
from itertools import product

from lab.common import digest
from lab.metrics import parse, valid

from .assets import CACHE, FILES
from .cases import ASK, NONE, call, case


def bfcl():
    def load(name):
        path = CACHE / name.replace("/", "_")
        if digest(path) != FILES[name]:
            raise ValueError("BFCL input hash mismatch")
        return {
            r["id"]: r
            for r in map(json.loads, path.read_text(encoding="utf8").splitlines())
        }

    tasks, labels = map(load, FILES)
    groups = {
        "geometry": [0, 1, 30, 31, 32],
        "physics": [4, 6],
        "finance": [12, 13, 14, 17],
        "culture": [2, 18, 19, 20],
        "media": [21, 22, 25, 26],
        "algebra": [28, 29],
        "ecology": [7, 16],
        "travel": [27],
    }
    out = []
    for family, ids in groups.items():
        for i in ids:
            key = f"multiple_{i}"
            task = tasks[key]
            [answer] = labels[key]["ground_truth"]
            [(name, choices)] = answer.items()
            options = [
                call(name, **{k: v for k, v in zip(choices, vals) if v != ""})
                for vals in product(*choices.values())
            ]
            r = case(
                "bf-" + family,
                i,
                task["question"][0][0]["content"],
                options[0],
                "public",
                alternatives=options[1:],
            )
            r.update(id=key, schemas=task["function"])
            out.append(r)
    return out


def simple(obj, r):
    if (
        not isinstance(obj, dict)
        or set(obj) != {"tool", "args"}
        or not isinstance(obj["args"], dict)
    ):
        return False
    a = obj["args"]
    if obj in (NONE, ASK):
        return True
    if "schemas" in r:
        schema = next(
            (t["parameters"] for t in r["schemas"] if t["name"] == obj["tool"]), None
        )
        if (
            not schema
            or not set(schema["required"]) <= a.keys() <= schema["properties"].keys()
        ):
            return False
        for k, v in a.items():
            field = schema["properties"][k]
            if type(v) is float and not math.isfinite(v):
                return False
            if (
                type(v)
                not in {
                    "integer": (int,),
                    "float": (int, float),
                    "boolean": (bool,),
                    "string": (str,),
                }[field["type"]]
            ):
                return False
            if "enum" in field and v not in field["enum"]:
                return False
        return True
    if obj["tool"] == "extract" and r["extra"].startswith("extract"):
        return (
            set(a) == {"document", "field"}
            and a["field"] in ("owner", "region", "cap")
            and isinstance(a["document"], str)
            and len(a["document"]) == 1
            and "A" <= a["document"] <= "Z"
        )
    if obj["tool"] == "sql" and r["extra"].startswith("sql"):
        return (
            set(a) == {"hub", "metric"}
            and a["hub"] in ("East", "West", "North", "South")
            and a["metric"] in ("units", "count")
        )
    return valid(obj)


def parts(obj):
    if isinstance(obj, dict) and "calls" in obj:
        calls = obj["calls"]
        return (
            calls
            if isinstance(calls, list) and all(isinstance(x, dict) for x in calls)
            else []
        )
    return [obj] if isinstance(obj, dict) else []


def schema(obj, r):
    if "calls" not in obj:
        return simple(obj, r)
    seq = parts(obj)
    if set(obj) != {"calls"} or len(seq) != 2 or any(x in (NONE, ASK) for x in seq):
        return False
    a, b = seq
    if not simple(a, r) or not isinstance(b.get("args"), dict):
        return False
    if "$1" in b["args"].values():
        if a["tool"] != "search" or a["args"]["field"] not in ("price", "stock"):
            return False
        b = dict(b, args={k: 1 if v == "$1" else v for k, v in b["args"].items()})
    return simple(b, r)


def equal(x, y):
    if type(x) is dict and type(y) is dict:
        return x.keys() == y.keys() and all(equal(x[k], y[k]) for k in x)
    if type(x) is list and type(y) is list:
        return len(x) == len(y) and all(equal(a, b) for a, b in zip(x, y))
    if type(x) is bool or type(y) is bool:
        return type(x) is type(y) and x == y
    return x == y


def score(text, r):
    obj = parse(text)
    ok = schema(obj, r)

    def field(x, key):
        return [a.get(key) for a in parts(x)]

    choices = r["answers"]
    tool = any(field(obj, "tool") == field(g, "tool") for g in choices)
    args = any(equal(field(obj, "args"), field(g, "args")) for g in choices)
    return dict(
        valid=ok,
        invalid=not ok,
        tool=tool,
        args=args,
        exact=ok and any(equal(obj, g) for g in choices),
    )


def metrics(records):
    n = len(records)

    def mean(k, sub):
        return sum(x["score"][k] for x in sub) / len(sub) if sub else None

    positive = [
        x
        for x in records
        if x["category"] not in ("clarification", "no_tool", "unavailable")
    ]
    return dict(
        n=n,
        **{k: mean(k, records) for k in ("valid", "invalid", "tool", "exact")},
        args=mean("args", positive),
        positive_tool=mean("tool", positive),
        **{
            k: mean("exact", [x for x in records if x["category"] == k])
            for k in (
                "no_tool",
                "unavailable",
                "clarification",
                "unseen_schema",
                "composition",
                "familiar",
                "shift",
                "multiple_valid",
                "public",
            )
        },
    )
