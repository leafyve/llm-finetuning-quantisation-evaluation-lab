"""Strict validation shared by the generator and scorer."""

import json
import re
from datetime import date

FIELDS = ("price", "stock", "hub")
OPS = ("add", "subtract", "multiply", "divide")
TOOLS = ("search", "math", "date", "compare")


def no_duplicates(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def reject(value):
    raise ValueError(value)


def parse(text):
    try:
        obj = json.loads(text, object_pairs_hook=no_duplicates, parse_constant=reject)
        return obj if isinstance(obj, dict) else {}
    except (ValueError, RecursionError, TypeError):
        return {}


def valid(obj):
    if not isinstance(obj, dict) or set(obj) != {"tool", "args"}:
        return False
    a = obj["args"]
    if not isinstance(a, dict):
        return False
    match obj["tool"]:
        case "search":
            return (
                set(a) == {"sku", "field"}
                and a["field"] in FIELDS
                and isinstance(a["sku"], str)
                and bool(re.fullmatch("P[0-9]{2}", a["sku"]))
            )
        case "math":
            return (
                set(a) == {"op", "a", "b"}
                and a["op"] in OPS
                and all(type(a[k]) is int and 1 <= a[k] <= 999 for k in ("a", "b"))
            )
        case "compare":
            return (
                set(a) == {"left", "right"}
                and a["left"] != a["right"]
                and all(
                    isinstance(x, str) and re.fullmatch("[A-Z]", x) for x in a.values()
                )
            )
        case "date":
            if (
                set(a) != {"start", "days"}
                or type(a["days"]) is not int
                or not 1 <= a["days"] <= 365
                or not isinstance(a["start"], str)
            ):
                return False
            try:
                return date.fromisoformat(a["start"]).isoformat() == a["start"]
            except ValueError:
                return False
    return False


def score(text, gold):
    obj = parse(text)
    tool = obj.get("tool") == gold["tool"]
    args = obj.get("args")
    correct = valid({"tool": gold["tool"], "args": args}) and args == gold["args"]
    schema = valid(obj)
    return dict(
        exact=schema and tool and correct, valid=schema, tool=tool, args=correct
    )


def aggregate(scores):
    if not scores:
        raise ValueError("empty evaluation")
    n = len(scores)
    tools = sum(s["tool"] for s in scores)
    return dict(
        n=n,
        **{
            k: sum(s[k] for s in scores) / n for k in ("exact", "valid", "tool", "args")
        },
        args_given_tool=sum(s["tool"] and s["args"] for s in scores) / tools
        if tools
        else None,
    )
