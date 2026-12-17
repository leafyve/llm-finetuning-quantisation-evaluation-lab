"""Read-only Phase 2 failure attribution. No output repair is used in scoring."""

import json
from collections import Counter
from pathlib import Path

from lab.common import digest, tokenizer
from lab.data import canonical
from lab.metrics import parse
from phase2.cases import synthetic, training
from phase2.score import score

from .io import REF, read, record
from .scoring import steps


def shape(s):
    x = parse(s)
    if not x:
        try:
            first, offset = json.JSONDecoder().raw_decode(s)
            second = json.loads(s[offset:])
            if isinstance(first, dict) and isinstance(second, dict):
                return "adjacent objects"
        except ValueError:
            pass
        return "unparsed or empty"
    if "calls" in x:
        return "two steps" if len(steps(x)) == 2 else "other calls"
    if "tool" in x:
        return "one tool object"
    return "wrong keys"


def audit():
    cases = {r["id"]: r for r in synthetic() if r["category"] == "composition"}
    rows = []
    files = sorted(Path("phase2/evidence/final").glob("*.json"))
    for path in files:
        data = read(path)
        sub = [r for r in data["records"] if r["id"] in cases]
        if len(sub) != 8 or data["cap"] != 80:
            raise ValueError(path)
        for r in sub:
            case = cases[r["id"]]
            if r["score"] != score(r["output"], case):
                raise ValueError(path)
            rows.append(
                dict(
                    system=path.stem,
                    id=r["id"],
                    shape=shape(r["output"]),
                    capped=r["capped"],
                    placeholder='"$1"' in r["output"],
                    valid=r["score"]["valid"],
                    exact=r["score"]["exact"],
                )
            )
    if len(rows) != 88 or any(r["exact"] for r in rows):
        raise ValueError("historical discrepancy")
    tok = tokenizer()
    sizes = {}
    for key, r in cases.items():
        text = canonical(r["answers"][0])
        if not score(text, r)["exact"]:
            raise ValueError(key)
        sizes[key] = len(tok.encode(text, add_special_tokens=False)) + 1
    return dict(
        inputs={x.name: digest(x) for x in files},
        rows=rows,
        gold_tokens=sizes,
        training_plans=sum("calls" in x["answers"][0] for x in training()),
        shapes=dict(Counter(x["shape"] for x in rows)),
        counts={
            key: sum(r[key] for r in rows)
            for key in ("capped", "placeholder", "valid", "exact")
        },
    )


if __name__ == "__main__":
    result = audit()
    record(REF / "diagnosis.json", result)
    print(result["counts"], result["shapes"], result["gold_tokens"])
