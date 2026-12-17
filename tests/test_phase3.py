import asyncio
import json

import pytest

from lab.data import canonical
from phase2.cases import chain, compare, date, math, search
from phase2.freeze import fingerprint
from phase3.data import dev, messages, training
from phase3.diagnose import shape
from phase3.execute import bind, execute
from phase3.freeze import pair
from phase3.heldout import final
from phase3.io import REF, read
from phase3.scoring import schema, score


def test_frozen_cases_and_gold():
    for k, rows in dict(train=training(), dev=dev(), final=final()).items():
        assert rows == read(REF / (k + ".json"))
        assert fingerprint(rows) == read(REF / "design.json")["hashes"][k]
        assert all(score(canonical(r["gold"]), r["gold"])["exact"] for r in rows)
    assert not {pair(r) for r in training() + dev()} & {
        pair(r) for r in final() if r["group"] in ("novel", "revisited")
    }
    assert all(
        not (v["exact"] or v["targets"] or v["near"])
        for v in read(REF / "design.json")["overlap"].values()
    )


def test_legacy_prompt_ablation():
    legacy, clean = [messages("q", m) for m in ("legacy", "clean")]
    assert legacy[1:] == clean[1:]
    assert (
        "Choose one signature" in legacy[0]["content"]
        and "Choose one signature" not in clean[0]["content"]
    )
    examples = messages("q", "examples")
    assert len(examples) == 18 and examples[-1]["content"] == "q"
    assert all(
        examples[i]["content"] in {r["query"] for r in training()}
        for i in range(1, 17, 2)
    )
    assert messages("q", "plan")[0] == examples[0]


A = search("P10", "stock")
B = date("2051-02-28", "$1")


@pytest.mark.parametrize(
    "obj",
    [
        chain(A),
        chain(A, B, A, A),
        chain(B, A),
        chain(A, date("2051-02-28", "$2")),
        chain(search("P10", "hub"), B),
        chain(compare("A", "B"), B),
        chain(A, math("add", "$0", 3)),
        chain(A, math("add", True, 4)),
        chain(A, dict(B, extra=1)),
        chain(A, math("add", "$01", 4)),
        chain(A, dict(tool="search", args=dict(sku="$1", field="price"))),
    ],
)
def test_reject_invalid_plan(obj):
    assert not schema(obj)


def test_semantic_metrics():
    d = score(canonical(chain(A, date("2051-02-28", 9))), chain(A, B))
    assert d["tools"] and d["first"] and d["valid"]
    assert not d["exact"] and not d["reference"] and not d["second"]
    assert not score(canonical(A) + canonical(B), chain(A, B))["valid"]
    assert not score('{"calls":[],"calls":[]}', chain(A, B))["valid"]
    assert shape(canonical(A) + canonical(B)) == "adjacent objects"
    assert not score(canonical(chain(A, B)), chain(A, date("2051-02-28", 9)))["exact"]


def test_bind_values_without_mutation():
    for bad in ["1000", "-2", "0", "East", "1.0", "0.1"]:
        assert bind(B, [dict(evidence=[dict(value=bad)])]) is None
    assert bind(B, [dict(evidence=[dict(value="9")])]) == date("2051-02-28", 9)
    assert B["args"]["days"] == "$1"


def test_dispatch_and_dependency():
    calls = []

    async def invoke(c):
        calls.append(c)
        return None, [dict(id="x", value=str(9 * len(calls)))]

    result = asyncio.run(
        execute(chain(A, math("add", "$1", 9), date("2051-02-28", "$2")), invoke)
    )
    assert result["error"] is None and calls == [
        A,
        math("add", 9, 9),
        date("2051-02-28", 18),
    ]
    assert asyncio.run(execute(chain(B, A), invoke))["error"] == "schema"
    assert len(calls) == 3


def test_no_dispatch_after_error():
    async def fail(call):
        return "missing", []

    result = asyncio.run(execute(chain(A, B), fail))
    assert result["error"] == "missing" and len(result["trace"]) == 1


def test_no_silent_result_overwrite(tmp_path):
    from phase3.io import record

    p = tmp_path / "run.json"
    record(p, {"seed": 1})
    record(p, {"seed": 1})
    with pytest.raises(FileExistsError):
        record(p, {"seed": 2})
    assert json.loads(p.read_text()) == {"seed": 1}


def test_diagnosis_consistency():
    from collections import Counter
    from pathlib import Path

    from lab.common import digest

    report = read(REF / "diagnosis.json")
    historical = Path("phase2/evidence/final")
    assert len(report["inputs"]) == 11
    assert len(report["rows"]) == 88
    assert max(report["gold_tokens"].values()) <= 80
    shapes = Counter()
    for name, sha in report["inputs"].items():
        assert digest(historical / name) == sha
        for r in read(historical / name)["records"]:
            if r["category"] == "composition":
                shapes[shape(r["output"])] += 1
                assert not r["score"]["exact"]
    assert dict(shapes) == report["shapes"]


def test_selection_gate_and_stale_metrics():
    from phase3.data import MODES
    from phase3.report import checked
    from phase3.run import choose

    data = {m: read(REF / "dev" / (m + ".json")) for m in MODES}
    assert choose(data) == read(REF / "choice.json")
    variant = data["examples"]
    checked(variant, dev(), "examples")
    for x in variant["rows"]:
        x["score"]["exact"] = True
    assert not choose(data)["train"]
    with pytest.raises(ValueError, match="stale score"):
        checked(variant, dev(), "examples")
    with pytest.raises(ValueError, match="wrong prompt"):
        checked(variant, dev(), "legacy")


def test_revised_scorer_rejects_invalid_or_missing_schema():
    assert not schema({})
    assert not schema(
        {"calls": [A, {"tool": "date", "args": {"start": "2051-02-29", "days": "$1"}}]}
    )
    assert not schema({"calls": [A, B], "note": "wrong"})
    assert not schema({"calls": [[], A]})
    assert not schema({"calls": [math("add", 2, 3), math("add", "$2", 4)]})
