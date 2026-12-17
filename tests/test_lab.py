import copy
import json

import pytest

from lab import data
from lab.metrics import aggregate, parse, score, valid

GOLD = {"tool": "math", "args": {"op": "add", "a": 1, "b": 2}}


def test_balanced_disjoint_generation():
    groups, audit = data.audit(data.generate(207))
    assert groups == data.generate(207)
    assert groups != data.generate(208)
    assert audit["dropped"] == 0
    assert max(audit["max_cross_split_jaccard"].values()) < 0.8
    assert all(set(c) == set(data.TOOLS) for c in audit["classes"].values())
    assert [set(c.values()) for c in audit["classes"].values()] == [{48}, {16}, {16}]
    assert all(valid(row["gold"]) for split in groups.values() for row in split)


def test_duplicates_and_leakage():
    groups = data.generate(207)
    row = groups["train"][0]
    groups["train"].append(dict(row, query="  " + row["query"].upper()))
    assert data.audit(groups)[1]["dropped"] == 1
    groups["test"].append(row)
    with pytest.raises(ValueError, match="leakage"):
        data.audit(groups)


@pytest.mark.parametrize("field", ["family", "gold", "query"])
def test_disallow_cross_split_reuse(field):
    groups = data.generate(207)
    first = groups["train"][0]
    case = next(x for x in groups["test"] if x["gold"]["tool"] == first["gold"]["tool"])
    case[field] = first[field] + "!" if field == "query" else first[field]
    with pytest.raises(ValueError, match="leakage|near duplicate"):
        data.audit(groups)


def test_chat_examples_are_training_only():
    train = data.generate(207)["train"]
    chat = data.messages("request", "few", train)
    assert len(chat) == 10
    assert set(x["content"] for x in chat[1:-1:2]) <= {r["query"] for r in train}
    assert chat[-1]["content"] == "request"


@pytest.mark.parametrize(
    "text",
    [
        "junk",
        "[]",
        "null",
        "42",
        '{"x":NaN}',
        '{"x":1,"x":2}',
        '{"args":{"a":1,"a":1}}',
        "Here is the answer: {}",
    ],
)
def test_invalid_output(text):
    assert parse(text) == {}
    assert not any(score(text, GOLD).values())


@pytest.mark.parametrize("wrong", [True, 1.0, "1", None, -1, 1000, {}, []])
def test_json_types_are_strict(wrong):
    obj = copy.deepcopy(GOLD)
    obj["args"]["a"] = wrong
    assert score(json.dumps(obj), GOLD) == dict(
        tool=True, args=False, exact=False, valid=False
    )


def test_validity_and_exactness_are_distinct():
    good = score(' {"args":{"b":2,"a":1,"op":"add"}, "tool":"math"} ', GOLD)
    assert all(good.values())
    extra = score(json.dumps(dict(GOLD, comment="ok")), GOLD)
    assert extra == dict(tool=True, args=True, valid=False, exact=False)
    wrong = score(json.dumps(dict(GOLD, tool="add")), GOLD)
    assert wrong == dict(tool=False, args=True, valid=False, exact=False)
    flipped = score('{"tool":"math","args":{"op":"add","a":2,"b":1}}', GOLD)
    assert flipped["valid"] and not flipped["exact"]
    assert aggregate([good, extra, wrong, flipped]) == dict(
        n=4, tool=0.75, args=0.75, valid=0.5, exact=0.25, args_given_tool=2 / 3
    )
    assert aggregate([wrong])["args_given_tool"] is None
    with pytest.raises(ValueError):
        aggregate([])


def test_invalid_schema_boundaries():
    for tool, args in [
        ("search", dict(sku="P1", field="price")),
        ("date", dict(start="2025-02-29", days=1)),
        ("compare", dict(left="A", right="A")),
        ("search", dict(sku="P21", field="value")),
        ("date", dict(start="2024-01-01", days=False)),
        ("compare", dict(left="A", right="a")),
    ]:
        assert not valid(dict(tool=tool, args=args))


def test_completion_boundary_and_no_truncation(monkeypatch):
    class FakeTokenizer:
        eos_token_id = 7

        def apply_chat_template(self, chat, add_generation_prompt=False):
            return [4, 5] if add_generation_prompt else [4, 5, 6, 7]

    row = data.generate(207)["train"][0]
    assert data.encode(FakeTokenizer(), row)["completion_mask"] == [0, 0, 1, 1]
    monkeypatch.setitem(data.C, "sequence_length", 3)
    with pytest.raises(ValueError, match="too long"):
        data.encode(FakeTokenizer(), row)
