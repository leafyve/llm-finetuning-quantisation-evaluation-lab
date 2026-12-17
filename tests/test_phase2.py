import json

import pytest

from lab.data import BASE, canonical, generate
from phase2.agent import action, complete, transact
from phase2.agent_cases import tasks
from phase2.alternatives import alternatives
from phase2.audit import check_label, overlap
from phase2.cases import call, chain, chat, date, dev, math, search, synthetic, training
from phase2.freeze import REFERENCE as ROOT
from phase2.freeze import fingerprint, partition
from phase2.score import metrics, schema, score
from phase2.statistics import paired


def test_audit_reconstructs_and_rejects_swapped_inputs():
    old = generate(207)
    assert all(check_label(r) for group in old.values() for r in group)
    row = next(
        r
        for r in old["test"]
        if r["gold"]["tool"] == "math" and r["gold"]["args"]["op"] == "divide"
    )
    row["gold"]["args"]["a"] += 1
    assert not check_label(row)


def test_audit_punctuation_and_whitespace():
    d = overlap(["a b c d e", "New   Request"], ["A b c d e!", "new request"])
    assert d == dict(exact=1, near=2, peak=1)


def test_whole_groups_and_frozen_panels():
    groups = dict(train=training(), dev=dev(), synthetic=synthetic(), agent=tasks())
    partition(groups)
    hashes = json.loads((ROOT / "design.json").read_text())["hashes"]
    assert all(fingerprint(v) == hashes[k] for k, v in groups.items())
    with pytest.raises(ValueError, match="family reuse"):
        partition(dict(train=training(), test=[dict(training()[0], id="other")]))


def test_control_after_annotation_corruption():
    # Rotate each block of eight labels. Adjacent none -> none leaves one label unchanged.
    clean, noisy = training(), training(noise=True)
    for i in range(12):
        block = [r["answers"] for r in clean[i * 8 : i * 8 + 8]]
        expected = block[1:] + block[:1] if i % 4 == 0 else block
        assert [r["answers"] for r in noisy[i * 8 : i * 8 + 8]] == expected
    assert sum(x["answers"] != y["answers"] for x, y in zip(clean, noisy)) == 21
    assert len(set(r["family"] for r in training(False))) == 8
    assert len(set(r["family"] for r in training(True))) == 24


def test_no_annotations_in_query():
    for r in dev() + synthetic() + alternatives():
        assert chat(r, "few") == chat(dict(r, answers=[]), "few")
        assert chat(r, "literal")[0]["content"].startswith(BASE)
        for gold in r["answers"]:
            assert score(canonical(gold), r)["exact"]
    for r in alternatives():
        assert len({a["tool"] for a in r["answers"]}) == 2


def test_ordered_dependencies():
    row = next(r for r in synthetic() if r["family"] == "calendar-chain")
    first, second = row["answers"][0]["calls"]
    assert schema(chain(first, second), row)
    assert not schema(chain(second, first), row)
    assert not schema(chain(search("P23", "hub"), second), row)
    assert not schema(chain(first, date("2041-10-11", "$2")), row)
    assert not schema({"calls": [first]}, row)


@pytest.mark.parametrize(
    "text",
    [
        '{"tool":"none","args":{"x":1}}',
        '{"tool":"none","tool":"none","args":{}}',
        '{"calls":1}',
        "[]",
        "null",
        "{}",
    ],
)
def test_malformed_inputs(text):
    assert score(text, dev()[0])["invalid"]


def test_dynamic_schema():
    r = dict(
        schemas=[
            dict(
                name="find",
                parameters=dict(
                    required=["id"],
                    properties={
                        "id": {"type": "integer"},
                        "op": {"type": "string", "enum": ["a", "b"]},
                    },
                ),
            )
        ],
        answers=[call("find", id=17)],
    )
    assert schema(call("find", id=17), r)
    for obj in (
        call("find", id=True),
        call("find", id=17, extra=0),
        call("find", id=17, op="z"),
        call("find"),
        math("add", 1, 2),
    ):
        assert not schema(obj, r)


def test_no_tool_does_not_inflate_args():
    rows = [
        dict(category="no_tool", score=score('{"tool":"none","args":{}}', dev()[5]))
    ]
    m = metrics(rows)
    assert m["no_tool"] == 1 and m["args"] is None and m["composition"] is None


def test_paired_uncertainty_counts_groups_not_slots():
    def fake(n):
        return [
            dict(family=str(i // 3), id=str(i), score=dict(exact=i < n))
            for i in range(6)
        ]

    s = paired(fake(6), fake(0))
    assert (s["groups"], s["p"], s["delta_ci"]) == (2, 0.5, [1, 1])
    assert paired(fake(3), fake(3))["p"] == 1
    with pytest.raises(ValueError):
        paired(fake(3), fake(3)[::-1])


def test_timing_boundaries():
    from phase2.inference import aggregate

    x = dict(ms=200, first_ms=20, tokens=10, allocated=100, reserved=200)
    a = aggregate([x, dict(x, ms=300)])
    assert (a["tps"], a["median_ms"], a["p95_ms"]) == (40, 250, None)
    assert aggregate([x] * 20)["p95_ms"] == 200
    with pytest.raises(ValueError):
        aggregate([dict(x, first_ms=201)])


def test_model_quantisation_and_adapter_identity(monkeypatch):
    import peft
    import torch

    from lab import model

    loads = []

    class M:
        def eval(self):
            return self

    def stub(*a, **kw):
        loads.append(kw)
        return M()

    adapters = []
    monkeypatch.setattr(model.AutoModelForCausalLM, "from_pretrained", stub)
    monkeypatch.setattr(
        peft.PeftModel, "from_pretrained", lambda m, p: adapters.append(p) or m
    )
    for name in ["lora", "qlora", "int8", "nf4"]:
        model.inference(name)
    assert loads[0]["quantization_config"] is None
    assert loads[2]["quantization_config"].load_in_8bit
    for i in [1, 3]:
        q = loads[i]["quantization_config"]
        assert (
            q.load_in_4bit
            and q.bnb_4bit_quant_type == "nf4"
            and q.bnb_4bit_use_double_quant
            and q.bnb_4bit_compute_dtype == torch.bfloat16
        )
    assert len(adapters) == 2 and all(
        name in path for name, path in zip(["lora", "qlora"], adapters)
    )


def test_reject_invalid_agent_route_and_require_evidence():
    assert action(canonical(math("add", 2, 3))) == math("add", 2, 3)
    assert action(canonical(call("none"))) is None
    assert action(canonical(call("sql", hub="West", metric="units"))) is None
    assert not complete(
        dict(reason=None, answer=dict(status="ok", values=["17"], citations=[])), ["17"]
    )


def test_bridge_does_not_send_labels():
    from io import StringIO
    from types import SimpleNamespace

    proc = SimpleNamespace(
        stdin=StringIO(), stdout=StringIO('{"request":"example"}\n{"result":{}}\n')
    )
    transact(
        proc,
        "example",
        lambda q: dict(output=canonical(math("add", 2, 3)), prompt=11, tokens=10),
    )
    query, reply = map(json.loads, proc.stdin.getvalue().splitlines())
    assert query == "example" and set(reply) == {"action", "tokens", "prompt"}


def test_comparison_rejects_prompt_or_decoding_drift():
    from phase2.report import check_design

    data = {
        key: json.loads((ROOT / "final" / f"{key}.json").read_text())
        for key in ("few", "lora-matched")
    }
    expected = {"few": ("base", "few"), "lora-matched": ("lora", "few")}
    check_design(data, expected)
    run = data["lora-matched"]
    for field, wrong in [
        ("name", "base"),
        ("mode", "basic"),
        ("batch", 1),
        ("cap", 48),
    ]:
        with pytest.raises(ValueError, match="mismatch"):
            check_design(data | {"lora-matched": run | {field: wrong}}, expected)
    run["records"][0]["prompt"] += 1
    with pytest.raises(ValueError, match="prompt lengths"):
        check_design(data, expected)
