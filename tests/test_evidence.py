import copy
import json
from pathlib import Path

import pytest

from lab.data import generate
from lab.report import check


def test_rescore_validation_predictions(monkeypatch):
    record = json.loads(Path("results/validation/base.json").read_text(encoding="utf8"))
    monkeypatch.setattr("lab.report.C", record["config"])
    expected = generate(record["config"]["seed"])["validation"]
    check(record, expected)
    for field in ("scores", "time", "order", "cap", "tokens", "prompt", "repeat"):
        tampered = copy.deepcopy(record)
        if field == "scores":
            row = tampered["predictions"][0]
            row["scores"]["exact"] = not row["scores"]["exact"]
        elif field == "time":
            tampered["batch_seconds"][0] += 1
        elif field == "cap":
            tampered["summary"]["capped"] += 1
        elif field == "tokens":
            tampered["predictions"][0]["tokens"] = 0
        elif field == "prompt":
            tampered["predictions"][0]["prompt_tokens"] += 1
        elif field == "repeat":
            tampered["predictions"][0]["repeat"] = 2
        else:
            tampered["predictions"].reverse()
        with pytest.raises(ValueError):
            check(tampered, expected)
