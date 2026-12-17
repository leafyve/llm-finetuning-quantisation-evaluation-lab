"""Verify local artifacts omitted from the portable research archive."""

import json
import math
from pathlib import Path

from safetensors import safe_open
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from lab.common import digest

from .freeze import verify
from .paths import ROOT
from .paths import WORK as CACHE


def main():
    verify()
    for path in sorted((ROOT / "study").glob("*.json")):
        log = json.loads(path.read_text())
        folder = CACHE / path.stem
        adapter = folder / "adapter/adapter_model.safetensors"
        if log["sha"] != digest(adapter):
            raise ValueError(path)
        with safe_open(adapter, framework="numpy") as f:
            if (
                sum(math.prod(f.get_slice(k).get_shape()) for k in f.keys())
                != log["trainable"]
            ):
                raise ValueError(path)
        events = EventAccumulator(str(folder / "events")).Reload()
        for tag, key in [("train/loss", "loss"), ("eval/loss", "eval_loss")]:
            points = [(v["step"], v[key]) for v in log["history"] if key in v]
            for e, (step, value) in zip(events.Scalars(tag), points, strict=True):
                if e.step != step or not math.isclose(e.value, value, rel_tol=1e-6):
                    raise ValueError(path)
        for step in range(12, 12 * log["config"]["epochs"] + 1, 12):
            ckpt = folder / f"checkpoint-{step}"
            if (
                json.loads((ckpt / "trainer_state.json").read_text())["global_step"]
                != step
            ):
                raise ValueError(ckpt)
        if digest(ckpt / adapter.name) != log["sha"]:
            raise ValueError(path)
        print("Verified", path.stem)
    original = CACHE / "original.json"
    if original.exists():
        hashes = json.loads(original.read_text())
        edits = {"README.md", "docs/interview.md", "docs/resume.md"}
        changed = [
            k for k, v in hashes.items() if k not in edits and digest(Path(k)) != v
        ]
        if changed:
            raise ValueError(changed)
        print(
            "Preserved",
            len(hashes) - len(edits),
            "historical files excluding three updated guides",
        )


if __name__ == "__main__":
    main()
