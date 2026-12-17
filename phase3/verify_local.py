"""Checks requiring local weights and event logs, separate from portable scoring."""

import math
from pathlib import Path

from safetensors import safe_open
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from lab.common import digest
from lab.preflight import check_files

from .io import OUT, WORK, read


def verify_weights():
    for seed in (207, 901):
        label = f"planner-{seed}"
        trial = read(OUT / (label + ".json"))
        folder = WORK / label
        weights = folder / "adapter/adapter_model.safetensors"
        if digest(weights) != trial["sha"]:
            raise ValueError(weights)
        with safe_open(weights, framework="numpy") as tensors:
            n = sum(math.prod(tensors.get_slice(k).get_shape()) for k in tensors.keys())
            if n != trial["trainable"]:
                raise ValueError("trainable parameter mismatch")
        events = EventAccumulator(
            str(folder / "events"), size_guidance={"scalars": 0}
        ).Reload()
        for key, tag in [("loss", "train/loss"), ("eval_loss", "eval/loss")]:
            expected = [(x["step"], x[key]) for x in trial["history"] if key in x]
            for e, (step, v) in zip(events.Scalars(tag), expected, strict=True):
                if e.step != step or not math.isclose(e.value, v, rel_tol=1e-6):
                    raise ValueError("loss mismatch")
        for step in (24, 48, 72):
            ck = folder / f"checkpoint-{step}"
            state = read(ck / "trainer_state.json")
            if state["global_step"] != step or state["log_history"] != [
                v
                for v in trial["history"]
                if v["step"] <= step and "train_runtime" not in v
            ]:
                raise ValueError(ck)
            if not all(
                (ck / f).is_file()
                for f in ("optimizer.pt", "scheduler.pt", "adapter_model.safetensors")
            ):
                raise ValueError("incomplete checkpoint")
        if digest(ck / weights.name) != trial["sha"]:
            raise ValueError("final checkpoint mismatch")
        print("Verified", label, n, "parameters, events and checkpoints")
    for c in read(OUT / "selection.json")["configs"].values():
        if (
            digest(WORK / c["name"] / c["folder"] / "adapter_model.safetensors")
            != c["sha"]
        ):
            raise ValueError(c["folder"])


def verify_originals():
    before = Path("runs/phase3/before.json")
    if before.exists():
        hashes = read(before)
        changed = [
            k
            for k, v in hashes.items()
            if not Path(k).is_file() or digest(Path(k)) != v
        ]
        if changed:
            raise ValueError(changed)
        print("Preserved", len(hashes), "pre-existing files")


if __name__ == "__main__":
    check_files(False)
    verify_weights()
    verify_originals()
