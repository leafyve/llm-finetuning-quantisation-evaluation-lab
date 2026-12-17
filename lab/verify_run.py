"""Check the local checkpoints, loss events and final weights without generating predictions."""

import json
import math

from safetensors import safe_open
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from .common import C, OUT, RUN, digest, rows
from .preflight import check_files


def verify_training(name):
    run = RUN / name
    report = json.loads((OUT / f"{name}-train.json").read_text())
    if (
        report["config"] != C
        or report["method"] != name
        or report["dataset_sha256"] != digest(OUT / "dataset.json")
    ):
        raise ValueError("training provenance mismatch")
    adapter = run / "adapter"
    weights = adapter / "adapter_model.safetensors"
    if (
        digest(weights) != report["adapter_sha256"]
        or json.loads((adapter / "adapter_config.json").read_text())
        != report["adapter_config"]
    ):
        raise ValueError("adapter differs from training export")
    with safe_open(weights, framework="numpy") as tensors:
        count = sum(
            math.prod(tensors.get_slice(key).get_shape()) for key in tensors.keys()
        )
    if count != report["trainable"]:
        raise ValueError("adapter size mismatch")

    history = report["history"]
    events = EventAccumulator(
        str(run / "tensorboard"), size_guidance={"scalars": 0}
    ).Reload()
    for key, tag in [("loss", "train/loss"), ("eval_loss", "eval/loss")]:
        expected = [(row["step"], row[key]) for row in history if key in row]
        if not expected:
            raise ValueError(f"missing {key}")
        for (step, value), event in zip(expected, events.Scalars(tag), strict=True):
            if event.step != step or not math.isclose(event.value, value, rel_tol=1e-6):
                raise ValueError(f"inconsistent {tag} at step {step}")

    steps = [row["step"] for row in history if "eval_loss" in row]
    if len(steps) != math.ceil(C["epochs"]) or steps[-1] != history[-1]["step"]:
        raise ValueError("incomplete training history")
    for step in steps[-3:]:
        folder = run / f"checkpoint-{step}"
        state = json.loads((folder / "trainer_state.json").read_text())
        if state["global_step"] != step or state["log_history"] != [
            row for row in history if row["step"] <= step and "train_runtime" not in row
        ]:
            raise ValueError(f"inconsistent checkpoint {step}")
        for filename in [
            "adapter_model.safetensors",
            "optimizer.pt",
            "scheduler.pt",
            "rng_state.pth",
        ]:
            if (folder / filename).stat().st_size == 0:
                raise ValueError(f"empty checkpoint artifact {filename}")
    if digest(run / f"checkpoint-{steps[-1]}" / weights.name) != digest(weights):
        raise ValueError("export does not match the last checkpoint")
    print(
        name,
        count,
        "parameters, verified TensorBoard losses and checkpoints",
        steps[-3:],
    )


def main():
    env = json.loads((OUT / "environment.json").read_text())
    if env["model_sha256"] != check_files(False) or env["config"] != C:
        raise ValueError("model or configuration drift")
    for split in ("train", "validation", "test"):
        print(split, len(rows(split)), "rows verified")
    for name in ("lora", "qlora"):
        verify_training(name)


if __name__ == "__main__":
    main()
