"""Predeclare the supplementary checkpoints using only development loss."""

import gc
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import set_seed

from lab.common import digest, tokenizer
from lab.model import inference

from .data import dev
from .io import OUT, REF, WORK, read, record
from .run import evaluate


def selection():
    choice = read(OUT / "choice.json")
    configs = {}
    for seed in (207, 901):
        name = f"planner-{seed}"
        history = read(OUT / (name + ".json"))["history"]
        step = min(
            (v for v in history if "eval_loss" in v), key=lambda v: v["eval_loss"]
        )["step"]
        for key, folder, mode in [
            (f"early-{seed}", f"checkpoint-{step}", "plan"),
            (f"matched-{seed}", "adapter", choice["best"]),
        ]:
            configs[key] = dict(
                name=name,
                folder=folder,
                mode=mode,
                sha=digest(WORK / name / folder / "adapter_model.safetensors"),
            )
    return dict(protocol=digest(Path("phase3/supplement.md")), configs=configs)


def main():
    record(OUT / "selection.json", selection())
    if sys.argv[1:] == ["lock"]:
        return
    from .freeze import verify

    verify()
    tok = tokenizer()
    for label, cfg in selection()["configs"].items():
        gc.collect()
        torch.cuda.empty_cache()
        set_seed(207)
        folder = WORK / cfg["name"] / cfg["folder"]
        m = PeftModel.from_pretrained(inference("base"), str(folder)).eval()
        for stage in ("dev", "final"):
            path = OUT / stage / (label + ".json")
            if path.exists():
                continue
            if cfg["folder"] == "checkpoint-72" or (
                cfg["folder"] == "adapter" and cfg["mode"] == "plan"
            ):
                data = (
                    read(OUT / (cfg["name"] + ".json"))["validation"]
                    if stage == "dev"
                    else read(OUT / "final" / (cfg["name"] + ".json"))
                )
            else:
                data = evaluate(
                    m,
                    tok,
                    dev() if stage == "dev" else read(REF / "final.json"),
                    cfg["mode"],
                )
            record(path, dict(data, model=label))
            print(label, stage, flush=True)
        del m


if __name__ == "__main__":
    main()
