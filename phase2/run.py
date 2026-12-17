"""Generate exactly one response per case. No test-driven selection."""

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, set_seed

from lab.common import digest, save, tokenizer
from lab.model import decoding, inference

from .assets import BIG
from .cases import chat, dev
from .paths import ROOT as OUT
from .paths import WORK as CACHE
from .score import metrics, score

CAP = 80
BATCH = 8


def load(name):
    if name == "large":
        if (
            digest(BIG / "model.safetensors")
            != "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"
        ):
            raise ValueError("larger model hash mismatch")
        if any(
            digest(BIG / p) != digest(Path("model") / p)
            for p in ("tokenizer_config.json", "tokenizer.json")
        ):
            raise ValueError("incompatible tokenizers")
        return AutoModelForCausalLM.from_pretrained(
            str(BIG),
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="sdpa",
        ).eval()
    if name.startswith("sft-"):
        from peft import PeftModel

        if (
            digest(CACHE / name / "adapter/adapter_model.safetensors")
            != json.loads((OUT / "study" / (name + ".json")).read_text())["sha"]
        ):
            raise ValueError("adapter mismatch")
        return PeftModel.from_pretrained(
            inference("base"), str(CACHE / name / "adapter")
        ).eval()
    return inference(name)


def inputs(tok, rows, mode):
    prompts = [
        tok.apply_chat_template(
            chat(r, mode), tokenize=False, add_generation_prompt=True
        )
        for r in rows
    ]
    return tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(
        "cuda"
    )


@torch.inference_mode()
def predict(model, tok, batch, mode):
    x = inputs(tok, batch, mode)
    config = decoding(tok)
    config.max_new_tokens = CAP
    torch.cuda.synchronize()
    start = time.perf_counter()
    y = model.generate(**x, generation_config=config)
    torch.cuda.synchronize()
    sec = time.perf_counter() - start
    out = []
    for row, ids, n in zip(
        batch,
        y[:, x.input_ids.shape[1] :].tolist(),
        x.attention_mask.sum(1).tolist(),
        strict=True,
    ):
        stop = next((i for i, v in enumerate(ids) if v in config.eos_token_id), None)
        text = tok.decode(ids[:stop], skip_special_tokens=False)
        out.append(
            dict(
                id=row["id"],
                family=row["family"],
                category=row["category"],
                output=text,
                prompt=n,
                tokens=len(ids) if stop is None else stop + 1,
                capped=stop is None,
                score=score(text, row),
            )
        )
    return out, sec


def measure(model, tok, rows, mode):
    records, times = [], []
    torch.cuda.reset_peak_memory_stats()
    for i in range(0, len(rows), BATCH):
        batch, sec = predict(model, tok, rows[i : i + BATCH], mode)
        times.append(sec)
        records += batch
    return dict(
        metrics=metrics(records),
        records=records,
        batch_seconds=times,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
    )


def run_suite(stage, cases, variants, resume=False):
    tok = tokenizer()
    for label, name, mode in variants:
        path = OUT / stage / (label + ".json")
        if path.exists():
            prior = json.loads(path.read_text())
            if resume and (
                prior["name"],
                prior["mode"],
                [x["id"] for x in prior["records"]],
            ) == (name, mode, [x["id"] for x in cases]):
                continue
            raise FileExistsError(path)
        set_seed(207)
        gc.collect()
        torch.cuda.empty_cache()
        model = load(name)
        predict(model, tok, dev()[:BATCH], mode)
        data = measure(model, tok, cases, mode)
        save(path, dict(name=name, mode=mode, cap=CAP, batch=BATCH, **data))
        print(stage, label, data["metrics"], flush=True)
        del model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["dev", "final"])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    stage = args.stage
    variants = [
        ("original", "base", "basic"),
        ("guided", "base", "guided"),
        ("few", "base", "few"),
    ]
    if stage == "dev":
        run_suite(
            stage,
            dev(),
            variants + [("lora", "lora", "basic"), ("qlora", "qlora", "basic")],
            args.resume,
        )
    else:
        from .cases import synthetic
        from .freeze import verify
        from .score import bfcl

        verify()
        choice = json.loads((OUT / "choice.json").read_text())
        mode = choice["prompt"]
        variants += [(n, n, "basic") for n in ("lora", "qlora")]
        variants += [(n, n, "basic") for n in choice["final"]]
        variants += [
            (n + "-matched", n, mode) for n in ["lora", "qlora"] + choice["final"][:1]
        ]
        variants += [("large", "large", mode)]
        from .alternatives import alternatives

        run_suite(stage, synthetic() + bfcl() + alternatives(), variants, args.resume)


if __name__ == "__main__":
    main()
