"""Evaluate only fixed suites. Timing covers model.generate, excluding tokenisation and scoring."""

import argparse
import gc
import json
import statistics
import time

from .common import C, DATA, OUT, RUN, digest, rows, save, tokenizer
from .data import messages
from .metrics import aggregate, score
from .model import decoding, inference
import torch
from transformers import set_seed

BASELINES = ("base", "few")
FINAL = (*BASELINES, "lora", "qlora", "int8", "nf4")


def device_inputs(tok, batch, mode, examples):
    prompts = [
        tok.apply_chat_template(
            messages(row["query"], mode, examples),
            tokenize=False,
            add_generation_prompt=True,
        )
        for row in batch
    ]
    return tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(
        "cuda"
    )


@torch.inference_mode()
def generate(model, tok, inputs):
    config = decoding(tok)
    torch.cuda.synchronize()
    start = time.perf_counter()
    outputs = model.generate(**inputs, generation_config=config)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    result = []
    for ids in outputs[:, inputs.input_ids.shape[1] :].tolist():
        stop = next((i for i, v in enumerate(ids) if v in config.eos_token_id), None)
        length = len(ids) if stop is None else stop + 1
        result.append(
            dict(
                output=tok.decode(ids[:stop], skip_special_tokens=False),
                tokens=length,
                capped=stop is None,
            )
        )
    return result, elapsed


def measure(kind, cases, batch_size, mode="base", repeats=1):
    set_seed(C["seed"])
    gc.collect()
    torch.cuda.empty_cache()
    tok = tokenizer()
    examples = rows("train")
    torch.cuda.synchronize()
    start = time.perf_counter()
    model = inference(kind)
    torch.cuda.synchronize()
    load = time.perf_counter() - start
    generate(model, tok, device_inputs(tok, examples[:batch_size], mode, examples))
    torch.cuda.reset_peak_memory_stats()
    records, timings = [], []
    for rep in range(repeats):
        for i in range(0, len(cases), batch_size):
            batch = cases[i : i + batch_size]
            inputs = device_inputs(tok, batch, mode, examples)
            outputs, seconds = generate(model, tok, inputs)
            timings.append(seconds)
            for row, answer, length in zip(
                batch, outputs, inputs.attention_mask.sum(1).tolist(), strict=True
            ):
                records.append(
                    dict(
                        **row,
                        **answer,
                        prompt_tokens=length,
                        repeat=rep,
                        scores=score(answer["output"], row["gold"]),
                    )
                )
    total = sum(timings)
    summary = dict(
        **aggregate([r["scores"] for r in records]),
        mean_prompt_tokens=statistics.mean(r["prompt_tokens"] for r in records),
        generated_tokens=sum(r["tokens"] for r in records),
        capped=sum(r["capped"] for r in records),
        load_seconds=load,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        median_batch_ms=1000 * statistics.median(timings),
        seconds=total,
        requests_per_second=len(records) / total,
        tokens_per_second=sum(r["tokens"] for r in records) / total,
    )
    print(kind, mode, batch_size, summary, flush=True)
    return dict(
        kind=kind,
        mode=mode,
        batch_size=batch_size,
        repeats=repeats,
        config=C,
        summary=summary,
        batch_seconds=timings,
        predictions=records,
    )


def final_checks():
    for name in ("lora", "qlora"):
        log = json.loads((OUT / f"{name}-train.json").read_text())
        if (
            log["config"] != C
            or log["method"] != name
            or log["adapter_config"]
            != json.loads((RUN / name / "adapter/adapter_config.json").read_text())
            or log["adapter_sha256"]
            != digest(RUN / name / "adapter/adapter_model.safetensors")
            or log["dataset_sha256"] != digest(OUT / "dataset.json")
        ):
            raise ValueError("mismatched training artifacts")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("baseline", "final", "load"))
    parser.add_argument(
        "--adapter", choices=("lora", "qlora", "merged"), default="lora"
    )
    args = parser.parse_args()
    if args.stage == "load":
        tok = tokenizer()
        batch = device_inputs(tok, [{"query": "Compute 31 plus 17."}], "base", [])
        print(generate(inference(args.adapter), tok, batch))
        return
    final = args.stage == "final"
    if final:
        final_checks()
    split = "test" if final else "validation"
    cases = rows(split)
    for name in FINAL if final else BASELINES:
        path = OUT / split / f"{name}.json"
        if path.exists():
            raise FileExistsError(
                f"{path} already exists. Use a fresh LAB_RESULTS directory."
            )
        result = measure(
            "base" if name == "few" else name,
            cases,
            C["eval_batch_size"],
            "few" if name == "few" else "base",
        )
        save(
            path,
            dict(**result, split=split, split_sha256=digest(DATA / f"{split}.jsonl")),
        )


if __name__ == "__main__":
    main()
