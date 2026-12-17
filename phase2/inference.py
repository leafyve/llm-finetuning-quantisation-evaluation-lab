"""Fixed-work CUDA microbenchmarks and separate unconstrained accuracy probes."""

import gc
import os
import statistics
import subprocess
import time

import numpy as np
import torch
from peft import PeftModel
from transformers import StoppingCriteria, StoppingCriteriaList, set_seed

from lab.common import RUN, digest, save, tokenizer
from lab.model import base, decoding

from .cases import dev
from .paths import ROOT as OUT
from .run import inputs, measure

# The same adapter is loaded twice to isolate inference precision from training recipe.
PAIRS = [
    ("base", None),
    ("nf4", "qlora"),
    ("int8", None),
    ("base", "lora"),
    ("nf4", None),
    ("base", "qlora"),
    ("nf4", "lora"),
]
N = 24
LENGTH = 16


def telemetry():
    def query(key, fields):
        return subprocess.check_output(
            [
                "nvidia-smi",
                "--query-" + key + "=" + fields,
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).splitlines()

    peers = [
        line.split(",")[0]
        for line in query("compute-apps", "pid,process_name")
        if "explorer.exe" not in line.lower() and line.split(",")[0] != str(os.getpid())
    ]
    return dict(
        peers=len(peers),
        gpu=query(
            "gpu", "memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm"
        )[0],
    )


def aggregate(samples):
    if not samples or any(
        s["ms"] <= 0 or not 0 < s["first_ms"] <= s["ms"] or s["tokens"] <= 0
        for s in samples
    ):
        raise ValueError("invalid timing")
    lat = [s["ms"] for s in samples]
    return dict(
        n=len(samples),
        median_ms=statistics.median(lat),
        p95_ms=float(np.percentile(lat, 95)) if len(lat) >= 20 else None,
        ttft_ms=statistics.median(s["first_ms"] for s in samples),
        tps=1000 * sum(s["tokens"] for s in samples) / sum(lat),
        allocated=max(s["allocated"] for s in samples),
        reserved=max(s["reserved"] for s in samples),
    )


class First(StoppingCriteria):
    def __init__(self):
        self.when = None

    def __call__(self, input_ids, scores, **kwargs):
        if self.when is None:
            torch.cuda.synchronize()
            self.when = time.perf_counter()
        return False


@torch.inference_mode()
def timed(model, tok, x):
    cfg = decoding(tok)
    cfg.min_new_tokens = cfg.max_new_tokens = LENGTH
    event = First()
    stop = StoppingCriteriaList([event])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = model.generate(**x, generation_config=cfg, stopping_criteria=stop)
    torch.cuda.synchronize()
    end = time.perf_counter()
    count = result.numel() - x.input_ids.numel()
    if count != len(x.input_ids) * LENGTH:
        raise RuntimeError("variable work")
    return dict(
        ms=(end - start) * 1000,
        first_ms=(event.when - start) * 1000,
        tokens=count,
        allocated=torch.cuda.max_memory_allocated() / 2**20,
        reserved=torch.cuda.max_memory_reserved() / 2**20,
    )


@torch.inference_mode()
def probe(model, tok):
    # Feed identical gold prefixes on development only. Compare next-token ranks at every supervised position.
    from .train import encode

    points = []
    for row in dev()[:8]:
        example = encode(tok, row)
        ids = torch.tensor([example["input_ids"]], device="cuda")
        start = example["completion_mask"].index(1)
        logits = (
            model(
                input_ids=ids, use_cache=False, logits_to_keep=ids.shape[1] - start + 1
            )
            .logits[0, :-1]
            .float()
        )
        top, indices = logits.topk(2)
        for pos, (gold, best, gap) in enumerate(
            zip(
                ids[0, start:].tolist(),
                indices[:, 0].tolist(),
                (top[:, 0] - top[:, 1]).tolist(),
                strict=True,
            )
        ):
            points.append(
                dict(id=row["id"], position=pos, gold=gold, best=best, margin=gap)
            )
    return points


def run(kind, adapter, tok):
    set_seed(207)
    gc.collect()
    torch.cuda.empty_cache()
    m = base(kind)
    sha = None
    if adapter:
        path = RUN / adapter / "adapter"
        sha = digest(path / "adapter_model.safetensors")
        m = PeftModel.from_pretrained(m, str(path))
    m.eval()
    x = inputs(tok, dev()[:4], "basic")
    tele = [telemetry()]
    for _ in range(2):
        timed(m, tok, x)
    samples = []
    for i in range(N):
        if i % 6 == 0:
            tele.append(telemetry())
        samples.append(timed(m, tok, x))
    tele.append(telemetry())
    record = dict(
        kind=kind,
        adapter=adapter,
        sha=sha,
        batch=4,
        length=LENGTH,
        warmups=2,
        telemetry=tele,
        prompt_tokens=x.attention_mask.sum(1).tolist(),
        samples=samples,
        summary=aggregate(samples),
        development=measure(m, tok, dev(), "basic"),
        probe=probe(m, tok),
    )
    return record


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    tok = tokenizer()
    for kind, adapter in PAIRS:
        name = kind + "-" + (adapter or "original")
        path = OUT / "speed" / (name + ".json")
        if path.exists():
            if args.resume:
                continue
            raise FileExistsError(path)
        data = run(kind, adapter, tok)
        save(path, data)
        print(
            name, data["summary"], data["development"]["metrics"]["exact"], flush=True
        )
