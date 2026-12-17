import gc
import sys
import time

import torch
from transformers import set_seed

from lab.common import digest, tokenizer
from lab.model import decoding
from lab.preflight import check_files
from phase2.cases import chat
from phase2.freeze import fingerprint
from phase2.run import load

from .data import MODES, dev, messages
from .io import OUT, REF, WORK, read, record
from .scoring import score


def prompt(q, mode):
    return (
        chat(dict(query=q, extra=""), "basic") if mode == "basic" else messages(q, mode)
    )


def choose(data):
    def key(k):
        return tuple(
            sum(
                r["score"]["exact"]
                for r in data[k]["rows"]
                if (r["group"] == "single") == single
            )
            for single in (False, True)
        )

    best = max(MODES, key=key)
    hits, singles = key(best)
    return dict(best=best, hits=hits, singles=singles, train=hits < 18 or singles < 3)


def systems(choice):
    variants = {k: ("base", k) for k in MODES}
    if choice:
        variants.update(previous=("sft-long", "basic"), large=("large", "examples"))
        if choice["train"]:
            variants.update(
                {f"planner-{i}": (f"planner-{i}", "plan") for i in (207, 901)}
            )
    return variants


def model_for(name):
    if not name.startswith("planner-"):
        return load(name)
    from peft import PeftModel

    path = WORK / name / "adapter"
    if (
        digest(path / "adapter_model.safetensors")
        != read(OUT / (name + ".json"))["sha"]
    ):
        raise ValueError("weights differ")
    return PeftModel.from_pretrained(load("base"), str(path)).eval()


@torch.inference_mode()
def batch(model, tok, queries, mode):
    rendered = [
        tok.apply_chat_template(
            prompt(q, mode), tokenize=False, add_generation_prompt=True
        )
        for q in queries
    ]
    x = tok(rendered, return_tensors="pt", padding=True, add_special_tokens=False).to(
        "cuda"
    )
    cfg = decoding(tok)
    cfg.max_new_tokens = 80
    torch.cuda.synchronize()
    start = time.perf_counter()
    y = model.generate(**x, generation_config=cfg)
    torch.cuda.synchronize()
    duration = time.perf_counter() - start
    predictions = []
    for ids, n in zip(
        y[:, x.input_ids.shape[1] :].tolist(),
        x.attention_mask.sum(1).tolist(),
        strict=True,
    ):
        end = next((i for i, v in enumerate(ids) if v in cfg.eos_token_id), None)
        predictions.append(
            dict(
                output=tok.decode(ids[:end], skip_special_tokens=False),
                tokens=len(ids) if end is None else end + 1,
                capped=end is None,
                input_tokens=n,
            )
        )
    return predictions, duration


def evaluate(model, tok, rows, mode):
    batch(model, tok, [r["query"] for r in dev()[:8]], mode)
    torch.cuda.reset_peak_memory_stats()
    predictions = []
    times = []
    for i in range(0, len(rows), 8):
        p, d = batch(model, tok, [r["query"] for r in rows[i : i + 8]], mode)
        predictions.extend(p)
        times.append(d)
    return dict(
        mode=mode,
        batch=8,
        cap=80,
        seconds=times,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        prompts=fingerprint([prompt(r["query"], mode) for r in rows]),
        rows=[
            dict(
                id=r["id"],
                family=r["family"],
                group=r["group"],
                score=score(p["output"], r["gold"]),
                **p,
            )
            for p, r in zip(predictions, rows, strict=True)
        ],
    )


def main(stage):
    check_files(False)
    if stage == "dev":
        choice = None
        rows = dev()
    elif stage == "final":
        from .freeze import verify

        verify()
        choice = read(OUT / "choice.json")
        rows = read(REF / "final.json")
    else:
        raise ValueError(stage)
    tok = tokenizer()
    data = {}
    for key, (name, mode) in systems(choice).items():
        path = OUT / stage / (key + ".json")
        if path.exists():
            prior = read(path)
            if (
                prior["model"] != name
                or prior["mode"] != mode
                or [r["id"] for r in prior["rows"]] != [r["id"] for r in rows]
                or prior["prompts"]
                != fingerprint([prompt(r["query"], mode) for r in rows])
            ):
                raise ValueError("stale result")
            data[key] = prior
            continue
        gc.collect()
        torch.cuda.empty_cache()
        set_seed(207)
        model = model_for(name)
        result = dict(model=name, **evaluate(model, tok, rows, mode))
        record(path, result)
        data[key] = result
        print(
            stage,
            key,
            sum(x["score"]["exact"] for x in result["rows"]),
            sum(result["seconds"]),
            flush=True,
        )
        del model
    if stage == "dev":
        record(OUT / "choice.json", choose(data))
        print(choose(data))


if __name__ == "__main__":
    main(sys.argv[1])
