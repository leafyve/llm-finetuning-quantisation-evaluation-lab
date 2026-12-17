"""Exploratory intervention on retired Phase 2 requests only."""

import gc

import torch
from transformers import set_seed

from lab.common import tokenizer
from lab.model import decoding
from lab.preflight import check_files
from phase2.cases import synthetic
from phase2.score import score

from .io import OUT, read, record
from .run import model_for, prompt

PREFIX = '{"calls":['
ALIGNED = '{"calls":[{"'
VARIANTS = {
    "legacy": ("base", "legacy"),
    "clean": ("base", "clean"),
    "previous": ("sft-long", "basic"),
    "examples": ("base", "examples"),
    "large": ("large", "examples"),
    "planner-207": ("planner-207", "plan"),
    "planner-901": ("planner-901", "plan"),
}


@torch.inference_mode()
def probe(m, tok, mode, rows, aligned=False):
    prompts = [
        tok.apply_chat_template(
            prompt(r["query"], mode), tokenize=False, add_generation_prompt=True
        )
        for r in rows
    ]

    def inputs(s):
        return tok(
            [p + s for p in prompts],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to("cuda")

    ids = [tok.encode(w, add_special_tokens=False) for w in ["calls", "tool"]]
    if any(len(v) != 1 for v in ids):
        raise ValueError("unexpected tokenization")
    x = inputs('{"')
    logits = m(**x, logits_to_keep=1, use_cache=False).logits[:, -1, :].float()
    margin = (logits[:, ids[0][0]] - logits[:, ids[1][0]]).tolist()
    results = [
        dict(id=r["id"], calls_minus_tool=z) for r, z in zip(rows, margin, strict=True)
    ]
    conditions = (
        [("aligned", ALIGNED)] if aligned else [("free", ""), ("prefix", PREFIX)]
    )
    for label, s in conditions:
        x = inputs(s)
        cfg = decoding(tok)
        cfg.max_new_tokens = 80 - len(tok.encode(s, add_special_tokens=False))
        y = m.generate(**x, generation_config=cfg)
        for r, out, ids in zip(
            rows, results, y[:, x.input_ids.shape[1] :].tolist(), strict=True
        ):
            stop = next((i for i, v in enumerate(ids) if v in cfg.eos_token_id), None)
            text = s + tok.decode(ids[:stop], skip_special_tokens=False)
            out[label] = dict(output=text, capped=stop is None, score=score(text, r))
    return results


def main(aligned):
    check_files(False)
    tok = tokenizer()
    rows = [r for r in synthetic() if r["category"] == "composition"]
    from lab.data import canonical

    prefix = ALIGNED if aligned else PREFIX
    if aligned:
        start = tok.encode(prefix, add_special_tokens=False)
        if not all(
            tok.encode(canonical(r["answers"][0]), add_special_tokens=False)[
                : len(start)
            ]
            == start
            for r in rows
        ):
            raise ValueError("probe prefix is not token aligned")
    for key, (name, mode) in VARIANTS.items():
        path = OUT / ("aligned" if aligned else "probe") / (key + ".json")
        if path.exists():
            continue
        gc.collect()
        torch.cuda.empty_cache()
        set_seed(207)
        model = model_for(name)
        data = probe(model, tok, mode, rows, aligned)
        record(path, dict(model=name, mode=mode, prefix=prefix, rows=data))
        print(
            key,
            [
                sum(r[c]["score"]["exact"] for r in data)
                for c in (("aligned",) if aligned else ("free", "prefix"))
            ],
            flush=True,
        )
        del model


def section():
    import statistics

    rows = [r for r in synthetic() if r["category"] == "composition"]
    lines = []
    for key, (name, mode) in VARIANTS.items():
        path = OUT / "probe" / (key + ".json")
        result = read(path)
        if (result["model"], result["mode"], result["prefix"]) != (name, mode, PREFIX):
            raise ValueError(path)
        data = result["rows"]
        aligned = read(OUT / "aligned" / (key + ".json"))
        if (aligned["model"], aligned["mode"], aligned["prefix"]) != (
            name,
            mode,
            ALIGNED,
        ):
            raise ValueError("aligned probe mismatch")
        for a, b in zip(data, aligned["rows"], strict=True):
            if a["id"] != b["id"]:
                raise ValueError("probe alignment")
            a["aligned"] = b["aligned"]
        for x, r in zip(data, rows, strict=True):
            for c in ("free", "prefix", "aligned"):
                if x["id"] != r["id"] or x[c]["score"] != score(x[c]["output"], r):
                    raise ValueError("probe mismatch")
        margin = statistics.median(x["calls_minus_tool"] for x in data)
        lines.append(
            [
                key,
                round(margin, 3),
                *[
                    sum(x[c]["score"][metric] for x in data)
                    for c in ("free", "prefix", "aligned")
                    for metric in ("tool", "exact")
                ],
            ]
        )
    return lines


if __name__ == "__main__":
    main(False)
    main(True)
