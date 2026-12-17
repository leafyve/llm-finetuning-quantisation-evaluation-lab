"""Profile dispatch counts on the same development microbatch. Never time with profiler enabled."""

import gc

import torch
from torch.profiler import ProfilerActivity, profile

from lab.common import save, tokenizer
from lab.model import base

from .cases import dev
from .inference import timed
from .paths import ROOT as OUT
from .run import inputs


def main():
    tok = tokenizer()
    data = {}
    for kind in ("base", "int8", "nf4"):
        gc.collect()
        torch.cuda.empty_cache()
        model = base(kind).eval()
        x = inputs(tok, dev()[:4], "basic")
        timed(model, tok, x)
        with profile(activities=[ProfilerActivity.CPU], record_shapes=False) as prof:
            timed(model, tok, x)
        data[kind] = {evt.key: evt.count for evt in prof.key_averages()}
        print(
            kind,
            {
                k: v
                for k, v in data[kind].items()
                if any(
                    s in k.lower()
                    for s in [
                        "bitsandbytes",
                        "quant",
                        "aten::mm",
                        "aten::_to_copy",
                        "aten::linear",
                        "aten::_local_scalar",
                    ]
                )
            },
        )
        del model
    save(OUT / "dispatch.json", data)


if __name__ == "__main__":
    main()
