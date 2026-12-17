from .common import C, RUN

import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, GenerationConfig


def base(kind):
    dtype = {"fp32": torch.float32, "fp16": torch.float16}.get(kind, torch.bfloat16)
    quant = None
    if kind in ("nf4", "qlora"):
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
    elif kind == "int8":
        quant = BitsAndBytesConfig(load_in_8bit=True)
    return AutoModelForCausalLM.from_pretrained(
        "model",
        local_files_only=True,
        dtype=dtype,
        device_map={"": 0},
        quantization_config=quant,
        attn_implementation="sdpa",
    )


def inference(kind):
    model = base(kind)
    if kind in ("lora", "qlora", "merged"):
        from peft import PeftModel

        name = "lora" if kind == "merged" else kind
        model = PeftModel.from_pretrained(model, str(RUN / name / "adapter"))
        if kind == "merged":
            model = model.merge_and_unload(safe_merge=True)
    return model.eval()


def decoding(tok):
    return GenerationConfig(
        max_new_tokens=C["max_new_tokens"],
        do_sample=False,
        use_cache=True,
        pad_token_id=tok.pad_token_id,
        eos_token_id=[tok.eos_token_id, tok.pad_token_id],
    )
