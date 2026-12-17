"""Independent LoRA exports. Only fit and development prompts enter training."""

import gc
import time

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import set_seed
from trl import SFTConfig

from lab.common import digest, tokenizer
from lab.data import canonical
from lab.model import base
from lab.preflight import check_files
from lab.train import CompletionTrainer
from phase2.freeze import fingerprint

from .data import MODES, dev, messages, training
from .io import OUT, REF, WORK, read, record
from .run import choose, evaluate


def encode(tok, r):
    msgs = messages(r["query"], "plan")
    prefix = tok.apply_chat_template(msgs, add_generation_prompt=True)
    ids = tok.apply_chat_template(
        msgs + [dict(role="assistant", content=canonical(r["gold"]))]
    )
    if (
        ids[: len(prefix)] != prefix
        or tok.eos_token_id not in ids[len(prefix) :]
        or len(ids) > 320
    ):
        raise ValueError("invalid supervision")
    return dict(
        input_ids=ids,
        completion_mask=[0] * len(prefix) + [1] * (len(ids) - len(prefix)),
    )


def fit(seed):
    label = f"planner-{seed}"
    folder = WORK / label
    path = OUT / (label + ".json")
    if path.exists():
        if digest(folder / "adapter/adapter_model.safetensors") != read(path)["sha"]:
            raise ValueError("bad export")
        return
    folder.mkdir(parents=True, exist_ok=False)
    gc.collect()
    torch.cuda.empty_cache()
    set_seed(seed)
    tok = tokenizer()
    tok.padding_side = "right"
    train, val = [
        Dataset.from_list([encode(tok, r) for r in rows])
        for rows in (training(), dev())
    ]
    model = base("base")
    model.config.use_cache = False
    lora = dict(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    settings = dict(
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=2,
        learning_rate=0.0004,
        lr_scheduler_type="constant",
        optim="adamw_torch",
        num_train_epochs=3,
        max_length=320,
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=seed,
        data_seed=seed,
        logging_steps=4,
        logging_first_step=True,
        save_strategy="epoch",
        eval_strategy="epoch",
        prediction_loss_only=True,
        disable_tqdm=True,
        completion_only_loss=True,
        dataset_kwargs={"skip_prepare_dataset": True},
        dataloader_num_workers=0,
        report_to=["tensorboard"],
    )
    args = SFTConfig(
        output_dir=str(folder), logging_dir=str(folder / "events"), **settings
    )
    trainer = CompletionTrainer(
        model=model,
        args=args,
        processing_class=tok,
        peft_config=LoraConfig(**lora),
        train_dataset=train,
        eval_dataset=val,
    )
    count, total = trainer.model.get_nb_trainable_parameters()
    if count != 540672 or any(
        p.requires_grad and "lora_" not in k
        for k, p in trainer.model.named_parameters()
    ):
        raise ValueError("unexpected parameters")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = trainer.train()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**20
    trainer.model.save_pretrained(str(folder / "adapter"), save_embedding_layers=False)
    tok.padding_side = "left"
    trainer.model.config.use_cache = True
    trainer.model.gradient_checkpointing_disable()
    trainer.model.eval()
    validation = evaluate(trainer.model, tok, dev(), "plan")
    record(
        path,
        dict(
            seed=seed,
            config=settings,
            lora=lora,
            trainable=count,
            total=total,
            train_loss=result.training_loss,
            history=trainer.state.log_history,
            seconds=seconds,
            peak_mib=peak,
            validation=validation,
            sha=digest(folder / "adapter/adapter_model.safetensors"),
        ),
    )
    print(
        label,
        seconds,
        peak,
        sum(r["score"]["exact"] for r in validation["rows"]),
        flush=True,
    )


if __name__ == "__main__":
    check_files(False)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("requires BF16")
    for k, rows in [("train", training()), ("dev", dev())]:
        if fingerprint(rows) != read(REF / "design.json")["hashes"][k]:
            raise ValueError(k)
    decision = choose({m: read(OUT / "dev" / (m + ".json")) for m in MODES})
    if decision != read(OUT / "choice.json"):
        raise ValueError("selection changed")
    if decision["train"]:
        for seed in (207, 901):
            fit(seed)
    else:
        print("Prompt passed the development gate.")
