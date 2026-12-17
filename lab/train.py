"""Single-GPU completion-only supervised fine-tuning. Never loads the test rows."""

import argparse
import json
import time

from .common import C, DATA, OUT, RUN, digest, rows, save, tokenizer
from .data import encode
from .model import base

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import Trainer, set_seed
from trl import SFTConfig, SFTTrainer


def suffix_inputs(inputs):
    """Keep one preceding logit for the causal shift and every supervised position."""
    labels = inputs["labels"]
    first = int((labels != -100).any(dim=0).nonzero()[0].item())
    start = max(first - 1, 0)
    return dict(
        inputs,
        labels=labels[:, start:].contiguous(),
        logits_to_keep=labels.shape[1] - start,
    )


class CompletionTrainer(SFTTrainer):
    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        # TRL's optional full-prompt entropy metric would require all prompt logits.
        return Trainer.compute_loss(
            self,
            model,
            suffix_inputs(inputs),
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )


def train(name):
    for prompt in ("base", "few"):
        baseline = json.loads((OUT / "validation" / f"{prompt}.json").read_text())
        if (
            baseline["split_sha256"] != digest(DATA / "validation.jsonl")
            or baseline["config"] != C
        ):
            raise ValueError(
                "run the validation baselines with this configuration first"
            )
    env = json.loads((OUT / "environment.json").read_text())
    if env["config"] != C or not all(env["kernels"].values()):
        raise ValueError("run preflight with current settings")
    folder = RUN / name
    if (folder / "adapter").exists():
        raise FileExistsError("use fresh LAB_RUNS and LAB_RESULTS directories")
    set_seed(C["seed"])
    tok = tokenizer()
    tok.padding_side = "right"

    def dataset(split):
        return Dataset.from_list([encode(tok, row) for row in rows(split)])

    train_set, validation = dataset("train"), dataset("validation")
    model = base(name)
    model.config.use_cache = False
    peft = LoraConfig(
        task_type="CAUSAL_LM",
        r=C["rank"],
        lora_alpha=C["alpha"],
        target_modules=C["target_modules"],
        lora_dropout=C["dropout"],
        bias="none",
    )
    args = SFTConfig(
        output_dir=str(folder),
        logging_dir=str(folder / "tensorboard"),
        report_to=["tensorboard"],
        per_device_train_batch_size=C["batch_size"],
        per_device_eval_batch_size=C["batch_size"],
        gradient_accumulation_steps=C["gradient_accumulation"],
        num_train_epochs=C["epochs"],
        learning_rate=C["learning_rate"],
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        optim="adamw_torch",
        max_length=C["sequence_length"],
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=C["seed"],
        data_seed=C["seed"],
        logging_steps=4,
        logging_first_step=True,
        save_strategy="epoch",
        eval_strategy="epoch",
        save_total_limit=3,
        prediction_loss_only=True,
        disable_tqdm=True,
        completion_only_loss=True,
        dataset_kwargs={"skip_prepare_dataset": True},
        dataloader_num_workers=0,
    )
    trainer = CompletionTrainer(
        model=model,
        args=args,
        processing_class=tok,
        peft_config=peft,
        train_dataset=train_set,
        eval_dataset=validation,
    )
    trainable, total = trainer.model.get_nb_trainable_parameters()
    if not trainable or any(
        "lora_" not in n for n, p in trainer.model.named_parameters() if p.requires_grad
    ):
        raise RuntimeError("unexpected trainable weights")
    sample = train_set[0]
    batch = trainer.data_collator([sample])
    if (batch["labels"][0] != -100).tolist() != list(
        map(bool, sample["completion_mask"])
    ):
        raise RuntimeError("incorrect loss mask")
    print(f"{name}: {trainable} trainable of {total}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = trainer.train()
    torch.cuda.synchronize()
    wall = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**20
    adapter = folder / "adapter"
    trainer.model.save_pretrained(str(adapter), save_embedding_layers=False)
    save(
        OUT / f"{name}-train.json",
        dict(
            method=name,
            config=C,
            trainable=trainable,
            total=total,
            wall_seconds=wall,
            peak_mib=peak,
            metrics=result.metrics,
            history=trainer.state.log_history,
            adapter_sha256=digest(adapter / "adapter_model.safetensors"),
            adapter_config=json.loads((adapter / "adapter_config.json").read_text()),
            dataset_sha256=digest(OUT / "dataset.json"),
        ),
    )
    print(f"{name}: finished in {wall:.1f}s, peak {peak:.1f} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["lora", "qlora"])
    train(parser.parse_args().method)
