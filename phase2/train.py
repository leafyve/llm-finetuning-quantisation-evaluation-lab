"""One-change-at-a-time SFT study on a development-only selection rule."""

import gc
import json
import time
from collections import defaultdict

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import set_seed
from trl import SFTConfig

from lab.common import digest, save, tokenizer
from lab.data import canonical
from lab.model import base
from lab.train import CompletionTrainer

from .cases import chat, dev, training
from .paths import ROOT as OUT
from .paths import WORK as CACHE
from .run import measure

BASE = dict(
    rank=8,
    alpha=16,
    modules=["q_proj", "v_proj"],
    lr=0.0004,
    epochs=1,
    diverse=True,
    noise=False,
    seed=207,
    batch=4,
    accumulation=2,
    limit=320,
)
TRIALS = {
    "reference": {},
    "narrow": {"diverse": False},
    "corrupt": {"noise": True},
    "rank": {"rank": 4},
    "alpha": {"alpha": 8},
    "modules": {"modules": ["q_proj", "k_proj", "v_proj", "o_proj"]},
    "rate": {"lr": 0.00015},
    "long": {"epochs": 2},
}


def encode(tok, r):
    msgs = chat(r, "basic")
    start = tok.apply_chat_template(msgs, add_generation_prompt=True)
    all_ids = tok.apply_chat_template(
        msgs + [dict(role="assistant", content=canonical(r["answers"][0]))]
    )
    if (
        all_ids[: len(start)] != start
        or len(all_ids) > BASE["limit"]
        or tok.eos_token_id not in all_ids[len(start) :]
    ):
        raise ValueError("bad supervision boundary")
    return dict(
        input_ids=all_ids,
        completion_mask=[0] * len(start) + [1] * (len(all_ids) - len(start)),
    )


def train(name, c):
    label = "sft-" + name
    path = OUT / "study" / (label + ".json")
    folder = CACHE / label
    if path.exists():
        r = json.loads(path.read_text())
        if r["config"] != c or r["sha"] != digest(
            folder / "adapter/adapter_model.safetensors"
        ):
            raise ValueError("stale trial")
        return r
    gc.collect()
    torch.cuda.empty_cache()
    set_seed(c["seed"])
    tok = tokenizer()
    tok.padding_side = "right"

    def ds(cases):
        return Dataset.from_list([encode(tok, r) for r in cases])

    data = ds(training(c["diverse"], c["noise"]))
    val = ds(dev())
    model = base("base")
    model.config.use_cache = False
    peft = LoraConfig(
        task_type="CAUSAL_LM",
        r=c["rank"],
        lora_alpha=c["alpha"],
        target_modules=c["modules"],
        lora_dropout=0.05,
        bias="none",
    )
    args = SFTConfig(
        output_dir=str(folder),
        logging_dir=str(folder / "events"),
        report_to=["tensorboard"],
        per_device_train_batch_size=c["batch"],
        per_device_eval_batch_size=c["batch"],
        gradient_accumulation_steps=c["accumulation"],
        num_train_epochs=c["epochs"],
        learning_rate=c["lr"],
        lr_scheduler_type="constant",
        optim="adamw_torch",
        max_length=c["limit"],
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=c["seed"],
        data_seed=c["seed"],
        logging_steps=3,
        logging_first_step=True,
        save_strategy="epoch",
        eval_strategy="epoch",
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
        train_dataset=data,
        eval_dataset=val,
    )
    trainable, total = trainer.model.get_nb_trainable_parameters()
    if any(
        "lora_" not in n for n, p in trainer.model.named_parameters() if p.requires_grad
    ):
        raise ValueError("unexpected trainable")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = trainer.train()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**20
    trainer.model.save_pretrained(str(folder / "adapter"), save_embedding_layers=False)
    history = trainer.state.log_history
    loss = [x["eval_loss"] for x in history if "eval_loss" in x][-1]
    tok.padding_side = "left"
    trainer.model.config.use_cache = True
    trainer.model.gradient_checkpointing_disable()
    trainer.model.eval()
    evaluation = measure(trainer.model, tok, dev(), "basic")
    record = dict(
        config=c,
        trainable=trainable,
        total=total,
        sha=digest(folder / "adapter/adapter_model.safetensors"),
        history=history,
        val_loss=loss,
        train_loss=result.training_loss,
        seconds=elapsed,
        peak_mib=peak,
        validation=evaluation,
    )
    save(path, record)
    print(label, elapsed, loss, evaluation["metrics"]["exact"], flush=True)
    return record


def select():
    prompts = {
        name: json.loads((OUT / "dev" / (name + ".json")).read_text())
        for name in ("original", "guided", "few")
    }
    best = max(
        prompts.values(), key=lambda r: (r["metrics"]["exact"], r["metrics"]["valid"])
    )
    groups = defaultdict(list)
    for r in best["records"]:
        groups[r["family"]].append(r["score"]["exact"])
    decision = dict(prompt=best["mode"], final=[])
    if best["metrics"]["exact"] < 0.9 or min(map(sum, groups.values())) < 2:
        runs = {k: train(k, BASE | diff) for k, diff in TRIALS.items()}

        def order(k):
            r = runs[k]
            return (-r["validation"]["metrics"]["exact"], r["val_loss"], r["trainable"])

        winner = min((k for k in runs if not runs[k]["config"]["noise"]), key=order)
        train("repeat", runs[winner]["config"] | {"seed": 901})
        decision.update(winner=winner, final=["sft-" + winner, "sft-repeat"])
    path = OUT / "choice.json"
    if path.exists() and json.loads(path.read_text()) != decision:
        raise ValueError("selection changed")
    save(path, decision)
    print(decision)


if __name__ == "__main__":
    select()
