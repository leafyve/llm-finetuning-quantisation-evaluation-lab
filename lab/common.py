import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
C = json.loads(Path(os.getenv("LAB_CONFIG", "configs/experiment.json")).read_text())
OUT = Path(os.getenv("LAB_RESULTS", "results"))
RUN = Path(os.getenv("LAB_RUNS", "runs"))
DATA = Path(os.getenv("LAB_DATA", "data"))


def save(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(split):
    path = DATA / f"{split}.jsonl"
    manifest = json.loads((OUT / "dataset.json").read_text())
    if manifest["sha256"][split] != digest(path) or manifest["seed"] != C["seed"]:
        raise ValueError("dataset changed")
    return [json.loads(line) for line in path.read_text().splitlines()]


def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        "model", padding_side="left", local_files_only=True
    )
