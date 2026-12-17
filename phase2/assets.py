import argparse
import hashlib
import subprocess
from pathlib import Path

BF = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda/"
LARGE = "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/"
CACHE = Path("runs/phase2")
BIG = CACHE / "1.5B"
FILES = {
    "BFCL_v3_multiple.json": "aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a",
    "possible_answer/BFCL_v3_multiple.json": "244e00ce9395df948bcafc7bee64e8f9c87ef70887587d83cae45b13699f3047",
}


def fetch(url, path, sha=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    if not path.exists():
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", "-o", str(tmp), url], check=True
        )
    with (path if path.exists() else tmp).open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if sha and actual != sha:
        raise ValueError((path, actual))
    if not path.exists():
        tmp.replace(path)
    print(path, actual, flush=True)
    return actual


def public():
    for name, sha in FILES.items():
        fetch(BF + name, CACHE / name.replace("/", "_"), sha)


def large():
    import json

    manifest = json.loads(Path("configs/model.sha256.json").read_text())
    manifest.update(
        {
            "config.json": "98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670",
            "model.safetensors": "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
        }
    )
    for name, sha in manifest.items():
        fetch(LARGE + name, BIG / name, sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--large", action="store_true")
    if parser.parse_args().large:
        large()
    public()
