"""Download pinned public blobs and check hardware and installed kernels."""

import argparse
import importlib.metadata as md
import json
import platform
import subprocess
import sys
from pathlib import Path
from urllib.request import urlretrieve

from .common import C, OUT, digest, save

PIN = ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775")


def check_files(fetch):
    folder = Path("model")
    folder.mkdir(exist_ok=True)
    if (C["model"], C["revision"]) != PIN:
        raise ValueError("review licence and hashes before changing model")
    files = json.loads(Path("configs/model.sha256.json").read_text())
    for name, expected in files.items():
        path = folder / name
        if fetch and not path.exists():
            url = f"https://huggingface.co/{C['model']}/resolve/{C['revision']}/{name}"
            temp = path.with_suffix(".tmp")
            urlretrieve(url, temp)
            if digest(temp) != expected:
                raise RuntimeError(f"unexpected download hash for {name}")
            temp.replace(path)
        elif digest(path) != expected:
            raise RuntimeError(f"unexpected local hash for {name}")
    if "Apache License" not in (folder / "LICENSE").read_text():
        raise RuntimeError("check pinned model licence")
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    hashes = check_files(parser.parse_args().fetch)
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    import torch
    import psutil
    import bitsandbytes as bnb
    from trl import SFTTrainer, SFTConfig  # noqa: F401
    from peft import LoraConfig  # noqa: F401
    from datasets import Dataset  # noqa: F401
    from accelerate import Accelerator  # noqa: F401

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("this training profile needs BF16-capable CUDA")
    free, total = torch.cuda.mem_get_info()
    checks = {}
    for kind, layer in [
        (
            "nf4",
            bnb.nn.Linear4bit(128, 128, quant_type="nf4", compute_dtype=torch.bfloat16),
        ),
        ("int8", bnb.nn.Linear8bitLt(128, 128, has_fp16_weights=False)),
    ]:
        with torch.no_grad():
            out = layer.cuda()(torch.randn(4, 128, device="cuda", dtype=torch.bfloat16))
            checks[kind] = bool(torch.isfinite(out).all())
    if not all(checks.values()):
        raise RuntimeError("quantised kernel preflight failed")
    report = dict(
        python=platform.python_version(),
        platform=platform.platform(),
        cpu=platform.processor(),
        cores=psutil.cpu_count(logical=False),
        threads=psutil.cpu_count(),
        ram_bytes=psutil.virtual_memory().total,
        available_ram_bytes=psutil.virtual_memory().available,
        gpu=torch.cuda.get_device_name(),
        capability=torch.cuda.get_device_capability(),
        cuda=torch.version.cuda,
        total_vram_bytes=total,
        free_vram_bytes=free,
        driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
        ).strip(),
        kernels=checks,
        config=C,
        model_sha256=hashes,
        architecture=json.loads(Path("model/config.json").read_text()),
        versions={
            line.split("==")[0]: md.version(line.split("==")[0])
            for line in Path("requirements.in").read_text().splitlines()
        },
    )
    save(OUT / "environment.json", report)
    print(report)


if __name__ == "__main__":
    main()
