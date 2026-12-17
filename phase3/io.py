import json
import os
import re
from pathlib import Path

from lab.common import save

REF = Path("phase3/evidence")
name = os.getenv("PHASE3_RUN", "reference")
if not re.fullmatch("[a-zA-Z0-9_-]+", name):
    raise ValueError("unsafe run name")
WORK = Path("runs/phase3") / name
OUT = REF if name == "reference" else WORK / "evidence"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def record(path, obj):
    if path.exists():
        if read(path) != obj:
            raise FileExistsError(path)
        return
    save(path, obj)
