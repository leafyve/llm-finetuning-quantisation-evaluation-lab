"""Keep manual replays separate from the checked-in historical evidence."""

import os
import re
from pathlib import Path

from .assets import CACHE

REFERENCE = Path("phase2/evidence")
name = os.getenv("PHASE2_RUN")
if name and not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
    raise ValueError("PHASE2_RUN must be a short run name")
WORK = CACHE / "replays" / name if name else CACHE
ROOT = WORK / "evidence" if name else REFERENCE
