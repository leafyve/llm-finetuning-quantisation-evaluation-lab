"""Replay unmodified model plans against the sibling engine's read-only Toolbox."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

from lab.common import digest
from lab.metrics import parse, valid

from .io import OUT, REF, read, record
from .scoring import schema, steps

ALLOWED = ["date", "math", "search", "compare"]


def bind(call, observations):
    args = {}
    for key, value in call["args"].items():
        if isinstance(value, str) and value.startswith("$"):
            if value not in [f"${j + 1}" for j in range(len(observations))]:
                return None
            ev = observations[int(value[1:]) - 1]["evidence"]
            if (
                len(ev) != 1
                or not ev[0]["value"].isascii()
                or not ev[0]["value"].isdecimal()
            ):
                return None
            value = int(ev[0]["value"])
        args[key] = value
    result = dict(tool=call["tool"], args=args)
    return result if valid(result) else None


async def execute(plan, invoke):
    if not schema(plan):
        return dict(error="schema", trace=[])
    trace = []
    for step in steps(plan):
        call = bind(step, trace)
        if not call:
            return dict(error="binding", trace=trace)
        error, evidence = await invoke(call)
        trace.append(dict(call=call, evidence=evidence))
        if error or not evidence:
            return dict(error=error or "empty", trace=trace)
    return dict(error=None, trace=trace)


async def worker():
    from agentlab.contracts import Call
    from agentlab.tools import Toolbox

    tools = Toolbox()

    async def invoke(call):
        result = await tools.execute(Call.model_validate(call), ALLOWED, 5)
        return result.error, [dict(id=f.id, value=f.value) for f in result.evidence]

    plans = json.load(sys.stdin)
    print(json.dumps([await execute(p, invoke) for p in plans]))


def main():
    from .freeze import verify

    verify()
    rows = read(REF / "final.json")
    root = Path(os.getenv("AGENT_ROOT", "../agentic-ai-evaluation-engine")).resolve()
    py = os.getenv(
        "AGENT_PYTHON",
        str(
            root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        ),
    )
    env = dict(os.environ, PYTHONPATH=str(root))
    hashes = {
        k: digest(root / "agentlab" / k)
        for k in ("tools.py", "contracts.py", "fixtures.json", "bm25.py")
    }
    plans = {"oracle": [r["gold"] for r in rows]}
    for path in sorted((OUT / "final").glob("*.json")):
        data = read(path)["rows"]
        if [p["id"] for p in data] != [r["id"] for r in rows]:
            raise ValueError("input mismatch")
        plans[path.stem] = [parse(p["output"]) for p in data]
    if len(plans) < 2:
        raise ValueError("no predictions")
    # No gold data, task metadata or expected observations accompany model plans.
    for label, seq in plans.items():
        out = subprocess.run(
            [py, "-B", "-m", "phase3.execute", "worker"],
            env=env,
            input=json.dumps(seq),
            text=True,
            capture_output=True,
        )
        if out.returncode:
            raise RuntimeError(out.stderr)
        results = json.loads(out.stdout)
        if label == "oracle" and any(x["error"] for x in results):
            raise ValueError("unexecutable gold plan")
        record(
            OUT / "execution" / (label + ".json"),
            dict(
                engine=hashes,
                plans=digest(
                    REF / "final.json"
                    if label == "oracle"
                    else OUT / "final" / (label + ".json")
                ),
                rows=[
                    dict(id=r["id"], **x) for r, x in zip(rows, results, strict=True)
                ],
            ),
        )
        print(label, len(results), "replayed", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["worker"]:
        asyncio.run(worker())
    else:
        main()
