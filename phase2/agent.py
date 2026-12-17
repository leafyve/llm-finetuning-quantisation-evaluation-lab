"""Local specialist behind the companion engine's act interface."""

import gc
import json
import os
import statistics
import subprocess
from pathlib import Path

from lab.common import digest, save
from lab.metrics import parse, valid

from .agent_cases import tasks
from .cases import dev


def action(text):
    obj = parse(text)
    return obj if valid(obj) else None


def complete(result, expected):
    ans = result["answer"]
    facts = [
        e for obs in result.get("obs", []) if not obs["error"] for e in obs["evidence"]
    ]
    return (
        ans["status"] == "ok"
        and sorted(ans["values"]) == sorted(expected)
        and sorted(e["value"] for e in facts) == sorted(expected)
        and sorted(e["id"] for e in facts) == sorted(ans["citations"])
        and len(ans["citations"]) > 0
        and result["reason"] is None
    )


def transact(proc, query, router):
    def send(o):
        proc.stdin.write(json.dumps(o) + "\n")
        proc.stdin.flush()

    send(query)
    prediction = None
    while True:
        event = json.loads(proc.stdout.readline())
        if "result" in event:
            if prediction is None:
                raise ValueError("router was not invoked")
            return prediction, event["result"]
        if event["request"] != query or prediction is not None:
            raise ValueError("unexpected turn")
        prediction = router(query)
        send(
            dict(
                action=action(prediction["output"]),
                prompt=prediction["prompt"],
                tokens=prediction["tokens"],
            )
        )


def launch(root):
    py = os.getenv(
        "AGENT_PYTHON",
        str(
            root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        ),
    )
    proc = subprocess.Popen(
        [py, "-B", "-u", str(Path(__file__).with_name("bridge.py").resolve())],
        cwd=root,
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    if not json.loads(proc.stdout.readline())["ready"]:
        raise RuntimeError("engine not ready")
    return proc


def evaluate(root, name, mode, tok):
    import torch

    from .run import load, predict
    from .score import score

    gc.collect()
    torch.cuda.empty_cache()
    model = load(name)
    predict(model, tok, dev()[:1], mode)
    torch.cuda.reset_peak_memory_stats()

    def route(query):
        # Placeholder annotation only for the shared decoding helper. Never use labels to choose actions.
        r = dict(query=query, extra="", id="", family="", category="", answers=[{}])
        return predict(model, tok, [r], mode)[0][0]

    proc = launch(root)
    records = []
    try:
        for row in tasks():
            p, result = transact(proc, row["query"], route)
            records.append(
                dict(
                    id=row["id"],
                    family=row["family"],
                    output=p["output"],
                    score=score(p["output"], row),
                    completion=complete(result, row["expected"]),
                    **result,
                )
            )
    finally:
        proc.stdin.close()
        proc.wait(timeout=20)
    return dict(
        model=name,
        mode=mode,
        records=records,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        median_ms=statistics.median(r["latency_ms"] for r in records),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    from lab.common import tokenizer

    from .freeze import verify
    from .paths import ROOT as OUT

    verify()
    root = Path(os.getenv("AGENT_ROOT", "../agentic-ai-evaluation-engine")).resolve()
    hashes = {
        p.name: digest(p)
        for p in (root / "agentlab").glob("*")
        if p.suffix in (".py", ".json")
    }
    choice = json.loads((OUT / "choice.json").read_text())
    tok = tokenizer()
    for label, name, mode in [
        ("original", "base", "literal"),
        ("guided", "base", "guided"),
        ("few", "base", choice["prompt"]),
        ("lora", "lora", "literal"),
        ("qlora", "qlora", "literal"),
    ] + [(n, n, "basic") for n in choice["final"][:1]]:
        path = OUT / "agent" / (label + ".json")
        if path.exists():
            if args.resume:
                continue
            raise FileExistsError(path)
        data = evaluate(root, name, mode, tok)
        save(path, dict(engine_hashes=hashes, **data))
        print(
            label,
            sum(r["completion"] for r in data["records"]),
            data["median_ms"],
            flush=True,
        )
