"""Run inside the companion environment. No answers, task IDs or labels enter inference."""

import asyncio
import json
import sys
from pathlib import Path


def send(**message):
    print(json.dumps(message), flush=True)


class RoutingProvider:
    backend = "specialist"
    model = "phase2"

    async def generate(self, ctx, cap):
        from agentlab.providers import ProviderError, Reply

        if ctx["phase"] == "final":
            facts = [e for obs in ctx["observations"] for e in obs["evidence"]]
            return Reply(
                dict(
                    status="ok" if facts else "abstain",
                    values=[f["value"] for f in facts],
                    citations=[f["id"] for f in facts],
                ),
                0,
                0,
            )
        if ctx["phase"] != "act" or ctx["observations"]:
            raise ProviderError()
        send(request=ctx["task"], cap=cap)
        result = json.loads(input())
        if result["action"] is None:
            raise ProviderError()
        return Reply({"calls": [result["action"]]}, result["prompt"], result["tokens"])


async def main():
    sys.path.insert(0, str(Path.cwd()))
    from agentlab.contracts import Limits, Settings
    from agentlab.engine import open_engine

    cfg = Settings(
        architecture="single",
        memory=False,
        planning=False,
        allowed=["math", "compare", "search", "date"],
        limits=Limits(
            calls=1, retries=0, attempt_seconds=60, seconds=90, output_tokens=80
        ),
    )
    async with open_engine(":memory:", RoutingProvider(), settings=cfg) as engine:
        send(ready=True)
        for i, line in enumerate(sys.stdin):
            task = json.loads(line)
            result = await engine.turn("case" + str(i), task)
            send(
                result={
                    k: result[k]
                    for k in ("answer", "reason", "obs", "trace", "latency_ms", "usage")
                }
            )


if __name__ == "__main__":
    asyncio.run(main())
