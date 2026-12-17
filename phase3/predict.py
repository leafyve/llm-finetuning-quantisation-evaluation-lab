"""Inspect a single request locally. Proposed actions are never dispatched here."""

import argparse
import json

from lab.common import tokenizer
from lab.metrics import parse
from lab.preflight import check_files

from .run import batch, model_for
from .scoring import schema


def main():
    p = argparse.ArgumentParser()
    p.add_argument("request")
    p.add_argument(
        "--model", choices=["base", "planner-207", "planner-901"], default="planner-207"
    )
    p.add_argument("--prompt", choices=["plan", "examples"], default="plan")
    args = p.parse_args()
    check_files(False)
    results, seconds = batch(
        model_for(args.model), tokenizer(), [args.request], args.prompt
    )
    item = results[0]
    print(
        json.dumps(
            dict(
                model=args.model,
                mode=args.prompt,
                seconds=seconds,
                schema_valid=schema(parse(item["output"])),
                **item,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
