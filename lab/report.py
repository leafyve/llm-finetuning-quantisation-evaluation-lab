"""Recompute scores and render reports from saved generations, without loading any weights."""

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter

from .benchmark import SETTINGS
from .common import C, OUT, digest
from .data import audit, canonical, generate
from .metrics import TOOLS, aggregate, score

METHODS = ("base", "few", "lora", "qlora", "int8", "nf4")
LABEL = dict(
    base="BF16 base",
    few="BF16 four-shot",
    lora="BF16 LoRA",
    qlora="NF4 QLoRA",
    int8="Int8 base",
    nf4="NF4 base",
    fp16="FP16 base",
    fp32="FP32 base",
    merged="Merged LoRA",
)


def read(path):
    return json.loads((OUT / path).read_text(encoding="utf8"))


def check(record, expected):
    rows = record["predictions"]
    repeats = record["repeats"]
    if (
        record["config"] != C
        or len(rows) != len(expected)
        or not rows
        or repeats < 1
        or len(rows) % repeats
        or record["batch_size"] < 1
    ):
        raise ValueError("incorrect configuration or case count")
    cases_per_pass = len(rows) // repeats
    for i, (prediction, case) in enumerate(zip(rows, expected, strict=True)):
        if (
            prediction["repeat"] != i // cases_per_pass
            or not 0 < prediction["tokens"] <= C["max_new_tokens"]
            or (prediction["capped"] and prediction["tokens"] != C["max_new_tokens"])
        ):
            raise ValueError("inconsistent generation metadata")
        if any(prediction[k] != v for k, v in case.items()):
            raise ValueError("unpaired example")
        if score(prediction["output"], case["gold"]) != prediction["scores"]:
            raise ValueError("incorrect prediction score")
    summary = record["summary"]
    scores = aggregate([r["scores"] for r in rows])
    times = record["batch_seconds"]
    tokens = sum(r["tokens"] for r in rows)
    if (
        any(scores[k] != summary[k] for k in scores)
        or tokens != summary["generated_tokens"]
        or any(not math.isfinite(t) or t <= 0 for t in times)
        or summary["capped"] != sum(r["capped"] for r in rows)
        or summary["mean_prompt_tokens"]
        != statistics.mean(r["prompt_tokens"] for r in rows)
        or len(times) != math.ceil(cases_per_pass / record["batch_size"]) * repeats
        or not math.isclose(sum(times), summary["seconds"])
        or not math.isclose(tokens / sum(times), summary["tokens_per_second"])
        or not math.isclose(len(rows) / sum(times), summary["requests_per_second"])
        or not math.isclose(statistics.median(times) * 1000, summary["median_batch_ms"])
    ):
        raise ValueError("incorrect aggregate metrics")


def table(headers, values):
    def line(row):
        return "| " + " | ".join(map(str, row)) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, values)])


def write(name, sections):
    (OUT / name).write_text("\n\n".join(sections) + "\n", encoding="utf8")


def speed(r):
    s = r["summary"]
    return [
        r["batch_size"],
        round(s["mean_prompt_tokens"], 1),
        s["generated_tokens"],
        round(s["median_batch_ms"], 1),
        round(s["tokens_per_second"], 2),
        round(s["requests_per_second"], 2),
        round(s["peak_mib"], 1),
        round(s["load_seconds"], 2),
    ]


PERF = [
    "Batch",
    "Input tok/row",
    "Output tok",
    "Median batch ms",
    "Tok/s",
    "Rows/s",
    "Peak MiB",
    "Load s",
]


def exact_by_tool(record, tool):
    results = [
        p["scores"]["exact"] for p in record["predictions"] if p["gold"]["tool"] == tool
    ]
    return f"{sum(results)}/{len(results)}"


def quality(split):
    groups, _ = audit(generate(C["seed"]))
    split_bytes = "".join(canonical(row) + "\n" for row in groups[split]).encode()
    if hashlib.sha256(split_bytes).hexdigest() != read("dataset.json")["sha256"][split]:
        raise ValueError("regenerated split has a different fingerprint")
    final = split == "test"
    data = {m: read(f"{split}/{m}.json") for m in (METHODS if final else METHODS[:2])}
    for name, record in data.items():
        if (
            record["split"] != split
            or record["split_sha256"] != read("dataset.json")["sha256"][split]
            or record["batch_size"] != C["eval_batch_size"]
            or record["repeats"] != 1
            or record["kind"] != ("base" if name == "few" else name)
            or record["mode"] != ("few" if name == "few" else "base")
        ):
            raise ValueError("suite mismatch")
        check(record, groups[split])
    title = "Held-out comparison" if final else "Pre-training validation baseline"
    sections = [
        f"# {title}",
        f"Same {len(groups[split])} ordered requests for each system. "
        "Every percentage uses all requests except the conditional argument column. "
        "Capped counts outputs without a stop token.",
        table(
            ["Model", "Exact", "Valid", "Tool", "Args", "Args given tool", "Capped"],
            [
                [
                    LABEL[m],
                    *[
                        "n/a" if r["summary"][k] is None else f"{r['summary'][k]:.2%}"
                        for k in ("exact", "valid", "tool", "args", "args_given_tool")
                    ],
                    r["summary"]["capped"],
                ]
                for m, r in data.items()
            ],
        ),
        "## Generation costs",
        table(["Model", *PERF], [[LABEL[m], *speed(r)] for m, r in data.items()]),
        "Median latency is for a whole batch. Output tokens and rates exclude padding. "
        "Peak is allocated CUDA memory, including resident model weights. Load time is separate.",
        "## Exact calls by tool",
        table(
            ["Model", *TOOLS],
            [
                [LABEL[m], *[exact_by_tool(r, t) for t in TOOLS]]
                for m, r in data.items()
            ],
        ),
    ]
    pairs = []
    for ref in ("base", "few"):
        for m, r in data.items():
            if m == ref or m == "base":
                continue
            delta = [
                x["scores"]["exact"] - y["scores"]["exact"]
                for x, y in zip(r["predictions"], data[ref]["predictions"], strict=True)
            ]
            pairs.append(
                [LABEL[m], LABEL[ref], delta.count(1), delta.count(-1), delta.count(0)]
            )
    sections += [
        "## Paired exact-call changes",
        table(["Candidate", "Reference", "Gained", "Lost", "Tied"], pairs),
        "## Error analysis",
        "Errors are grouped by the first failed criterion. "
        "A wrong tool can itself make an output invalid. Each group includes its first observed failure.",
    ]
    for name, record in data.items():
        errors = Counter()
        examples = {}
        for row in record["predictions"]:
            s = row["scores"]
            if s["exact"]:
                continue
            reason = (
                "Wrong or missing tool"
                if not s["tool"]
                else "Schema violation"
                if not s["valid"]
                else "Wrong argument values"
            )
            errors[reason] += 1
            examples.setdefault(
                reason, {k: row[k] for k in ("id", "query", "gold", "output")}
            )
        sections.append(f"### {LABEL[name]}")
        if not errors:
            sections.append("All calls matched.")
        for reason, count in errors.items():
            sections += [
                f"{reason} ({count})",
                "~~~json\n" + json.dumps(examples[reason], indent=2) + "\n~~~",
            ]
    write("comparison.md" if final else "baseline.md", sections)


def curves():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    summary = []
    for name, ax in zip(("lora", "qlora"), axes, strict=True):
        r = read(f"{name}-train.json")
        if r["config"] != C or r["dataset_sha256"] != digest(OUT / "dataset.json"):
            raise ValueError("run settings changed")
        for key, label, color in [
            ("loss", "Training interval", "#21568c"),
            ("eval_loss", "Validation", "#c75322"),
        ]:
            points = [(v["step"], v[key]) for v in r["history"] if key in v]
            if not points or not all(math.isfinite(y) for _, y in points):
                raise ValueError("missing or invalid loss")
            ax.plot(
                *zip(*points),
                label=label,
                color=color,
                marker="o",
                markersize=4,
                linewidth=1.6,
            )
        ax.set_title(LABEL[name], loc="left", fontweight="bold")
        if all(
            v.get(key, 1) > 0 for v in r["history"] for key in ("loss", "eval_loss")
        ):
            ax.set_yscale("log")
        ax.set_xticks([0, *[step for step, _ in points]])
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Optimiser step")
        ax.legend(frameon=False)
        summary.append(
            [
                LABEL[name],
                r["trainable"],
                r["total"],
                round(r["wall_seconds"], 2),
                round(r["peak_mib"], 1),
                ", ".join(f"{v:.5f}" for _, v in points),
            ]
        )
    axes[0].set_ylabel("Completion cross-entropy")
    fig.savefig(OUT / "loss.png", dpi=180)
    plt.close(fig)
    write(
        "training.md",
        [
            "# Training runs",
            table(
                [
                    "Method",
                    "Trainable",
                    "Total",
                    "Wall s",
                    "Peak MiB",
                    "Epoch validation losses",
                ],
                summary,
            ),
            "![Training and validation loss by optimiser step](loss.png)",
            "Training points are logged interval means. Validation is teacher-forced on the entire validation split "
            "at each epoch. Wall time covers Trainer.train including validation and checkpointing. "
            "Peak covers allocated CUDA tensors during training. Model loading and final export are separate.",
        ],
    )


def benchmark():
    groups, _ = audit(generate(C["seed"]))
    cases = [
        next(r for r in groups["validation"] if r["gold"]["tool"] == tool)
        for tool in TOOLS
    ]
    records = [
        read(path.relative_to(OUT)) for path in sorted((OUT / "bench").glob("*.json"))
    ]
    if len(records) != len(SETTINGS) or {
        (r["kind"], r["batch_size"], r["mode"]) for r in records
    } != set(SETTINGS):
        raise ValueError("incomplete benchmark")
    for r in records:
        if r["repeats"] != 3:
            raise ValueError("wrong benchmark repeat count")
        check(r, cases * 3)
    by_kind = {r["kind"]: r for r in records}
    diffs = sum(
        a["output"] != b["output"]
        for a, b in zip(
            by_kind["lora"]["predictions"],
            by_kind["merged"]["predictions"],
            strict=True,
        )
    )
    write(
        "benchmark.md",
        [
            "# Validation inference benchmark",
            "Four requests, one per tool, repeated three times after one warm-up batch. "
            "Exact counts out of 12 include repeats and describe this workload only.",
            table(
                ["Model", "Prompt", *PERF, "Exact / 12"],
                [
                    [
                        LABEL[r["kind"]],
                        r["mode"],
                        *speed(r),
                        sum(p["scores"]["exact"] for p in r["predictions"]),
                    ]
                    for r in records
                ],
            ),
            f"LoRA merging changed {diffs} of 12 decoded strings relative to the attached adapter. "
            "Merging includes a BF16 weight update, so exact equivalence is not guaranteed.",
            "Batch timing excludes loading, tokenisation, transfers to the GPU and decoding to text. "
            "Totals include stop tokens. Peak MiB measures allocated CUDA tensors during warmed generation. "
            "Input length and output length both affect throughput. Compare prompts and batch sizes separately.",
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "part",
        choices=["baseline", "curves", "comparison", "benchmark", "all"],
        default="all",
        nargs="?",
    )
    part = parser.parse_args().part
    for key, fn in [
        ("baseline", lambda: quality("validation")),
        ("curves", curves),
        ("comparison", lambda: quality("test")),
        ("benchmark", benchmark),
    ]:
        if part in ("all", key):
            fn()
            print("Verified", key)
