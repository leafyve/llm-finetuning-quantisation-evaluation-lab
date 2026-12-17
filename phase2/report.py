"""Offline verification and report generation. Requires pinned public inputs, no weights."""

import json
import statistics
from collections import Counter

from lab.common import save

from .agent import complete
from .agent_cases import tasks
from .alternatives import alternatives
from .cases import dev, synthetic
from .freeze import verify
from .inference import aggregate
from .paths import ROOT
from .score import bfcl, metrics, score
from .sensitivity import secondary
from .statistics import paired


def read(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf8"))


def files(folder):
    return {
        p.stem: read(p.relative_to(ROOT))
        for p in sorted((ROOT / folder).glob("*.json"))
    }


def check(data, cases):
    for p, r in zip(data["records"], cases, strict=True):
        if (p["id"], p["family"], p["score"]) != (
            r["id"],
            r["family"],
            score(p["output"], r),
        ):
            raise ValueError("record mismatch: " + p["id"])
        if "category" in p and p["category"] != r["category"]:
            raise ValueError("category mismatch")
    if "metrics" in data and data["metrics"] != metrics(data["records"]):
        raise ValueError("score drift")


def table(head, rows):
    def line(items):
        return "| " + " | ".join(map(str, items)) + " |"

    return "\n".join([line(head), line(["---"] * len(head)), *map(line, rows)])


def pct(x):
    return "—" if x is None else f"{100 * x:.1f}"


def interval(x):
    return f"[{pct(x[0])}, {pct(x[1])}]"


def write(name, blocks):
    (ROOT.parent / name).write_text("\n\n".join(blocks) + "\n", encoding="utf8")


def check_design(data, expected):
    """Reject mislabelled runs even if their saved scores are internally consistent."""
    if data.keys() != expected.keys():
        raise ValueError("incomplete comparison")
    for label, (model, mode) in expected.items():
        run = data[label]
        if (run["name"], run["mode"], run["batch"], run["cap"]) != (model, mode, 8, 80):
            raise ValueError("model, prompt or decode mismatch: " + label)
        if len(run["batch_seconds"]) * 8 != len(run["records"]) or any(
            not 0 < r["tokens"] <= 80 for r in run["records"]
        ):
            raise ValueError("inconsistent decode lengths: " + label)
        for other in data.values():
            if other["mode"] == mode and [r["prompt"] for r in run["records"]] != [
                r["prompt"] for r in other["records"]
            ]:
                raise ValueError("inconsistent prompt lengths: " + label)


BASELINES = {
    "original": ("base", "basic"),
    "guided": ("base", "guided"),
    "few": ("base", "few"),
    "lora": ("lora", "basic"),
    "qlora": ("qlora", "basic"),
}


def training():
    study = files("study")
    baseline = files("dev")
    check_design(baseline, BASELINES)
    choice = read("choice.json")
    if len(study) != (9 if choice["final"] else 0):
        raise ValueError("incomplete study")
    for v in baseline.values():
        check(v, dev())
    winner = max(
        ("original", "guided", "few"),
        key=lambda k: (
            baseline[k]["metrics"]["exact"],
            baseline[k]["metrics"]["valid"],
        ),
    )
    if baseline[winner]["mode"] != choice["prompt"]:
        raise ValueError("prompt selection drift")
    if not study:
        write(
            "study.md", ["# Development", "Prompt passed the gate. No additional SFT."]
        )
        return
    selected = min(
        (k for k in study if k != "sft-repeat" and not study[k]["config"]["noise"]),
        key=lambda k: (
            -study[k]["validation"]["metrics"]["exact"],
            study[k]["val_loss"],
            study[k]["trainable"],
        ),
    )
    if choice["final"] != [selected, "sft-repeat"] or study["sft-repeat"]["config"] != (
        study[selected]["config"] | {"seed": 901}
    ):
        raise ValueError("study selection drift")
    rows = []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for name, v in study.items():
        check(v["validation"], dev())
        log = v["history"]
        if v["val_loss"] != [x["eval_loss"] for x in log if "eval_loss" in x][-1]:
            raise ValueError(name)
        rows.append(
            [
                name,
                v["config"]["seed"],
                v["trainable"],
                f"{v['train_loss']:.4f}",
                f"{v['val_loss']:.4f}",
                round(v["seconds"], 1),
                round(v["peak_mib"], 1),
                sum(x["score"]["exact"] for x in v["validation"]["records"]),
            ]
        )
        for ax, key in zip(axes, ["loss", "eval_loss"]):
            points = [(x["step"], x[key]) for x in log if key in x]
            ax.plot(
                *zip(*points),
                marker="o",
                markersize=4,
                label=name[4:],
                linewidth=1.3,
                alpha=0.85,
            )
    for ax, label in zip(axes, ["Training interval", "Validation at epoch end"]):
        ax.set_title(label, loc="left")
        ax.set_xlabel("Optimiser step")
        ax.grid(alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Completion cross-entropy")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    fig.savefig(ROOT / "study.png", dpi=160)
    plt.close(fig)
    write(
        "study.md",
        [
            "# Development and SFT study",
            table(
                ["System", "Exact /24", "Valid %", "Tool %", "Args %"],
                [
                    [
                        k,
                        sum(x["score"]["exact"] for x in v["records"]),
                        *[pct(v["metrics"][m]) for m in ("valid", "tool", "args")],
                    ]
                    for k, v in baseline.items()
                ],
            ),
            table(
                [
                    "Trial",
                    "Seed",
                    "Trainable",
                    "Train CE",
                    "Validation CE",
                    "Seconds",
                    "Peak MiB",
                    "Exact /24",
                ],
                rows,
            ),
            "![Training and validation losses](evidence/study.png)",
            "Train CE is the trainer mean. The chart shows logged intervals and epoch-end evaluations. Wall times include validation and checkpoint writes with variable GPU contention. Generation is measured separately. See [raw trial records](evidence/study/) and [frozen choice](evidence/choice.json).",
        ],
    )


def comparison():
    choice = read("choice.json")
    ref = {"few": "few", "basic": "original", "guided": "guided"}[choice["prompt"]]
    final = files("final")
    mode = choice["prompt"]
    required = BASELINES | {"large": ("large", mode)}
    required.update({k: (k, "basic") for k in choice["final"]})
    for name in ["lora", "qlora"] + choice["final"][:1]:
        required[name + "-matched"] = (name, mode)
    check_design(final, required)
    syn = synthetic()
    cases = syn + bfcl() + alternatives()
    for v in final.values():
        check(v, cases)
    blocks = [
        "# Generalisation by panel",
        f"Reference selected on development data is **{ref}**. Percentages use all rows for exact, validity and tool decisions. Args and positive tool scores exclude abstention and clarification targets. CI is a 95% family bootstrap. Deltas and their intervals are percentage points. G/L counts paired gains and losses. The two-sided randomisation p values are exploratory and unadjusted.",
    ]
    output = {}
    for label, subset in [
        ("Synthetic", slice(None, len(syn))),
        ("BFCL subset", slice(len(syn), -8)),
        ("Two acceptable tools", slice(-8, None)),
    ]:
        records = {k: v["records"][subset] for k, v in final.items()}
        stats = {k: paired(v, records[ref]) for k, v in records.items()}
        m = {k: metrics(v) for k, v in records.items()}
        output[label] = dict(stats=stats, metrics=m)
        blocks.extend(
            [
                "## " + label,
                table(
                    [
                        "System",
                        "Exact",
                        "%",
                        "95% CI",
                        "Delta",
                        "95% paired CI",
                        "G/L",
                        "p",
                    ],
                    [
                        [
                            k,
                            f"{d['hits']}/{d['n']}",
                            pct(d["rate"]),
                            interval(d["ci"]),
                            pct(d["delta"]),
                            interval(d["delta_ci"]),
                            f"{d['gains']}/{d['losses']}",
                            f"{d['p']:.4f}",
                        ]
                        for k, d in stats.items()
                    ],
                ),
                table(
                    [
                        "System",
                        "Tool %",
                        "Positive tool %",
                        "Args %",
                        "Valid %",
                        "Invalid %",
                    ],
                    [
                        [
                            k,
                            *[
                                pct(x[f])
                                for f in (
                                    "tool",
                                    "positive_tool",
                                    "args",
                                    "valid",
                                    "invalid",
                                )
                            ],
                        ]
                        for k, x in m.items()
                    ],
                ),
            ]
        )
        if label == "Synthetic":
            fields = list(Counter(x["category"] for x in syn))
            blocks += [
                "### Exact match by category (%)",
                table(
                    ["System", *fields],
                    [[k, *[pct(x[f]) for f in fields]] for k, x in m.items()],
                ),
            ]
    save(ROOT / "statistics.json", output)
    write("comparison.md", blocks)


def agent():
    records = files("agent")
    choice = read("choice.json")
    if set(records) != set(BASELINES) | set(choice["final"][:1]):
        raise ValueError("missing engine runs")
    rows = []
    for name, r in records.items():
        expected = {
            "original": ("base", "literal"),
            "guided": ("base", "guided"),
            "few": ("base", choice["prompt"]),
            "lora": ("lora", "literal"),
            "qlora": ("qlora", "literal"),
        }.get(name, (name, "basic"))
        if (
            (r["model"], r["mode"]) != expected
            or not r["engine_hashes"]
            or (r["engine_hashes"] != records["original"]["engine_hashes"])
        ):
            raise ValueError("engine or router drift")
        check(r, tasks())
        data = r["records"]
        for row, c in zip(data, tasks(), strict=True):
            if row["completion"] != complete(row, c["expected"]):
                raise ValueError("invalid task outcome")
        rows.append(
            [
                name,
                *[sum(x["score"][k] for x in data) for k in ("tool", "args", "exact")],
                sum(x["completion"] for x in data),
                round(statistics.median(x["latency_ms"] for x in data), 1),
                round(r["peak_mib"], 1),
            ]
        )
    write(
        "agent-results.md",
        [
            "# Agent routing",
            "The 16 requests come from four wording families. One shares a target with revised training. See [the 15-case check](sensitivity.md#agent). Completion checks actual evidence values and a cited, grounded successful answer. Timing covers a full single-action LangGraph turn including the router bridge. Read the [turn traces](evidence/agent/).",
            table(
                [
                    "System",
                    "Tool",
                    "Args",
                    "Exact",
                    "Completed",
                    "Median ms",
                    "Peak MiB",
                ],
                rows,
            ),
        ],
    )


def speed():
    data = files("speed")
    from .inference import LENGTH, PAIRS, N

    if set(data) != {kind + "-" + (adapter or "original") for kind, adapter in PAIRS}:
        raise ValueError("missing inference condition")
    rows = []
    for name, r in data.items():
        if (
            name != r["kind"] + "-" + (r["adapter"] or "original")
            or r["batch"] != 4
            or r["warmups"] != 2
            or r["length"] != LENGTH
            or r["prompt_tokens"] != data["base-original"]["prompt_tokens"]
            or len(r["samples"]) != N
            or any(
                s["tokens"] != 4 * LENGTH or s["allocated"] > s["reserved"]
                for s in r["samples"]
            )
        ):
            raise ValueError("inconsistent benchmark work")
        if r["adapter"] and r["sha"] != data["base-" + r["adapter"]]["sha"]:
            raise ValueError("adapter drift")
        check(r["development"], dev())
        v = aggregate(r["samples"])
        if v != r["summary"]:
            raise ValueError("timing mismatch")
        ref = data["base-" + (r["adapter"] or "original")]["probe"]
        pairs = list(zip(r["probe"], ref, strict=True))
        if any(
            (a["id"], a["position"], a["gold"]) != (b["id"], b["position"], b["gold"])
            for a, b in pairs
        ):
            raise ValueError("unpaired probe")
        flips = sum(a["best"] != b["best"] for a, b in pairs)
        rows.append(
            [
                name,
                *[
                    round(v[k], 2)
                    for k in (
                        "median_ms",
                        "p95_ms",
                        "ttft_ms",
                        "tps",
                        "allocated",
                        "reserved",
                    )
                ],
                sum(x["score"]["exact"] for x in r["development"]["records"]),
                f"{flips}/{len(ref)}",
                max(x["peers"] for x in r["telemetry"]),
            ]
        )
    write(
        "speed.md",
        [
            "# Matched inference work",
            "Time in milliseconds, rates in generated tokens per second, memory in MiB. Accuracy uses a separate natural-stop development pass. Flips compare next-token argmax on identical development prefixes with BF16 using the same adapter. Peers is the maximum sampled count of other compute processes excluding Explorer.",
            table(
                [
                    "Base-adapter",
                    "Median",
                    "P95",
                    "First token",
                    "Tok/s",
                    "Allocated",
                    "Reserved",
                    "Exact /24",
                    "Flips",
                    "Peers",
                ],
                rows,
            ),
        ],
    )


if __name__ == "__main__":
    verify()
    for fn in [training, comparison, agent, secondary, speed]:
        fn()
        print("Verified", fn.__name__)
