"""Recompute scores, execution outcomes and paired uncertainty from portable records."""

import statistics
from collections import Counter

from lab.common import digest, save
from lab.metrics import parse
from phase2.freeze import fingerprint
from phase2.statistics import paired

from .data import MODES, dev
from .execute import bind
from .freeze import pair, verify
from .io import OUT, REF, read
from .run import choose, prompt, systems
from .scoring import score, steps


def checked(data, rows, mode):
    if data["mode"] != mode or data["prompts"] != fingerprint(
        [prompt(r["query"], mode) for r in rows]
    ):
        raise ValueError("wrong prompt")
    if (
        data["batch"] != 8
        or data["cap"] != 80
        or len(data["seconds"]) * 8 != len(rows)
        or min(data["seconds"]) <= 0
    ):
        raise ValueError("generation settings")
    for x, r in zip(data["rows"], rows, strict=True):
        if (
            any(x[k] != r[k] for k in ("id", "family", "group"))
            or not 0 < x["tokens"] <= 80
            or (x["capped"] and x["tokens"] != 80)
        ):
            raise ValueError("case mismatch")
        if x["score"] != score(x["output"], r["gold"]):
            raise ValueError("stale score")
    return data["rows"]


def table(head, values):
    return "\n".join(
        "| " + " | ".join(map(str, x)) + " |"
        for x in [head, ["---"] * len(head), *values]
    )


def executions(label, rows, oracle):
    ex = read(OUT / "execution" / (label + ".json"))
    if ex["engine"] != oracle["engine"] or ex["plans"] != digest(
        OUT / "final" / (label + ".json")
    ):
        raise ValueError("different engine or source")
    for r, x, gold in zip(rows, ex["rows"], oracle["rows"], strict=True):
        if (
            r["id"] != x["id"]
            or x["id"] != gold["id"]
            or (x["error"] == "schema") == r["score"]["valid"]
        ):
            raise ValueError("misaligned execution")
        seq = steps(parse(r["output"]))
        if len(x["trace"]) > len(seq) or (
            not x["error"] and len(x["trace"]) != len(seq)
        ):
            raise ValueError("trace length")
        for i, z in enumerate(x["trace"]):
            if bind(seq[i], x["trace"][:i]) != z["call"]:
                raise ValueError("binding mismatch")
        r["executed"] = not x["error"] and x["trace"] == gold["trace"]
        if r["score"]["exact"] and not r["executed"]:
            raise ValueError("exact but could not execute")


def count(rows, key="exact"):
    return sum(bool(x["score"][key]) for x in rows)


def main():
    verify()
    rows = read(REF / "final.json")
    base = {k: read(OUT / "dev" / (k + ".json")) for k in MODES}
    choice = choose(base)
    if choice != read(OUT / "choice.json"):
        raise ValueError("prompt selection")
    required = systems(choice)
    trialrows = []
    devs = {k: checked(data, dev(), k) for k, data in base.items()}
    if choice["train"]:
        extra = read(OUT / "selection.json")
        if extra["protocol"] != digest(REF.parent / "supplement.md"):
            raise ValueError("supplement changed")
        for seed in (207, 901):
            name = f"planner-{seed}"
            trial = read(OUT / (name + ".json"))
            devs[name] = checked(trial["validation"], dev(), "plan")
            losses = {
                r["step"]: r["eval_loss"] for r in trial["history"] if "eval_loss" in r
            }
            trialrows.append(
                [
                    seed,
                    trial["trainable"],
                    round(trial["train_loss"], 5),
                    *[round(x, 5) for x in losses.values()],
                    round(trial["seconds"], 2),
                    round(trial["peak_mib"], 2),
                ]
            )
            for tag, folder, mode in [
                ("early", f"checkpoint-{min(losses, key=losses.get)}", "plan"),
                ("matched", "adapter", choice["best"]),
            ]:
                k = f"{tag}-{seed}"
                c = extra["configs"][k]
                if (c["folder"], c["mode"], c["name"]) != (folder, mode, name) or (
                    tag == "matched" and c["sha"] != trial["sha"]
                ):
                    raise ValueError("changed supplement")
                required[k] = (k, mode)
                devs[k] = checked(read(OUT / "dev" / (k + ".json")), dev(), mode)
    oracle = read(OUT / "execution/oracle.json")
    if oracle["plans"] != digest(REF / "final.json") or any(
        r["error"] for r in oracle["rows"]
    ):
        raise ValueError("gold execution")
    for r, g in zip(rows, oracle["rows"], strict=True):
        if len(g["trace"]) != len(steps(r["gold"])) or any(
            bind(step, g["trace"][:i]) != g["trace"][i]["call"]
            for i, step in enumerate(steps(r["gold"]))
        ):
            raise ValueError("gold binding")
    final = {}
    if {f.stem for f in (OUT / "final").glob("*.json")} != set(required):
        raise ValueError("unexpected comparison")
    for label, (name, mode) in required.items():
        data = read(OUT / "final" / (label + ".json"))
        if data["model"] != name:
            raise ValueError("model mismatch")
        preds = checked(data, rows, mode)
        executions(label, preds, oracle)
        final[label] = dict(
            rows=preds,
            median_batch_ms=round(statistics.median(data["seconds"]) * 1000, 1),
            tps=round(sum(x["tokens"] for x in preds) / sum(data["seconds"]), 2),
            peak_mib=round(data["peak_mib"], 1),
        )
    blocks = [
        "# Phase 3 measured results",
        "## Development selection",
        f"Chosen 0.5B prompt **{choice['best']}**. Counts are exact. The gate uses the four standalone prompts only.",
        table(
            ["System", "Two /20", "Single /4"],
            [
                [
                    k,
                    count([r for r in v if r["group"] != "single"]),
                    count([r for r in v if r["group"] == "single"]),
                ]
                for k, v in devs.items()
            ],
        ),
    ]
    if trialrows:
        blocks += [
            table(
                [
                    "Seed",
                    "Parameters",
                    "Mean train CE",
                    "Dev CE 24",
                    "Dev CE 48",
                    "Dev CE 72",
                    "Seconds",
                    "Peak MiB",
                ],
                trialrows,
            )
        ]
    groups = ["known", "revisited", "novel", "single", "stress"]
    primary = {
        k: [x for x in v["rows"] if x["group"] in groups[:3]] for k, v in final.items()
    }
    blocks += [
        "## Final exact calls and execution",
        "Known, revisited and novel make up the 48 primary requests. Executed counts exact ordered bound calls with matching evidence. Single and stress are separate. All denominators include malformed responses.",
        table(
            [
                "Model",
                "Known /16",
                "Revisited /16",
                "Novel /16",
                "Single /8",
                "Stress /8",
                "Primary /48",
                "Executed /48",
            ],
            [
                [
                    k,
                    *[count([x for x in v["rows"] if x["group"] == g]) for g in groups],
                    count(primary[k]),
                    sum(r["executed"] for r in primary[k]),
                ]
                for k, v in final.items()
            ],
        ),
        "## Two-step errors",
        "Schema accepts a well-formed single call. Arity requires two objects. Step scores compare the corresponding object by position. References require the exact dependency edge and destination field on the 20 dependent plans.",
        table(
            [
                "Model",
                "Schema",
                "Arity",
                "Step 1",
                "Step 2",
                "Tool order",
                "Args",
                "Refs /20",
                "Dependent /20",
                "Independent /28",
                "Capped",
            ],
            [
                [
                    k,
                    *[
                        count(v, m)
                        for m in (
                            "valid",
                            "arity",
                            "first",
                            "second",
                            "tools",
                            "args",
                            "reference",
                        )
                    ],
                    *[
                        count(
                            [x for x in v if (x["score"]["reference"] is not None) == b]
                        )
                        for b in (True, False)
                    ],
                    sum(x["capped"] for x in v),
                ]
                for k, v in primary.items()
            ],
        ),
    ]
    mapping = {r["id"]: pair(r) for r in rows}
    paired_rows = {
        k: [dict(x, family=mapping[x["id"]]) for x in v] for k, v in primary.items()
    }

    def comparison(k, b):
        return dict(
            pair=paired(paired_rows[k], paired_rows[b]),
            frame=paired(primary[k], primary[b]),
        )

    stats = {k: comparison(k, choice["best"]) for k in primary}
    controls = {k: comparison(k, "plan") for k in primary if k.startswith("planner-")}

    def interval(d):
        return " to ".join(f"{100 * n:+.1f}" for n in d["delta_ci"])

    blocks += [
        "## Paired difference from " + choice["best"],
        "Percentage points and 95% percentile intervals from 10,000 paired cluster bootstrap draws. Pair clusters group by ordered tool names (9). The frame sensitivity column uses 12 wording families. Two-sided exact sign randomisation uses pair clusters. No multiplicity adjustment.",
        table(
            ["Model", "Gains", "Losses", "Delta", "Pair CI", "Frame CI", "p"],
            [
                [
                    k,
                    d["gains"],
                    d["losses"],
                    round(100 * d["delta"], 2),
                    interval(d),
                    interval(stats[k]["frame"]),
                    round(d["p"], 5),
                ]
                for k, v in stats.items()
                for d in [v["pair"]]
            ],
        ),
        "## Observed generation costs",
        "Computed over all 64 prompts. Median batch of eight, generated tokens divided by total timed seconds and peak allocated CUDA memory. Excludes model loading, tokenisation and execution. Output lengths and contention vary.",
        table(
            ["Model", "Batch ms", "Tokens/s", "MiB"],
            [
                [k, v["median_batch_ms"], v["tps"], v["peak_mib"]]
                for k, v in final.items()
            ],
        ),
    ]
    from .sensitivity import subcalls

    sensitivity, summary = subcalls(primary, rows, choice["best"])
    blocks.extend(summary)
    blocks.extend(
        [
            "## Exact counts by wording family",
            table(
                ["Family", *primary],
                [
                    [
                        f,
                        *[
                            count([x for x in v if x["family"] == f])
                            for v in primary.values()
                        ],
                    ]
                    for f in dict.fromkeys(
                        x["family"] for x in next(iter(primary.values()))
                    )
                ],
            ),
        ]
    )
    save(
        OUT / "statistics.json",
        dict(
            primary=stats,
            vs_plain_prompt=controls,
            subcalls=sensitivity,
            workflow_counts=Counter(
                mapping[x["id"]] for x in next(iter(primary.values()))
            ),
        ),
    )
    if trialrows:
        from .figures import draw

        draw(stats, primary)
        blocks += [
            "![Observed training and development losses](evidence/loss.png)",
            "![Exact plans by group and paired intervals](evidence/comparison.png)",
        ]
    if (OUT / "probe").exists():
        from .probe import section

        blocks += [
            "## Retired Phase 2 diagnostic",
            "These eight old requests are excluded from final estimates. Margin is the median logit for calls minus tool after a supplied opening brace and quotation mark. Free decoding and forced calls-array opening use the Phase 2 scorer and share an 80-token total budget. Tool means the complete ordered sequence of tool names.",
            table(
                [
                    "System",
                    "Margin",
                    "Free tool",
                    "Free exact",
                    "Prefix tool",
                    "Prefix exact",
                    "Aligned tool",
                    "Aligned exact",
                ],
                section(),
            ),
        ]
    (OUT.parent / "results.md").write_text("\n\n".join(blocks) + "\n", encoding="utf8")
    print("Verified", len(final) * len(rows), "predictions and traces")


if __name__ == "__main__":
    main()
