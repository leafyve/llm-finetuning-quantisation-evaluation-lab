"""Secondary checks only, preserving original denominators and preselected prompt."""

import json
from collections import Counter
from pathlib import Path

from lab.common import save
from lab.data import canonical, generate
from lab.metrics import parse

from .agent_cases import tasks
from .alternatives import alternatives
from .cases import ASK, NONE, dev, synthetic, training
from .paths import ROOT
from .score import bfcl
from .statistics import paired


def target_overlap(cases):
    sources = dict(
        original=[r["gold"] for r in generate(207)["train"]],
        revised=[r["answers"][0] for r in training()],
        development=[r["answers"][0] for r in dev()],
    )
    return {
        k: [
            r["id"]
            for r in cases
            if any(a not in (ASK, NONE) and a in targets for a in r["answers"])
        ]
        for k, targets in sources.items()
    }


def secondary():
    panels = dict(
        synthetic=synthetic(), bfcl=bfcl(), alternatives=alternatives(), agent=tasks()
    )
    result = {}
    blocks = [
        "# Sensitivity checks",
        "The primary comparison keeps all cases. This secondary analysis drops a case if any accepted nonempty call also appeared in original training, revised training or development. The shared decision classes none and clarify are retained. Intervals resample whole families. The best observed small-model prompt in each panel is retrospective and cannot be interpreted as an independently selected baseline.",
    ]
    for name, cases in panels.items():
        matches = target_overlap(cases)
        omit = set(sum(matches.values(), []))
        ids = {x["id"] for x in cases}
        folder = ROOT / ("agent" if name == "agent" else "final")
        data = {}
        for path in sorted(folder.glob("*.json")):
            data[path.stem] = [
                dict(
                    id=r["id"],
                    family=r["family"],
                    score=dict(exact=r["completion"])
                    if name == "agent"
                    else r["score"],
                )
                for r in json.loads(path.read_text())["records"]
                if r["id"] in ids
            ]
            if len(data[path.stem]) != len(ids):
                raise ValueError(path)
        best = max(
            ("few", "original", "guided"),
            key=lambda k: sum(x["score"]["exact"] for x in data[k]),
        )
        stats = {}
        blocks += [
            "## " + name,
            "Excluded IDs for the sensitivity column include "
            + (", ".join(sorted(omit)) if omit else "no cases")
            + ". The retrospective reference is "
            + best
            + ".",
            "| System | All | Without repeated targets | Paired change vs "
            + best
            + " (pp) | 95% CI (pp) |\n| --- | --- | --- | --- | --- |",
        ]
        for k, v in data.items():
            filtered = [x for x in v if x["id"] not in omit]
            d = paired(v, data[best])
            clean = paired(filtered, [x for x in data[best] if x["id"] not in omit])
            stats[k] = dict(all=d, filtered=clean)
            blocks[-1] += (
                f"\n| {k} | {d['hits']}/{d['n']} | {clean['hits']}/{clean['n']} | {100 * d['delta']:.1f} | [{100 * d['delta_ci'][0]:.1f}, {100 * d['delta_ci'][1]:.1f}] |"
            )
        result[name] = dict(
            target_overlap=matches, observed_reference=best, summary=stats
        )
    hist = {}
    for name in ("base", "nf4", "int8"):
        preds = json.loads((Path("results/test") / (name + ".json")).read_text())[
            "predictions"
        ]
        hist[name] = dict(
            capped=Counter(x["gold"]["tool"] for x in preds if x["capped"]),
            reasons=Counter(
                "correct"
                if x["scores"]["exact"]
                else "wrong_or_missing_tool"
                if not x["scores"]["tool"]
                else "invalid"
                if not x["scores"]["valid"]
                else "wrong_values"
                for x in preds
            ),
        )
    result["historical"] = hist
    result["qlora_keys"] = Counter(
        canonical(sorted(parse(r["output"])))
        for r in json.loads((ROOT / "final/qlora.json").read_text())["records"][:64]
    )
    save(ROOT / "sensitivity.json", result)
    (ROOT.parent / "sensitivity.md").write_text(
        "\n\n".join(blocks) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    secondary()
