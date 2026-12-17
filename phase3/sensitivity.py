"""Post hoc robustness check excluding any repeated component of a composition."""

from lab.data import canonical, generate
from phase2.agent_cases import tasks
from phase2.alternatives import alternatives
from phase2.cases import dev as olddev
from phase2.cases import synthetic
from phase2.cases import training as oldtrain
from phase2.score import bfcl
from phase2.statistics import paired

from .data import dev, training
from .freeze import pair
from .scoring import steps


def subcalls(primary, rows, best):
    def calls(items):
        return {
            canonical(s)
            for r in items
            for g in (r["answers"] if "answers" in r else [r["gold"]])
            for s in steps(g)
        }

    old = (
        sum(generate(207).values(), [])
        + oldtrain()
        + olddev()
        + synthetic()
        + tasks()
        + alternatives()
        + bfcl()
    )
    lookup = {r["id"]: pair(r) for r in rows}
    overlaps = {}
    for name, items in dict(train=training(), dev=dev(), history=old).items():
        known = calls(items)
        overlaps[name] = [
            r["id"] for r in rows if len(steps(r["gold"])) == 2 and known & calls([r])
        ]
    omit = set(sum(overlaps.values(), []))
    group = {
        k: [dict(x, family=lookup[x["id"]]) for x in v if x["id"] not in omit]
        for k, v in primary.items()
    }
    stats = {k: paired(v, group[best]) for k, v in group.items()}
    summary = [
        "## Sensitivity to repeated component calls",
        f"Post hoc exclusion of any two-step case sharing even one full component with Phase 3 training ({len(overlaps['train'])}), development ({len(overlaps['dev'])}) or any earlier lab split ({len(overlaps['history'])}). This changes the mix of tasks. The original denominator stays primary.",
        "| System | Exact without shared components |\n| --- | --- |\n"
        + "\n".join(f"| {k} | {d['hits']}/{d['n']} |" for k, d in stats.items()),
    ]
    return dict(overlap=overlaps, summary=stats), summary
