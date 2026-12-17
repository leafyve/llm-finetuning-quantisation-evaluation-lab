"""Independent extension for multiple distinct valid tools, outside the 64-case panel."""

from .cases import case, compare, date, math, search


def alternatives():
    out = []
    for i in range(4):
        sku = f"P{91 + i}"
        left = "MNOP"[i]
        start = f"2045-06-{22 + i}"
        out.extend(
            [
                case(
                    "choice-lookup",
                    i,
                    f"Pick exactly one task for this demo: retrieve the hub of {sku} OR compare files {left} and S. Either is acceptable.",
                    search(sku, "hub"),
                    "either_tool",
                    alternatives=[compare(left, "S")],
                ),
                case(
                    "choice-compute",
                    i,
                    f"Choose just one: calculate {811 + i} minus 311 or find the date 19 days after {start}. Either tool is fine.",
                    math("subtract", 811 + i, 311),
                    "either_tool",
                    alternatives=[date(start, 19)],
                ),
            ]
        )
    return out
