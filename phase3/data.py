"""Only training and development data are imported during fitting."""

from lab.data import BASE, canonical
from phase2.cases import chain, chat, compare, date, math, search

REF = "$1"
TOOLS = BASE[BASE.index("search(") : BASE.index("Keep input")]
CLEAN = 'Return just one JSON object. For one action use {"tool":"name","args":{...}}. Choose a signature per action. '
PLAN = (
    "Plan every requested action in order. Return only JSON. "
    'For multiple actions use {"calls":[{"tool":"name","args":{...}},...]} with one object per step, even for repeated tools. '
    'For a single action use {"tool":"name","args":{...}}. '
    'Use "$1" for the numeric result of step one, "$2" for step two. Use literal values for independent steps. '
    "Never merge arguments or compute results. "
    + TOOLS
    + 'Use {"tool":"clarify","args":{}} if ambiguous or incomplete and {"tool":"none","args":{}} for unsupported requests.'
)
MODES = ("legacy", "clean", "plan", "examples")


def row(family, i, group, q, *calls):
    return dict(
        id=f"{family}-{i}",
        family=family,
        group=group,
        query=q,
        gold=chain(*calls) if len(calls) > 1 else calls[0],
    )


def training():
    records = []
    for i in range(16):
        s = f"P{61 + i}"
        d = f"2046-{i % 9 + 1:02}-{i + 1:02}"
        n = 13 + i
        a = 51 + i
        c = "ABCDEF"[i % 6]
        e = "BCDEFA"[i % 6]

        def add(k, forms, *calls):
            j = i % 2
            records.append(row(f"fit-{k}-{j}", i, "train", forms[j], *calls))

        add(
            "sum",
            [
                f"Find stock for {s}, then add {n} to that quantity.",
                f"Check {s} stock and increase the result by {n}.",
            ],
            search(s, "stock"),
            math("add", REF, n),
        )
        add(
            "cost",
            [
                f"Look up {s} price and multiply it by {n}.",
                f"Get price of {s}, then multiply that by {n}.",
            ],
            search(s, "price"),
            math("multiply", REF, n),
        )
        add(
            "offset",
            [
                f"Add {a} and {n}, then move {d} forward by that many days.",
                f"Sum {a} and {n}. Advance {d} by the result in days.",
            ],
            math("add", a, n),
            date(d, REF),
        )
        add(
            "diff",
            [
                f"Subtract {n} from {a}. Count that many days after {d}.",
                f"Compute {a} minus {n} and advance {d} by that number of days.",
            ],
            math("subtract", a, n),
            date(d, REF),
        )
        add(
            "qty",
            [
                f"Fetch {s} stock. Subtract it from {a}.",
                f"Read the stock of {s}. Calculate {a} minus the returned value.",
            ],
            search(s, "stock"),
            math("subtract", a, REF),
        )
        add(
            "factor",
            [
                f"Add {a} to {n} in that order, then multiply the sum by 3.",
                f"Calculate {a} plus {n}. Triple the result.",
            ],
            math("add", a, n),
            math("multiply", REF, 3),
        )
        add(
            "logistics",
            [
                f"Find {n} days after {d}, then report {s} hub.",
                f"Advance {d} by {n} days. Separately get the hub for {s}.",
            ],
            date(d, n),
            search(s, "hub"),
        )
        add(
            "list",
            [
                f"Move {d} forward {n} days then find the price of {s}.",
                f"Count {n} days from {d}. Next, read {s} price.",
            ],
            date(d, n),
            search(s, "price"),
        )
        add(
            "review",
            [
                f"Get the hub for {s} and then compare documents {c} and {e}.",
                f"Look up {s} hub. Next compare {c} versus {e}.",
            ],
            search(s, "hub"),
            compare(c, e),
        )
        add(
            "check",
            [
                f"Compare {c} against {e}, then calculate {a} plus {n}.",
                f"Check differences between {c} and {e}. Separately add {a} and {n}.",
            ],
            compare(c, e),
            math("add", a, n),
        )
        add(
            "one",
            [
                f"Which date falls {n} days beyond {d}?",
                f"Advance {d} by {n} days only.",
            ],
            date(d, n),
        )
        add(
            "calc",
            [f"Just multiply {n} by {a}.", f"Compute {n} times {a}."],
            math("multiply", n, a),
        )
    return records


def dev():
    out = []
    for i in range(4):
        s = f"P{81 + i}"
        d = f"2047-12-{16 + i}"
        n = 35 + i
        out.extend(
            [
                row(
                    "dev-increase",
                    i,
                    "known",
                    f"How much is the stock count on {s} plus {n}? Retrieve it first.",
                    search(s, "stock"),
                    math("add", REF, n),
                ),
                row(
                    "dev-delta",
                    i,
                    "known",
                    f"Take the difference of 94 and {n}. Use it as a day offset from {d}.",
                    math("subtract", 94, n),
                    date(d, REF),
                ),
                row(
                    "dev-record",
                    i,
                    "known",
                    f"Return the date {n} days past {d} followed by the hub assigned to {s}.",
                    date(d, n),
                    search(s, "hub"),
                ),
                row(
                    "dev-independent",
                    i,
                    "transfer",
                    f"Find {s}'s price. Separately evaluate 157 minus {n}.",
                    search(s, "price"),
                    math("subtract", 157, n),
                ),
                row(
                    "dev-files",
                    i,
                    "transfer",
                    f"Compare files D and F before reporting the stock count for {s}.",
                    compare("D", "F"),
                    search(s, "stock"),
                ),
                row(
                    "dev-math",
                    i,
                    "single",
                    f"I only want the sum of 923 and {n}.",
                    math("add", 923, n),
                ),
            ]
        )
    return out


def messages(q, mode):
    if mode in ("legacy", "clean"):
        items = chat(dict(query=q, extra=""), "few")
        if mode == "clean":
            items[0]["content"] = items[0]["content"].replace(
                BASE[: BASE.index("search(")], CLEAN
            )
        return items
    if mode not in ("plan", "examples"):
        raise ValueError(mode)
    items = [dict(role="system", content=PLAN)]
    if mode == "examples":
        pool = training()
        for j in (0, 1, 2, 4, 5, 6, 8, 11):
            r = pool[j]
            items.extend(
                [
                    dict(role="user", content=r["query"]),
                    dict(role="assistant", content=canonical(r["gold"])),
                ]
            )
    return items + [dict(role="user", content=q)]
