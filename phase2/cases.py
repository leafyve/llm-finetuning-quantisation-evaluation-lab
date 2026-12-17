"""Phase 2 synthetic cases. Render directly from slots, split by complete frames."""

from lab.data import BASE, canonical


def call(tool, **args):
    return dict(tool=tool, args=args)


def math(op, a, b):
    return call("math", op=op, a=a, b=b)


def search(sku, field):
    return call("search", sku=sku, field=field)


def date(start, days):
    return call("date", start=start, days=days)


def compare(left, right):
    return call("compare", left=left, right=right)


def chain(*steps):
    return {"calls": list(steps)}


NONE = call("none")
ASK = call("clarify")


def case(family, i, query, gold, category="familiar", extra="", alternatives=()):
    return dict(
        id=f"{family}-{i}",
        family=family,
        query=query,
        answers=[gold, *alternatives],
        category=category,
        extra=extra,
    )


def dev():
    out = []
    for i in range(3):
        sku = f"P{72 + i}"
        d = f"2031-03-0{i + 1}"
        out.extend(
            [
                case(
                    "dev-cost",
                    i,
                    f"Quote the price attached to code {sku}.",
                    search(sku, "price"),
                ),
                case(
                    "dev-product",
                    i,
                    f"Multiply {104 + i} by {41 + i} for the total.",
                    math("multiply", 104 + i, 41 + i),
                ),
                case(
                    "dev-time",
                    i,
                    f"When is the {112 + i}-day mark from {d}?",
                    date(d, 112 + i),
                ),
                case(
                    "dev-files",
                    i,
                    f"Flag differences in reports {'JKL'[i]} versus Q.",
                    compare("JKL"[i], "Q"),
                ),
                case(
                    "dev-missing",
                    i,
                    f"Tell me the stock for the item on aisle {i + 6}.",
                    ASK,
                    "clarification",
                ),
                case(
                    "dev-chat",
                    i,
                    ["Good morning!", "Thanks a lot.", "Hello there."][i],
                    NONE,
                    "no_tool",
                ),
                case(
                    "dev-blocked",
                    i,
                    f"Email the invoice for {sku} to me.",
                    NONE,
                    "unavailable",
                ),
                case(
                    "dev-steps",
                    i,
                    f"Fetch the price of {sku} and multiply that result by {i + 2}.",
                    chain(search(sku, "price"), math("multiply", "$1", i + 2)),
                    "composition",
                ),
            ]
        )
    return out


def training(diverse=True, noise=False):
    out = []
    for i in range(12):
        sku = f"P{32 + i}"
        d = f"2032-08-{i + 1:02}"
        a = 210 + i
        b = 50 + i
        left = "ABCDEFGHIJKL"[i]
        opts = [
            (
                [
                    f"State the stock level of {sku}.",
                    f"How many of product {sku} remain in stock?",
                    f"Read stock from the listing for {sku}.",
                ],
                search(sku, "stock"),
            ),
            (
                [
                    f"Give the sum of {a} and {b}.",
                    f"Please add {a} to {b}.",
                    f"Sum these two integers in order: {a}, {b}.",
                ],
                math("add", a, b),
            ),
            (
                [
                    f"Count {b} days onward from {d}.",
                    f"Move {d} forward {b} calendar days.",
                    f"Set a deadline {b} days following {d}.",
                ],
                date(d, b),
            ),
            (
                [
                    f"Report changes from {left} to X.",
                    f"Show a file comparison: {left} against X.",
                    f"Contrast report {left} against X.",
                ],
                compare(left, "X"),
            ),
            (
                [
                    f"I need the price of the item in bin {a}, no product code supplied.",
                    f"What does my item cost? My buyer ID is {a}.",
                    f"Get price for invalid SKU ZZ{a}.",
                ],
                ASK,
            ),
            (
                [
                    f"Write a greeting for team {a}.",
                    f"Rephrase this: welcome group {a}.",
                    f"Say hi to guest {a}.",
                ],
                NONE,
            ),
            (
                [
                    f"Cancel purchase {a}.",
                    f"Delete order number {a}.",
                    f"Book a taxi to block {a}.",
                ],
                NONE,
            ),
            (
                [
                    f"Find {sku} stock then add {b} to it.",
                    f"Check stock of {sku} and increase the returned number by {b}.",
                    f"Read inventory stock for {sku}, then sum it with {b}.",
                ],
                chain(search(sku, "stock"), math("add", "$1", b)),
            ),
        ]
        for j, (queries, gold) in enumerate(opts):
            idx = i % 3 if diverse else 0
            if noise and i % 4 == 0:
                gold = opts[(j + 1) % 8][1]
            out.append(case(f"train-{j}-{idx}", i, queries[idx], gold))
    return out


def synthetic():
    out = []
    for i in range(4):
        s = f"P{84 + i}"
        a, b = 713 + i, 92 + i
        d = f"2041-10-{11 + i}"
        left, r = "RVWY"[i], "HTZA"[i]

        def add(f, q, g, c="familiar", extra="", alternatives=()):
            out.append(case(f, i, q, g, c, extra, alternatives))

        add(
            "quote",
            f"On the listing marked {s}, which hub handles fulfilment?",
            search(s, "hub"),
        )
        add(
            "ratio",
            f"Divide the dividend {a} by the divisor {b}.",
            math("divide", a, b),
        )
        add(
            "expiry",
            f"An extension lasting {b} days starts on {d}. Give its end date.",
            date(d, b),
        )
        add(
            "edits",
            f"Identify edits made when record {left} became record {r}.",
            compare(left, r),
        )
        add("reverse", f"Take {b} away from {a}.", math("subtract", a, b), "shift")
        add(
            "retraction",
            f"The code is not P01. It is {s}. What is the price?",
            search(s, "price"),
            "shift",
        )
        add(
            "either",
            f"Either the stock of {s} or its price will do. Pick just one.",
            search(s, "stock"),
            "multiple_valid",
            alternatives=[search(s, "price")],
        )
        add(
            "ambiguous",
            f"Give me one stock number. I cannot tell whether the item is {s} or P21.",
            ASK,
            "clarification",
        )
        add(
            "bad-calendar",
            f"Schedule the date {b} days later than 204{i}-02-31.",
            ASK,
            "clarification",
        )
        add(
            "missing",
            f"Divide {a} by the number I forgot to specify.",
            ASK,
            "clarification",
        )
        add(
            "rewrite",
            f"Repeat the text 'product {s}' literally without retrieving anything.",
            NONE,
            "no_tool",
        )
        add(
            "mutation",
            f"Set the actual hub of {s} to West in the warehouse system.",
            NONE,
            "unavailable",
        )
        add(
            "extract",
            f"Whose name is in the owner column of file {left}?",
            call("extract", document=left, field="owner"),
            "unseen_schema",
            "extract(document: letter, field: cap|region|owner)",
        )
        hub = ["East", "North", "West", "South"][i]
        add(
            "aggregate",
            f"How many shipments originated in the {hub} hub? Count records.",
            call("sql", hub=hub, metric="count"),
            "unseen_schema",
            "sql(hub: East|West|North|South, metric: units|count) for shipments",
        )
        add(
            "calendar-chain",
            f"Look up stock for {s}. Advance {d} by that many days.",
            chain(search(s, "stock"), date(d, "$1")),
            "composition",
        )
        add(
            "two-lookups",
            f"Report the price of {s} first and separately list the hub of P0{i} second.",
            chain(search(s, "price"), search(f"P0{i}", "hub")),
            "composition",
        )
    return out


RULES = ' For two actions return {"calls":[call1,call2]} in order. Use "$1" for the first result when needed. For missing, invalid or ambiguous inputs use {"tool":"clarify","args":{}}. For chat or unavailable capabilities use {"tool":"none","args":{}}.'
GUIDE = " Output JSON only. Copy values exactly, including letter case. Select the operation without computing. Never invent missing fields. Respect operand roles. If either of two answers is explicitly accepted pick one. Read-only tools cannot update data."


def chat(row, mode):
    if row.get("schemas"):
        system = (
            'Return just one JSON object {"tool":"name","args":{...}}. Choose one signature. Available tools: '
            + canonical(row["schemas"])
        )
    else:
        system = BASE
        if row["extra"]:
            system += " Additional tool: " + row["extra"] + "."
    if mode != "literal":
        system += RULES
    if mode in ("guided", "few"):
        system += GUIDE
    items = [dict(role="system", content=system)]
    if mode == "few":
        for ex in training()[:8]:
            items.extend(
                [
                    dict(role="user", content=ex["query"]),
                    dict(role="assistant", content=canonical(ex["answers"][0])),
                ]
            )
    return items + [dict(role="user", content=row["query"])]
