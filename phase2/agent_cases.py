from .cases import case, compare, date, math, search


def tasks():
    out = []

    def add(group, i, q, action, values):
        out.append(dict(case("agent-" + group, i, q, action), expected=values))

    for i, (sku, field, value) in enumerate(
        [
            ("P10", "hub", "East"),
            ("P30", "price", "17"),
            ("P40", "stock", "4"),
            ("P60", "price", "14"),
        ]
    ):
        add(
            "catalog",
            i,
            f"Inventory desk request: return only the {field} recorded under {sku}.",
            search(sku, field),
            [value],
        )
    for i, (a, op, b, result) in enumerate(
        [
            (562, "subtract", 137, 425),
            (324, "divide", 108, 3),
            (417, "add", 215, 632),
            (142, "multiply", 6, 852),
        ]
    ):
        add(
            "numbers",
            i,
            f"Use the calculator with first input {a}, operation {op}, second input {b}.",
            math(op, a, b),
            [str(result)],
        )
    for i, (start, days, end) in enumerate(
        [
            ("2035-01-30", 3, "2035-02-02"),
            ("2036-02-28", 2, "2036-03-01"),
            ("2037-12-30", 4, "2038-01-03"),
            ("2038-06-19", 12, "2038-07-01"),
        ]
    ):
        add(
            "schedule",
            i,
            f"The dispatch day was {start}. Delivery follows {days} days later. Which day?",
            date(start, days),
            [end],
        )
    for i, (a, b, field) in enumerate(
        [
            ("A", "B", "cap"),
            ("B", "C", "region"),
            ("C", "D", "owner"),
            ("E", "F", "owner"),
        ]
    ):
        add(
            "documents",
            i,
            f"Audit the transition between versions {a} and {b} for changed attributes.",
            compare(a, b),
            [field],
        )
    return out
