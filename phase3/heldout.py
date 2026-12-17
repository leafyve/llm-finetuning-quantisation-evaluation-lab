"""Fresh final requests. No one-step prompt is inferred from the expected length."""

from .data import REF, compare, date, math, row, search


def final():
    out = []
    for i in range(4):
        s = ["P10", "P30", "P60", "P50"][i]
        t = ["P40", "P20", "P10", "P30"][i]
        d = f"2051-02-{24 + i}"
        e = f"2052-12-{21 + i}"
        n = 41 + i
        a = 108 + i
        c = "ABCD"[i]
        b = "CDEF"[i]

        def add(name, group, q, *steps):
            out.append(row(name, i, group, q, *steps))

        add(
            "replenish",
            "known",
            f"Pull the stock figure for {s}. If {n} more arrived, what would the new total be?",
            search(s, "stock"),
            math("add", REF, n),
        )
        add(
            "invoice",
            "known",
            f"Read off the unit price associated with {t}. Scale this price by {a} for a bulk order.",
            search(t, "price"),
            math("multiply", REF, a),
        )
        add(
            "delay",
            "known",
            f"My delay is the sum of {a} and {n}. Work it out before applying it in days to {d}.",
            math("add", a, n),
            date(d, REF),
        )
        add(
            "pickup",
            "known",
            f"First determine the day {n} days beyond {e}. Second, which hub serves {t}?",
            date(e, n),
            search(t, "hub"),
        )
        add(
            "stock-window",
            "revisited",
            f"Check how many {s} units are in stock. Using one day per unit, give the date that far past {e}.",
            search(s, "stock"),
            date(e, REF),
        )
        add(
            "price-window",
            "revisited",
            f"Obtain the listed price for {t}, then use that number as the days to add to {d}.",
            search(t, "price"),
            date(d, REF),
        )
        add(
            "pair",
            "revisited",
            f"Give me two readings in sequence: {s}'s hub followed by the quantity in stock at {t}.",
            search(s, "hub"),
            search(t, "stock"),
        )
        add(
            "same-item",
            "revisited",
            f"For {s}, fetch its price first and its stock second. Keep the two lookups separate.",
            search(s, "price"),
            search(s, "stock"),
        )
        add(
            "two-dates",
            "novel",
            f"Report both dates in order. Start with {d} plus {n} days. Finish with {e} plus 15 days.",
            date(d, n),
            date(e, 15),
        )
        add(
            "bill",
            "novel",
            f"Do {a} minus {n} before you check which hub handles {s}. I need both outputs.",
            math("subtract", a, n),
            search(s, "hub"),
        )
        add(
            "schedule",
            "novel",
            f"Offset {e} by {n} days ahead. As a separate calculation, multiply {a} by 7.",
            date(e, n),
            math("multiply", a, 7),
        )
        add(
            "audit",
            "novel",
            f"Show the changes from file {c} to file {b} and afterwards work out the day {n} days after {d}.",
            compare(c, b),
            date(d, n),
        )
        add(
            "single-date",
            "single",
            f"Starting at {e}, where does a wait of {a} days take me?",
            date(e, a),
        )
        add(
            "single-math",
            "single",
            f"What's left when {n} is deducted from {a}?",
            math("subtract", a, n),
        )
        add(
            "cascade",
            "stress",
            f"Get stock for {s}, add {n} to it, then advance {d} by the sum in days.",
            search(s, "stock"),
            math("add", REF, n),
            date(d, "$2"),
        )
        add(
            "bundle",
            "stress",
            f"In order, give me the hub for {s}, the price for {t}, and the result of {a} plus {n}.",
            search(s, "hub"),
            search(t, "price"),
            math("add", a, n),
        )
    return out
