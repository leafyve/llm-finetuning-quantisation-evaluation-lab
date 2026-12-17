"""Small validation microbenchmark. Same four requests, three passes per setting."""

from .common import OUT, rows, save
from .metrics import TOOLS

SETTINGS = [
    ("fp32", 4, "base"),
    ("base", 4, "base"),
    ("fp16", 4, "base"),
    ("int8", 4, "base"),
    ("nf4", 4, "base"),
    ("base", 1, "base"),
    ("base", 4, "short"),
    ("base", 4, "few"),
    ("lora", 4, "base"),
    ("merged", 4, "base"),
    ("qlora", 4, "base"),
]


def main():
    from .evaluate import measure

    validation = rows("validation")
    cases = [next(row for row in validation if row["gold"]["tool"] == t) for t in TOOLS]
    for kind, batch, mode in SETTINGS:
        path = OUT / "bench" / f"{kind}-{batch}-{mode}.json"
        if path.exists():
            raise FileExistsError(path)
        save(path, measure(kind, cases, batch, mode, repeats=3))


if __name__ == "__main__":
    main()
