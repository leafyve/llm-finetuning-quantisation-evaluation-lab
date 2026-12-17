"""Resample independent families, never individual utterances within a family."""

from collections import defaultdict
from itertools import product

import numpy as np


def paired(candidate, reference, metric="exact"):
    def key(row):
        return row["family"], row["id"]

    if (
        not candidate
        or len(set(map(key, candidate))) != len(candidate)
        or list(map(key, candidate)) != list(map(key, reference))
    ):
        raise ValueError("need unique matched pairs in identical order")
    groups = defaultdict(list)
    for a, b in zip(candidate, reference, strict=True):
        groups[a["family"]].append([int(a["score"][metric]), int(b["score"][metric])])
    n = np.array(list(map(len, groups.values())))
    hits = np.array([np.sum(vals, axis=0) for vals in groups.values()])
    dif = hits[:, 0] - hits[:, 1]
    idx = np.random.default_rng(207).integers(len(n), size=(10000, len(n)))
    den = n[idx].sum(axis=1)
    rates = hits[idx, 0].sum(axis=1) / den
    delta = dif[idx].sum(axis=1) / den

    def ci(values):
        return np.quantile(values, [0.025, 0.975]).tolist()

    # Exact sign randomisation for all nonzero family sums.
    active = dif[dif != 0]
    if len(active) > 20:
        raise ValueError("too many clusters for exact enumeration")
    extreme = sum(
        abs(sum(d * s for d, s in zip(active, flips))) >= abs(dif.sum())
        for flips in product([-1, 1], repeat=len(active))
    )
    return dict(
        n=len(candidate),
        groups=len(n),
        hits=int(hits[:, 0].sum()),
        rate=float(hits[:, 0].sum() / n.sum()),
        ci=ci(rates),
        delta=float(dif.sum() / n.sum()),
        delta_ci=ci(delta),
        p=extreme / 2 ** len(active),
        gains=sum(
            a["score"][metric] and not b["score"][metric]
            for a, b in zip(candidate, reference)
        ),
        losses=sum(
            b["score"][metric] and not a["score"][metric]
            for a, b in zip(candidate, reference)
        ),
        family_deltas={k: int(v) for k, v in zip(groups, dif)},
    )
