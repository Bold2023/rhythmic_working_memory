"""Figure 5 supplement 1: circular ordering of the observed Fig. 5D phases."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from analysis.stats import signed_p

SUBSETS = [tuple(range(6)), *combinations(range(6), 4)]
CLASSES = ("equivalent", "reverse", "other")


def order_counts(sums, counts):
    """One row per subset. The earliest position fixes the circular origin."""
    rows = []
    for subset in SUBSETS:
        z = sums[:, subset]
        eligible = ((counts[:, subset] > 0) & (abs(z) > 1e-12)).all(axis=1)
        angles = np.angle(z[eligible])
        relative = (angles - angles[:, :1]) % (2 * np.pi)
        ordered = np.sort(relative, axis=1)
        distinct = (np.diff(ordered, axis=1) > 1e-10).all(axis=1)
        distinct &= ordered[:, -1] < 2 * np.pi - 1e-10
        gaps = np.diff(relative[:, 1:], axis=1)
        forward = (distinct & (gaps > 1e-10).all(axis=1)).sum()
        reverse = (distinct & (gaps < -1e-10).all(axis=1)).sum()
        n = len(angles)
        if not n:
            raise ValueError(f"No eligible neurons for positions {subset}")
        # Other includes ties, which are also reported in the final column.
        rows.append([n, forward, reverse, n - forward - reverse, (~distinct).sum()])
    return np.asarray(rows, dtype=int)


def tables(ids, counts):
    """Average fractions over subsets within networks before testing paired differences."""
    assert len(set(ids)) == len(ids) == 20
    counts = np.asarray(counts)
    assert counts.shape == (20, 2, 16, 5)
    assert (counts[..., 0] > 0).all() and (counts >= 0).all()
    assert np.array_equal(counts[..., 0], counts[..., 1:4].sum(-1))
    assert (counts[..., 4] <= counts[..., 3]).all()
    detail, models, tests = [], [], []
    for model, pair in zip(ids, counts):
        for side, rows in zip(("regular", "jitter"), pair):
            for subset, row in zip(SUBSETS, rows):
                label = "".join(str(i + 1) for i in subset)
                detail.append((model, side, len(subset), label, *row))
    fractions = counts[..., 1:4] / counts[..., :1]
    for level, ix, chance in (("six", slice(0, 1), 1 / 120), ("four", slice(1, 16), 1 / 6)):
        mean = fractions[:, :, ix].mean(axis=2)
        for j, measure in enumerate(("equiv", "reverse", "other")):
            values = mean[:, :, j]
            models.extend((level, measure, mid, *v) for mid, v in zip(ids, values))
            diff = values[:, 0] - values[:, 1]
            theory = chance if j < 2 else 1 - 2 * chance
            tests.append((level, measure, len(diff), theory, signed_p(diff), 100 * diff.mean()))
    summary = pd.DataFrame(tests, columns=["level", "measure", "n", "chance", "p", "difference_pp"])
    # All six condition contrasts belong to one family. Theory is a visual reference.
    summary["q"] = false_discovery_control(summary.p.to_numpy())
    return {
        "S1_counts": pd.DataFrame(detail, columns=[
            "model_id", "condition", "k", "positions", "n", *CLASSES, "tied"]),
        "S1_models": pd.DataFrame(models, columns=["level", "measure", "model_id", "regular", "jitter"]),
        "S1_tests": summary,
    }
