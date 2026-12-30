"""Statistics for paired observations across networks."""
import numpy as np


def sem(x):
    x = np.asarray(x)
    assert len(x) == 20
    return x.std(axis=0, ddof=1) / np.sqrt(len(x))


def signed_p(x, tol=1e-12):
    """Exact two-sided sign-flip p-value for differences or signed ranks."""
    x = np.asarray(x, float)
    assert x.ndim == 1 and 0 < len(x) <= 20 and np.isfinite(x).all()
    # Each sign pattern and its global reversal have the same absolute sum.
    sums = x[:1]
    for value in x[1:]:
        sums = np.concatenate((sums + value, sums - value))
    return np.mean(np.abs(sums) >= abs(x.sum()) - tol)
