"""Treat each trained model as one independent unit in Figure 6."""
import numpy as np
from scipy.stats import rankdata
from analysis.stats import signed_p


def test(x, signed=False):
    """Run an exact two-sided sign-flip test on paired differences or signed ranks."""
    x = np.asarray(x, float)
    assert x.shape == (20,) and np.isfinite(x).all()
    if signed:
        x = x.round(12)
        sel = x != 0
        x[sel] = np.sign(x[sel]) * rankdata(abs(x[sel]))
    tol = 1e-12 * max(1, abs(x).sum()) if signed else 1e-10
    return signed_p(x, tol=tol)
