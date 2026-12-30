"""Fit the time constants shown in Figure 6D and compare paired conditions."""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import false_discovery_control

from inference import test

CAP_S = 120


def exponential(t, a, tau):
    return 0.125 + a * np.exp(-t / tau)


def fit(curves, ids, signal):
    rows = []
    assert sorted(curves) == ids
    for key in ids:
        a = curves[key].astype(float)
        assert a.shape[:2] == (6, 6) and a.ndim == 3 and np.isfinite(a).all()
        np.testing.assert_allclose(800 * a, (800 * a).round(), rtol=0, atol=0.0001)
        t = np.arange(a.shape[2]) * 0.01
        for i in range(6):
            for name, y in (("Rhy", a[0, i]), ("Arr", a[1:, i].mean(0))):
                amp, tau = curve_fit(
                    exponential,
                    t,
                    y,
                    p0=(0.8, 4),
                    bounds=([0, 0.001], [np.inf, CAP_S]),
                    max_nfev=5000,
                    ftol=1e-12,
                    gtol=1e-12,
                    xtol=1e-12,
                )[0]
                rows.append(
                    dict(
                        model_id=key,
                        signal=signal,
                        position=i + 1,
                        condition=name,
                        cap_s=CAP_S,
                        duration_s=len(t) * 0.01,
                        A=amp,
                        tau_s=tau,
                        bound=tau >= CAP_S - 0.001,
                    )
                )
    return pd.DataFrame(rows)


def summarize(fits, models):
    n = len(models)
    rows = []
    assert fits.cap_s.eq(CAP_S).all()
    for (sig, pos), sub in fits.groupby(["signal", "position"]):
        table = sub.pivot(index="model_id", columns="condition", values="tau_s").loc[models]
        x, y = table.Rhy.to_numpy(), table.Arr.to_numpy()
        d = x - y
        p = test(d)
        rows.append(
            dict(
                signal=sig,
                position=pos,
                cap_s=CAP_S,
                n=n,
                Rhy_mean=x.mean(),
                Arr_mean=y.mean(),
                delta=d.mean(),
                p=p,
            )
        )
    out = pd.DataFrame(rows)
    out["q"] = out.groupby("signal").p.transform(false_discovery_control)
    return out
