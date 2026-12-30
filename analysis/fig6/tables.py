"""Aggregate per-network measurements using model-level sign flips."""
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control as bh, linregress

from common import CACHE, DEST, order
from decay import fit, summarize
from inference import test
from analysis.stats import sem
from shuffle import DOSES

signals = ("Activity", "Efficacy")
N = len(order)
assert N == 20


def comparison(panel, contrast, x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    return dict(
        panel=panel,
        contrast=str(contrast),
        left=x.mean(),
        right=y.mean(),
        left_sem=sem(x),
        right_sem=sem(y),
        delta=d.mean(),
        p=test(d),
    )


def save(name, table, float_format=None):
    assert len(table) > 0 and not table.isna().any().any()
    table.to_csv(DEST / (name + ".csv"), index=False, float_format=float_format)


def ab_model(model):
    regressions = []
    points = []
    with np.load(CACHE / (model + "_AB.npz"), allow_pickle=False) as z:
        correct, R, plv, on, times = [z[k] for k in ("correct", "R", "plv", "on", "times")]
    assert correct.dtype == bool and correct.shape == (2, len(times), len(R), 6)
    assert np.all((R >= 0.5) & (R <= 1)) and (R == 1).sum() == 800
    assert plv.shape == (len(R), 5) and np.all((plv >= 0) & (plv <= 1 + 1e-9))
    ds = int(on[0, -1]) + 10
    assert np.all(on[:, -1] + 10 == ds)
    de = int(times[-1]) + 1
    ioi = int(model[6:9]) // 10
    for window, start, stop in [("W1", on, on + ioi), ("W2", on, ds), ("Delay", ds, de)]:
        mask = (times[:, None, None] >= start) & (times[:, None, None] < stop)
        assert (mask.sum(0) > 0).all()
        acc = (correct & mask).sum(1) / mask.sum(0)
        for panel in ["B2"] if window == "Delay" else ["A", "B1"]:
            for j, signal in enumerate(signals):
                x, y = (plv, acc[j, :, :-1]) if panel == "A" else (R, acc[j].mean(-1))
                key = dict(model_id=model, panel=panel, window=window, signal=signal)
                fitline = linregress(x.ravel(), y.ravel())
                regression = dict(**key, beta=fitline.slope)
                regressions.append(regression)
                if window == "W1":
                    continue
                regression.update(r=fitline.rvalue, intercept=fitline.intercept)
                edges = (
                    np.linspace(0, 1, 9)
                    if panel == "A"
                    else [0.5, 0.55, 0.65, 0.75, 0.85, 0.95, 1.0]
                )
                for b, (lo, hi) in enumerate(zip(edges, edges[1:])):
                    ok = (x >= lo) & ((x <= hi) if hi == 1 else (x < hi))
                    if ok.sum() >= 10:
                        points.append(dict(**key, bin=b, mean=y[ok].mean(), x=x[ok].mean()))
    return regressions, points


def c_model(model):
    with np.load(CACHE / (model + "_C.npz"), allow_pickle=False) as z:
        t, on, y = z["times"], z["on"], z["correct"]
    assert y.dtype == bool and y.shape == (2, 2, 1200, 6, len(t))
    # Count from the actual onset of each item through the last delay step.
    mask = t >= on[..., None]
    per_position = ((y & mask).sum(-1) / mask.sum(-1)).mean(2) * 100
    rows = []
    for j, signal in enumerate(signals):
        for i, (r, a) in enumerate(per_position[j].T):
            rows.append(
                dict(
                    model_id=model,
                    signal=signal,
                    position=i + 1,
                    rhy_pct=r,
                    arr_pct=a,
                    delta_pp=r - a,
                )
            )
    return rows


def abc_tables():
    reg, points, positions = [], [], []
    for model in order:
        r, b = ab_model(model)
        reg.extend(r)
        points.extend(b)
        positions.extend(c_model(model))
    rows = []
    for (panel, window, signal), g in pd.DataFrame(reg).groupby(["panel", "window", "signal"]):
        g = g.set_index("model_id").loc[order]
        row = dict(panel=panel, window=window, signal=signal, p=test(g.beta, True))
        if window != "W1":
            row.update(intercept=g.intercept.mean(), beta=g.beta.mean(), r=g.r.mean())
        rows.append(row)
    a = pd.DataFrame(rows)
    # The BH correction covers all ten tests, including the unplotted W1 slopes.
    assert len(a) == 10
    a["q"] = bh(a.p)
    save("ab_regressions", a[a.window != "W1"].drop(columns=["window", "p"]))
    rows = []
    for (panel, signal, b), g in pd.DataFrame(points).groupby(["panel", "signal", "bin"]):
        g = g.set_index("model_id").loc[order]
        y = g["mean"].to_numpy()
        rows.append(
            dict(
                panel=panel, signal=signal, bin=b, x=g.x.mean(), mean=y.mean(), sem=sem(y), n=len(y)
            )
        )
    save("ab_points", pd.DataFrame(rows))
    rows = []
    for (signal, position), g in pd.DataFrame(positions).groupby(["signal", "position"]):
        g = g.set_index("model_id").loc[order]
        r, a = g.rhy_pct.to_numpy(), g.arr_pct.to_numpy()
        rows.append(
            dict(
                signal=signal,
                position=position,
                rhy_pct=r.mean(),
                rhy_sem=sem(r),
                arr_pct=a.mean(),
                arr_sem=sem(a),
                p=test(g.delta_pp, True),
            )
        )
    c = pd.DataFrame(rows)
    c["q"] = c.groupby("signal").p.transform(bh)
    save("c_positions", c.drop(columns=["p"]))


def d_tables():
    blocks = []
    for name in signals:
        curves = {}
        for model in order:
            with np.load(CACHE / (model + "_D.npz"), allow_pickle=False) as data:
                z = data[name.lower()]
            assert z.shape == (6, 6, int(model[6:9]) - 10)
            curves[model] = z
        np.savez_compressed(DEST / f"decay_{name.lower()}.npz", **curves)
        blocks.append(fit(curves, order, name))
    fits = pd.concat(blocks, ignore_index=True)
    assert len(fits) == N * 2 * 6 * 2
    save("decay_fits", fits)
    save("decay_summary", summarize(fits, order))


def e_tables():
    frames = []
    for model in order:
        df = pd.read_csv(CACHE / (model + "_E.csv"))
        assert len(df) == 2 and df.model.eq(model).all() and set(df.group) == {"STF", "STD"}
        np.testing.assert_allclose(df.rhy_loss, df.raw_rhy - df.after_rhy)
        np.testing.assert_allclose(df.arr_loss, df.raw_arr - df.after_arr)
        np.testing.assert_allclose(df.delta, df.rhy_loss - df.arr_loss)
        frames.append(df)
    e = pd.concat(frames).rename(columns={"model": "model_id"})
    e["subtype"] = e.group.map(dict(STF="Facilitation", STD="Depression"))
    cols = "model_id subtype raw_rhy raw_arr after_rhy after_arr rhy_loss arr_loss delta".split()
    save("E_pairs", e[cols].sort_values(["model_id", "subtype"]))
    rows = []
    for label in ["Facilitation", "Depression"]:
        z = e[e.subtype == label].set_index("model_id").loc[order]
        rows.append(comparison("E_replay", label, z.rhy_loss, z.arr_loss))
    s = pd.DataFrame(rows)
    s["n"] = N
    s["q"] = bh(s.p)
    save("E_stats", s)


def f_model(model):
    with np.load(CACHE / (model + "_F.npz"), allow_pickle=False) as data:
        raw, out = data["raw"], data["out"]
    assert raw.shape == (6, 800, 2) and out.shape == (2, 4, 6, 12, 800, 2)
    assert np.isfinite(out).all() and np.isin(out[..., 0], [0, 1]).all()
    assert np.isfinite(raw).all() and np.isin(raw[..., 0], [0, 1]).all()

    def row(arm, pct, v):
        r = v[5]
        a = v[:5].mean(0)
        return dict(
            model_id=model,
            pct=pct,
            arm=arm,
            regular=100 * r[0],
            jitter=100 * a[0],
            gain=100 * (r[0] - a[0]),
            margin=r[1] - a[1],
        )

    rows = [row("baseline", 0, raw.mean(1, dtype=float))]
    post = out.mean(3, dtype=float).mean(3, dtype=float)
    for i, arm in enumerate(["h", "xu"]):
        for j, pct in enumerate(DOSES):
            rows.append(row(arm, pct, post[i, j]))
    return rows


def f_tables():
    f = pd.DataFrame([row for model in order for row in f_model(model)])
    f = f.sort_values(["pct", "arm", "model_id"])
    save("f_models", f, float_format="%.10g")
    rows = []
    for (pct, arm), g in f.groupby(["pct", "arm"]):
        g = g.set_index("model_id").loc[order]
        for metric in ["gain", "jitter", "margin", "regular"]:
            x = g[metric].to_numpy()
            rows.append(dict(pct=pct, arm=arm, metric=metric, mean=x.mean(), sem=sem(x)))
    save("f_summary", pd.DataFrame(rows))
    rows = []
    for panel, metric in [("F2", "gain"), ("F3", "margin")]:
        for dose in DOSES:
            z = f[f.pct == dose].pivot(index="model_id", columns="arm", values=metric).loc[order]
            if metric == "gain":
                # One correct response in 12 shuffles of 5 x 800 trials is 1/480 percentage points.
                np.testing.assert_allclose(z * 480, (z * 480).round(), rtol=0, atol=1e-5)
                z = (z * 480).round() / 480
            rows.append(comparison(panel, dose, z.h, z.xu))
    stats = pd.DataFrame(rows)
    stats["q"] = bh(stats.p)
    save("F_tests", stats)


def main():
    abc_tables()
    d_tables()
    e_tables()
    f_tables()


if __name__ == "__main__":
    main()
