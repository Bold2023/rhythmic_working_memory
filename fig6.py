"""Draw Figure 6 from the supplied decoding, decay and perturbation results."""
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, NullLocator
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "fig6"
OUTPUT = ROOT / "figs"
# Edit display labels here without changing the CSV field values.
TOP_TITLES = (None, "Sample period", "Delay period")
STATE_LABELS = ("Neuronal activity", "Synaptic efficacy")
DECAY_TITLES = ("Activity decay", "Efficacy decay")
CONDITIONS = ("Rhythmic", "Arrhythmic")
CHANCE_LABEL = "Chance"
PLV_LABEL = "PLV"
REGULARITY_LABEL = "Regularity (R)"
DECODING_LABEL = "Decoding accuracy (%)"
POSITION_LABEL = "Position"
TAU_LABEL = "Fitted τ (s)"
LOSS_LABEL = "Accuracy loss (pp)"
SYNAPSE_LABELS = ("Facilitation", "Depression")
RESPONSE_LABEL = "Response accuracy (%)"
BENEFIT_LABELS = ("ΔAccuracy (pp)", "ΔMargin\n(logit)")
UNITS_LABEL = "Selected units (%)"
SHUFFLE_LABELS = ("Baseline", "Shuffle h", "Shuffle x and u")
SPLIT_LABELS = ("F1 left", "F1 right")

# These keys must match the signal names and shuffle percentages in the data.
SIGNALS = ("Activity", "Efficacy")
DOSES = (0, 15, 30, 50, 100)
ACT, EFF = "#2A9D8F", "#E76F51"
RHY, ARR, REF = "#2B6CB0", "#D64550", "#939DA9"
INK, BASE = "#000000", "#76899E"
WIDTH, HEIGHT = 170, 427.665 * 25.4 / 72
# Layout coordinates are in mm from the top left.
THREE_X = (11.7, 68.2, 123.9)
FOUR_X = (11.7, 53.25, 94.8, 136.35)
PANEL_LEFT = {
    "A": 0.94,
    "B1": 56.9,
    "B2": 113.1,
    "C1": 0.94,
    "C2": 42.7,
    "D1": 84.25,
    "D2": 125.8,
    "E": 0.94,
    "F1": 56.9,
    "F2": 113.1,
    "F3": 113.1,
}


def style():
    families = {font.name for font in font_manager.fontManager.ttflist}
    face = next(name for name in ("Arial", "Liberation Sans", "DejaVu Sans") if name in families)
    mpl.rcParams.update(
        {
            "font.family": face,
            "font.size": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "axes.titlesize": 8,
            "axes.titleweight": "normal",
            "axes.labelsize": 7,
            "axes.labelpad": 2.2,
            "axes.linewidth": 0.7,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "legend.frameon": False,
            "legend.fontsize": 6.4,
            "legend.borderpad": 0,
            "legend.handlelength": 1.6,
            "legend.columnspacing": 1.2,
            "legend.handletextpad": 0.4,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.unicode_minus": True,
            **{
                axis + "tick." + key: value
                for axis in ("x", "y")
                for key, value in [
                    ("labelsize", 6.3),
                    ("major.size", 2.4),
                    ("major.width", 0.65),
                    ("major.pad", 2),
                    ("direction", "out"),
                    ("color", INK),
                ]
            },
        }
    )


def table(name):
    return pd.read_csv(DATA / (name + ".csv"))


def stars(q):
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else "n.s."


def probability(key, value):
    return f"{key} < 0.001" if value < 0.001 else f"{key} = {value:.3g}"


def axis_mm(fig, x, top, width, height):
    return fig.add_axes([x / WIDTH, 1 - (top + height) / HEIGHT, width / WIDTH, height / HEIGHT])


def title(ax, label, heading=None):
    box = ax.get_position()
    y = box.y1 + (2.35 if label in ("A", "B1", "B2", "C1", "C2", "D1", "D2") else 3.05) / HEIGHT
    fig = ax.figure
    fig.text(PANEL_LEFT[label] / WIDTH, y, label, fontsize=10.6, weight="bold", va="center")
    narrow = label in ("C1", "C2", "D1", "D2")
    if heading:
        fig.text((box.x0 + box.x1) / 2, y, heading, fontsize=7.65 if narrow else 8, ha="center", va="center")
    if narrow:
        ax.tick_params(labelsize=6, length=2.0, pad=1.65)


def legend(fig, x, top, handles, **kwargs):
    fig.legend(
        handles=handles,
        ncol=len(handles),
        loc="center",
        bbox_to_anchor=(x / WIDTH, 1 - top / HEIGHT),
        **kwargs,
    )


def regression(ax, panel, heading, dots, fits):
    title(ax, panel, heading)
    for j, (signal, col) in enumerate(zip(SIGNALS, (ACT, EFF))):
        d = dots[(dots.panel == panel) & (dots.signal == signal)].sort_values("bin")
        r = fits.loc[panel, signal]
        x = np.array([d.x.min(), d.x.max()])
        ax.plot(x, 100 * (r.intercept + r.beta * x), color=col, lw=0.95)
        ax.errorbar(
            d.x,
            100 * d["mean"],
            100 * d["sem"],
            color=col,
            fmt="os"[j],
            ms=3.2,
            mew=0.8,
            elinewidth=0.75,
            capsize=1.5,
        )
        # Report the BH-adjusted q value from the regression table.
        y = 0.947 - 0.107 * j
        ax.plot(0.035, y, marker="os"[j], ms=2.65, mew=0.6, color=col, transform=ax.transAxes)
        ax.text(
            0.068,
            y,
            f"β = {r.beta:+.2f}, r = {r.r:+.2f}, {probability('q',r.q)}",
            fontsize=5.65,
            va="center",
            transform=ax.transAxes,
        )
    lo, hi = ax.get_ylim()
    ax.set_ylim(max(0, lo - 1), hi + (hi - lo) * 0.38)
    ax.set_xlabel(PLV_LABEL if panel == "A" else REGULARITY_LABEL)
    ax.set_ylabel(DECODING_LABEL)
    lo, hi = ax.get_ylim()
    ticks = MaxNLocator(5).tick_values(lo, hi)
    ax.set_yticks(ticks[(lo <= ticks) & (ticks <= min(100, hi))])
    if panel == "A":
        ax.set_xlim(0, 1)
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    elif panel in ("B1", "B2"):
        # Only the tick labels are rescaled. Points and fits use raw R.
        assert len(d) == 6 and np.all(np.diff(d.x.to_numpy()) > 0)
        ax.set_xlim(0.478, 1.024)
        ax.set_xticks([0.525, 0.64375, 0.7625, 0.88125, 1], ["0.0", "0.25", "0.5", "0.75", "1.0"])


def serial(ax, index, data):
    title(ax, f"C{index+1}", STATE_LABELS[index])
    d = data[data.signal == SIGNALS[index]].sort_values("position")
    for k, (key, color) in enumerate([("rhy", RHY), ("arr", ARR)]):
        ax.errorbar(
            d.position,
            d[key + "_pct"],
            d[key + "_sem"],
            fmt="o",
            ms=3.1,
            mew=0.8,
            color=color,
            mfc="white" if k else color,
            ls="--" if k else "-",
            capsize=1.4,
            lw=1.0,
            elinewidth=0.7,
        )
    for r in d.itertuples():
        ax.text(
            r.position,
            max(r.rhy_pct + r.rhy_sem, r.arr_pct + r.arr_sem) + 2,
            stars(r.q),
            ha="center",
            fontsize=6.4,
        )
    ax.axhline(12.5, color=REF, lw=0.7, ls="--")
    ax.set(
        xlim=(0.45, 6.55),
        xticks=range(1, 7),
        xlabel=POSITION_LABEL,
        ylabel=DECODING_LABEL,
        ylim=(8, 108 if index else 85),
        yticks=[12.5, 25, 50, 75] + ([100] if index else []),
    )
    ax.yaxis.set_major_formatter("{x:g}")


def violin(ax, values, summary, x, col, side="both"):
    y = values.to_numpy()
    assert len(y) == N
    (body,) = ax.violinplot([y], positions=[x], widths=0.39, showextrema=False)["bodies"]
    # Restrict each half of a split violin while supporting older Matplotlib releases.
    if side != "both":
        for path in body.get_paths():
            xx = path.vertices[:, 0]
            xx[:] = np.minimum(xx, x) if side == "low" else np.maximum(xx, x)
    body.set_alpha(None)
    body.set_facecolor(to_rgba(col, 0.2 if side == "high" else 0.55))
    body.set_edgecolor(to_rgba(col, 0.96))
    body.set_linewidth(0.5)
    dx = {"low": -0.080, "high": 0.080, "both": 0}[side]
    ax.errorbar(
        x + dx,
        summary["mean"],
        summary["sem"],
        fmt="o",
        ms=1.9,
        mfc="white" if side == "high" else INK,
        color=INK,
        lw=0.6,
        capsize=0.8,
        mew=0.56,
        zorder=4,
    )


def delay(a, b, c, data):
    stats = table("f_summary").set_index(["pct", "arm", "metric"]).sort_index()
    for ax, limits, ticks, ref in [
        (a, (32, 102), [40, 50, 60, 70, 80, 90, 100], None),
        (b, (-2, 26), [0, 10, 20], 0),
        (c, (-0.65, 4.15), [0, 1, 2, 3], 0),
    ]:
        ax.set(xticks=np.arange(5), xticklabels=DOSES, xlim=(-0.49, 4.49), ylim=limits, yticks=ticks)
        ax.tick_params(labelsize=6.45)
        if ref is not None:
            ax.axhline(ref, color=REF, ls="--", lw=0.7, zorder=0)
    for j, pct in enumerate(DOSES):
        for i, arm in enumerate(("h", "xu") if pct else ("baseline",)):
            x = j + (i - 0.5) * 0.44 if pct else j
            col = (ACT, EFF)[i] if pct else BASE
            rows = data[(data.pct == pct) & (data.arm == arm)]
            for ax, key, side in [
                (a, "regular", "low"),
                (a, "jitter", "high"),
                (b, "gain", "both"),
                (c, "margin", "both"),
            ]:
                violin(ax, rows[key], stats.loc[pct, arm, key], x, col, side)
    a.set_ylabel(RESPONSE_LABEL, fontsize=7)
    b.set_ylabel(BENEFIT_LABELS[0], fontsize=6.4)
    c.set_ylabel(BENEFIT_LABELS[1], fontsize=6.4, linespacing=1.45)
    for ax in (a, c):
        ax.set_xlabel(UNITS_LABEL, fontsize=7)


decay_fits = table("decay_fits")
models = sorted(decay_fits.model_id.unique())
N = len(models)
assert N == 20


style()


def bracket(ax, x, y, h, label, width=0.22):
    ax.plot([x - width, x - width, x + width, x + width], [y - h, y, y, y - h], lw=0.55, color="k")
    ax.text(x, y + 0.24 * h, label, fontsize=5.8, va="bottom", ha="center", linespacing=1.35)


def panelD(ax, index, fits, stats):
    signal = SIGNALS[index]
    title(ax, f"D{index+1}", DECAY_TITLES[index])
    ax.set_yscale("log")
    whiskers = []
    comparisons = stats[stats.signal == signal].sort_values("position")
    assert list(comparisons.position) == list(range(1, 7))
    for r in comparisons.itertuples():
        pos = r.position
        ax.text(
            pos,
            0.95,
            stars(r.q),
            fontsize=6.4,
            ha="center",
            va="center",
            transform=ax.get_xaxis_transform(),
        )
        z = fits[(fits.signal == signal) & (fits.position == pos)]
        pair = z.pivot(index="model_id", columns="condition", values="tau_s").loc[models]
        for i, (cond, color) in enumerate([("Rhy", RHY), ("Arr", ARR)]):
            y = pair[cond].to_numpy()
            bp = ax.boxplot(
                y,
                positions=[pos + (i - 0.5) * 0.42],
                widths=0.34,
                manage_ticks=False,
                patch_artist=True,
                showfliers=False,
                boxprops=dict(facecolor=color, alpha=0.84, ec=color, lw=0.6),
                medianprops=dict(color="white", lw=0.85),
                capprops=dict(color=color, lw=0.7),
                whiskerprops=dict(color=color, lw=0.7),
            )
            whiskers.extend(float(w.get_ydata()[-1]) for w in bp["whiskers"])
    lo = 0.83 * min(whiskers)
    hi = lo * (max(whiskers) / lo) ** 1.23
    if index == 1:
        lo = min(lo, 1.0)  # Include the 1 s tick on D2's log axis.
    ticks = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20] if not index else [0.5, 1, 5, 20, 100]
    ax.set(
        xlim=(0.45, 6.55),
        xticks=range(1, 7),
        xlabel=POSITION_LABEL,
        ylabel=TAU_LABEL,
        yticks=[v for v in ticks if lo <= v <= hi],
        ylim=(lo, hi),
    )
    ax.yaxis.set_major_formatter("{x:g}")
    ax.yaxis.set_minor_locator(NullLocator())


def panelE(ax):
    title(ax, "E")
    ax.set(xticks=[0, 1], xticklabels=SYNAPSE_LABELS, ylabel=LOSS_LABEL, xlim=(-0.5, 1.5))
    lo, hi = (
        min(0, e[["rhy_loss", "arr_loss"]].min().min() - 3),
        e[["rhy_loss", "arr_loss"]].max().max() + 18,
    )
    ax.set_ylim(lo, hi)
    for i, s in enumerate(["Facilitation", "Depression"]):
        z = e[e.subtype == s].sort_values("model_id")
        assert z.model_id.tolist() == models
        r = et[(et.contrast == s) & (et.panel == "E_replay")].iloc[0]
        offset = np.random.default_rng(801 + i).uniform(-0.052, 0.052, N)
        for dx, a, b in zip(offset, z.rhy_loss, z.arr_loss):
            ax.plot(
                [i - 0.19 + dx, i + 0.19 + dx], [a, b], lw=0.42, color="#CBD5E1", alpha=0.7, zorder=1
            )
        for j, (y, color, side) in enumerate([(z.rhy_loss, RHY, "left"), (z.arr_loss, ARR, "right")]):
            x = i - 0.19 + 0.38 * j
            v = ax.violinplot(y, positions=[x], widths=0.34, showextrema=False)["bodies"][0]
            v.set_facecolor(color)
            v.set_alpha(0.19)
            ax.scatter(
                x + offset,
                y,
                s=5.5,
                facecolor="white" if j else color,
                edgecolor=color,
                lw=0.55,
                zorder=3,
            )
            ax.errorbar(x, r[side], r[side + "_sem"], fmt="ko", ms=2.7, capsize=2, lw=0.75, zorder=4)
        bracket(
            ax, i, hi - 12, 1.8, f"Δ = {r.delta:+.1f} pp\n{probability('p',r.p)}  {stars(r.q)}", 0.19
        )


def draw(name):
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4))

    # A, B1, B2. The fit lines and markers share the same horizontal scale.
    fits = table("ab_regressions").set_index(["panel", "signal"]).sort_index()
    dots = table("ab_points")
    for x, panel, heading in zip(THREE_X, ("A", "B1", "B2"), TOP_TITLES):
        ax = axis_mm(fig, x, 5.35, 42.2, 31.4)
        regression(ax, panel, heading, dots, fits)
    legend(
        fig,
        85,
        45.93,
        [
            Line2D([], [], color=color, marker=mk, ls="-", lw=0.95, ms=3.2, label=lab)
            for color, mk, lab in zip((ACT, EFF), "os", STATE_LABELS)
        ],
    )

    # C1–D2. All four data axes have exactly the same width and height.
    middle = [axis_mm(fig, x, 52.86, 29.75, 29.7) for x in FOUR_X]
    for i in range(2):
        serial(middle[i], i, table("c_positions"))
        panelD(middle[i + 2], i, decay_fits, decay_summary)
    legend(
        fig,
        85,
        91.2,
        [
            Line2D([], [], color=RHY, ls="-", marker="o", ms=3.1, lw=1, label=CONDITIONS[0]),
            Line2D(
                [], [], color=ARR, ls="--", marker="o", ms=3.1, lw=1, mfc="white", label=CONDITIONS[1]
            ),
            Line2D([], [], color=REF, ls="--", lw=0.75, label=CHANCE_LABEL),
        ],
    )

    # E and F. The split halves in F1 encode rhythmic and arrhythmic trials.
    panelE(axis_mm(fig, THREE_X[0], 98.61, 42.2, 40.8))
    a = axis_mm(fig, THREE_X[1], 98.61, 42.2, 40.8)
    b = axis_mm(fig, THREE_X[2], 98.61, 42.2, 15.4)
    c = axis_mm(fig, THREE_X[2], 124.01, 42.2, 15.4)
    delay(a, b, c, f_models)
    for ax, panel in zip((a, b, c), ("F1", "F2", "F3")):
        title(ax, panel)
        if panel != "F1":
            tests = ft[ft.panel == panel].sort_values("contrast")
            assert tuple(tests.contrast) == DOSES[1:]
            for j, r in enumerate(tests.itertuples(), 1):
                bracket(ax, j, 16.4 if ax == b else 3.0, 1.45 if ax == b else 0.23, stars(r.q))
    handles = [
        Patch(fc=color, alpha=0.72, label=lab) for color, lab in zip((BASE, ACT, EFF), SHUFFLE_LABELS)
    ]
    handles += [
        Line2D(
            [], [], ls="none", color=INK, marker="o", mfc=color, ms=3.15, label=f"{side} · {condition}"
        )
        for color, side, condition in zip((INK, "white"), SPLIT_LABELS, CONDITIONS)
    ]
    legend(fig, 85, 148.50, handles, fontsize=6.35, handlelength=1.2, columnspacing=1.3)
    # All data lie inside the axes. Disabling clipping keeps the PDF easier to edit.
    for ax in fig.axes:
        for artist in [*ax.lines, *ax.patches, *ax.collections]:
            artist.set_clip_on(False)
    fig.savefig(OUTPUT / (name + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(OUTPUT / (name + ".png"), dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    decay_summary = table("decay_summary")
    assert decay_fits.cap_s.eq(120).all() and decay_summary.cap_s.eq(120).all()
    assert len(decay_fits) == 24 * N and len(decay_summary) == 12
    assert not decay_fits.duplicated(["model_id", "signal", "position", "condition"]).any()
    e = table("E_pairs")
    et = table("E_stats")
    ft = table("F_tests")
    f_models = table("f_models")
    assert len(et) == 2 and len(ft) == 8
    draw("fig6")
