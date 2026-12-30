"""Draw Figure 2 and Figure 2 supplement 1 from the supplied data."""
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "fig2"
OUT = BASE / "figs"

# Figure 2 labels.
MAIN_TITLES = ("Spontaneous activity", "Population trajectory")
ACCURACY_LABEL = "Accuracy (%)"
REGULARITY_LABEL = "Regularity"
GAIN_LABEL = "Accuracy gain (pp)"
IOI_LABEL = "Training IOI (ms)"
CONDITIONS = ("Rhythmic", "Arrhythmic")
TIMING_LABEL = "Regularity"
FIXATION_TIME = "Time from fixation onset (s)"
PERIOD_LABEL = "Period (ms)"
PERIOD_KEY = ("Spontaneous", "IOI")
EXAMPLE_LABEL = "Example model"

# Figure 2 supplement 1 labels.
STAGE_TITLES = ("Extended fixation", "Extended delay")
STAGES = ("Fixation", "Delay")
ENTRY_TIME = "Time from stage entry (s)"
EXT_TITLES = (
    "Perturbation trajectories",
    "Approximate Floquet multipliers",
    "Leading vector vs. tangent",
)
KICK_KEY = ("Reference", "Tangent (30%)", "Outward (30%)")
SHARED_AXES = ("Shared PC1", "Shared PC2")
SPECTRUM_AXES = ("Real part", "Imaginary part")
ANGLE_AXES = ("Cycle phase", "Angle (°)")
MEDIAN_LABEL = "Delay (median = {angle:.2f}°)"

# Labels and styles shared by both figures.
NEURON = "Neuron"
PC_LABELS = ("PC1", "PC2")
ACTIVITY = "h"
WIDTH = 170.0  # Layout coordinates are in mm from the top left.
MAIN_HEIGHT = 264 * 25.4 / 72  # Convert the 264 pt artboard height to mm.
LOWER_TOP = 53.7
EXT_HEIGHT = 109.5
DT = 0.01
BLUE, RED = "#2B6CB0", "#D64550"  # Rhythmic / Arrhythmic, as in Fig. 6
TEAL, VIOLET = "#167F78", "#7466AE"
STAGE = (TEAL, VIOLET)
KICKS = ("#283C52", "#009E73", "#D55E00")
GUIDE = "#CBD5E1"
FONTS = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(name for name in ("Arial", "Liberation Sans", "DejaVu Sans") if name in FONTS)
STYLE = {
    "mathtext.fontset": "custom",
    "mathtext.rm": FONT,
    "mathtext.it": FONT + ":italic",
    "mathtext.bf": FONT + ":bold",
    "mathtext.cal": FONT,
    "mathtext.tt": FONT,
    "mathtext.sf": FONT,
    "font.family": FONT,
    "font.size": 7,
    "axes.titlesize": 8,
    "axes.titleweight": "normal",
    "axes.labelsize": 7,
    "axes.labelpad": 2.2,
    "axes.linewidth": 0.7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.grid": False,
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "xtick.labelsize": 6.3,
    "ytick.labelsize": 6.3,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "legend.fontsize": 6.3,
    "legend.frameon": False,
    "legend.handlelength": 1.5,
    "legend.handletextpad": 0.4,
    "legend.columnspacing": 1.15,
    "legend.borderpad": 0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
}


def panel(fig, x, top, width, height):
    h = fig.get_figheight() * 25.4
    return fig.add_axes([x / WIDTH, 1 - (top + height) / h, width / WIDTH, height / h])


def label(fig, x, top, text, size=7, **kwargs):
    return fig.text(
        x / WIDTH,
        1 - top / (25.4 * fig.get_figheight()),
        text,
        fontsize=size,
        ha="center",
        va="center",
        **kwargs,
    )


def letter(fig, x, top, tag):
    fig.text(
        x / WIDTH, 1 - top / (25.4 * fig.get_figheight()), tag, fontsize=10.6, weight="bold", va="center"
    )


def legend(fig, x, top, handles, **kwargs):
    fig.legend(
        handles=handles,
        ncol=len(handles),
        loc="center",
        bbox_to_anchor=(x / WIDTH, 1 - top / (25.4 * fig.get_figheight())),
        **kwargs,
    )


def table(name):
    return pd.read_csv(DATA / (name + ".csv"), float_precision="round_trip")


def read_arrays(name):
    with np.load(DATA / (name + ".npz"), allow_pickle=False) as source:
        return dict(source)


def heatmap(axis, h, lo, hi, peak):
    image = axis.imshow(
        h.T,
        origin="lower",
        aspect="auto",
        cmap="magma",
        vmin=0,
        vmax=peak,
        interpolation="nearest",
        extent=(lo, hi, 0.5, h.shape[1] + 0.5),
    )
    axis.set(xticks=[], yticks=[1, 50, 100])
    axis.tick_params(labelsize=6, length=1.9, pad=1.6)
    return image


def colorbar(fig, image, x, top, height, *, show_title=True):
    scale = fig.colorbar(image, cax=panel(fig, x, top, 1.35, height))
    scale.set_ticks([0, 10, 20])
    if show_title:
        scale.ax.set_title(ACTIVITY, pad=2.8, fontsize=6.5, fontstyle="italic")
    scale.ax.tick_params(labelsize=5.8, pad=1.5, length=1.8)
    scale.outline.set_linewidth(0.5)


def behavior(fig):
    for x, tag in zip((0.94, 56.9, 113.1), "ABC"):
        letter(fig, x, 3.0, tag)
    a, b, c = [panel(fig, x, 4.95, 42.2, 32.85) for x in (11.7, 68.2, 123.9)]
    # A maps the lowest trial R to zero. B maps the first bin mean to zero.
    r_limits = (-0.10, 1.10)
    r_ticks = [0.0, 0.25, 0.5, 0.75, 1.0]
    r_labels = ["0.0", "0.25", "0.5", "0.75", "1.0"]

    def normalized_r(r, r_min):
        assert r_min < 1 and r.max() <= 1
        return (r - r_min) / (1 - r_min)

    # A uses all jittered schedules for the violin and 30 examples for the connecting lines.
    raw = read_arrays("timing")["jittered"]
    assert raw.shape == (6, 5, 800) and np.isfinite(raw).all()
    timing = normalized_r(raw, raw.min())
    a.set(
        xlim=(-0.59, 1.59),
        ylim=r_limits,
        xticks=[0, 1],
        xticklabels=CONDITIONS,
        ylabel=TIMING_LABEL,
    )
    a.set_yticks(r_ticks, r_labels)
    violin = a.violinplot(timing.ravel(), positions=[1], widths=0.84, bw_method=0.14, showextrema=False)
    violin["bodies"][0].set(facecolor=RED, edgecolor=RED, alpha=0.19, linewidth=0.75)
    examples = timing[:, :, 0].ravel()
    a.plot(
        [0, 1],
        np.stack([np.ones_like(examples), examples]),
        color=GUIDE,
        lw=0.5,
        alpha=0.7,
        zorder=1,
    )
    a.scatter(np.ones_like(examples), examples, s=6, fc="white", ec=RED, lw=0.55, zorder=2)
    for xpos, y, col in [(0, 1, BLUE), (1, timing.mean(), RED)]:
        a.plot([xpos - 0.225, xpos + 0.225], [y, y], lw=1.75, c=col, solid_capstyle="butt", zorder=3)

    accuracy = table("accuracy")
    # Match Fig. 4C. Only the last bin is rhythmic.
    r = normalized_r(accuracy.regularity, accuracy.regularity.iloc[0]).to_numpy()
    acc = accuracy.accuracy_pct.to_numpy()
    sem = accuracy.sem_pct.to_numpy()
    b.plot(r, acc, color=RED, lw=1.05)
    for ix, color, face in ((slice(None, -1), RED, "white"), (slice(-1, None), BLUE, BLUE)):
        b.errorbar(
            r[ix], acc[ix], yerr=sem[ix], fmt="o", color=color, mfc=face,
            ms=3.3, mew=0.8, capsize=1.55, elinewidth=0.75, zorder=3,
        )
    b.set(
        xlim=r_limits,
        ylim=(59, 101),
        yticks=[60, 70, 80, 90, 100],
        ylabel=ACCURACY_LABEL,
        xlabel=REGULARITY_LABEL,
    )
    b.set_xticks(r_ticks, r_labels)

    # C shows rhythmic accuracy minus mean accuracy across the five jitter levels.
    benefit = table("benefit")
    # The band is a pointwise confidence interval for the fitted mean.
    x, fit, lower, upper = table("confidence").to_numpy().T
    c.fill_between(x, lower, upper, color="#D9D9D9", lw=0, zorder=1)
    c.plot(x, fit, color="black", lw=0.85, zorder=2)
    assert len(benefit) == benefit.model.nunique() == 20
    # Only the markers are offset. The regression and correlation use the true IOIs.
    display_x = benefit.ioi_ms.astype(float).copy()
    for _, block in benefit.groupby("ioi_ms"):
        by_y = block.acc_gain_pp.sort_values()
        for j in np.flatnonzero(np.diff(by_y.to_numpy()) < 0.95):
            display_x.loc[by_y.index[j : j + 2]] += [-4.0, 4.0]
    c.scatter(
        display_x,
        benefit.acc_gain_pp,
        s=16,
        facecolor="#41464C",
        edgecolor="white",
        linewidth=0.45,
        zorder=3,
    )
    c.set(
        xticks=np.arange(250, 501, 50),
        yticks=np.arange(5, 26, 5),
        xlim=(232, 518),
        ylim=(4, 26),
        xlabel=IOI_LABEL,
        ylabel=GAIN_LABEL,
    )
    stats = json.loads((DATA / "behavior.json").read_text(encoding="utf-8"))
    r, p = stats["pearson_r"], stats["pearson_p"]
    stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
    stat_label = f"r = {r:.2f}, p = {p:.3g}  {stars}"
    c.text(0.095, 0.875, stat_label, va="center", transform=c.transAxes, fontsize=6.75)


def fixation_cycle(data):
    # Use the same PCA plane as Figure 2 supplement 1.
    plane = read_arrays("pca_plane")
    assert plane["model"].item() == data["model"].item()
    h = data["h_early"][:, 0]
    xy = (h[:, plane["pca_units"]] - plane["pca_center"]) @ plane["pca_basis"].T
    pc = data["pc1_early"][:, 0]
    # h contains post-update states. PC1 also includes the initial boundary.
    t = data["windows_s"][0, 0] + np.arange(1, len(pc)) * DT
    peaks = np.flatnonzero((pc[1:-1] > pc[:-2]) & (pc[1:-1] >= pc[2:]))
    lo, hi = peaks[1:3]
    assert hi - lo == plane["steps"].item()
    return h, xy, t, lo, hi, plane["pc_variance"]


def activity(fig, data):
    # D1 and D2 show the same complete peak-to-peak cycle.
    h, xy, t, lo, hi, variance = fixation_cycle(data)
    span = data["windows_s"][0]
    heat = panel(fig, 11.7, LOWER_TOP, 40.2, 17.1)
    image = heatmap(heat, h, *span, h.max())
    heat.set_ylabel(NEURON)
    colorbar(fig, image, 53.15, LOWER_TOP, 17.1, show_title=False)
    wave = panel(fig, 11.7, LOWER_TOP + 18.35, 40.2, 12.9)
    wave.set(
        xlim=span,
        ylim=(-27, 53),
        yticks=[-20, 0, 20],
        xticks=np.arange(20, 26),
        xlabel=FIXATION_TIME,
        ylabel=PC_LABELS[0],
    )
    wave.tick_params(axis="y", labelsize=5.8)
    wave.axhline(0, color=GUIDE, lw=0.55, zorder=0)
    wave.plot(t, xy[:, 0], lw=0.9, color="#79889A")
    cut = slice(lo, hi + 1)
    wave.axvspan(t[lo], t[hi], color="#D7F1EB", lw=0, zorder=0)
    wave.plot(t[cut], xy[cut, 0], color=TEAL, lw=1.3, zorder=3)
    wave.scatter(t[[lo, hi]], xy[[lo, hi], 0], s=10, fc=TEAL, ec="white", lw=0.4, zorder=4)
    wave.text((t[lo] + t[hi]) / 2, 42, f"{t[hi]-t[lo]:.2f} s", fontsize=5.55, ha="center", va="center")

    orbit = panel(fig, 68.2, LOWER_TOP, 42.2, 31.25)
    dy = 61 * 31.25 / 42.2
    orbit.set(
        xlim=(-26, 35),
        ylim=(1.5 - dy / 2, 1.5 + dy / 2),
        aspect="equal",
        xticks=np.arange(-20, 31, 10),
        yticks=np.arange(-20, 21, 10),
        xlabel=f"{PC_LABELS[0]} ({variance[0]:.1%})",
        ylabel=f"{PC_LABELS[1]} ({variance[1]:.1%})",
    )
    orbit.axhline(0, lw=0.5, color=GUIDE)
    orbit.axvline(0, lw=0.5, color=GUIDE)
    cycle = xy[cut]
    orbit.plot(*cycle.T, lw=1.3, color=TEAL)
    for i in (18, 71):
        orbit.annotate(
            "",
            xy=cycle[i + 2],
            xytext=cycle[i - 1],
            arrowprops=dict(
                arrowstyle="-|>", color=TEAL, mutation_scale=10, lw=1.1, shrinkA=0, shrinkB=0
            ),
        )
    orbit.scatter(*cycle[0], color=TEAL, s=20, lw=0.6, ec="white", zorder=3)


def periods(fig, df, model):
    # Convert the measured fixation periods to ms. The identity line uses the true training IOIs.
    plot = panel(fig, 123.9, LOWER_TOP, 42.2, 31.25)
    plot.set_yscale("log", base=2)
    yticks = [250, 500, 1000, 2000, 4000, 8000]
    plot.set(
        xlim=(230, 520),
        ylim=(200, 9600),
        xticks=np.arange(250, 501, 50),
        xlabel=IOI_LABEL,
        ylabel=PERIOD_LABEL,
    )
    plot.set_yticks(yticks, labels=yticks)
    plot.minorticks_off()
    ticks = np.sort(df.ioi_ms.unique())
    io = np.arange(ticks.min(), ticks.max() + 1)
    plot.plot(io, io, color=BLUE, lw=0.95)
    plot.scatter(ticks, ticks, marker="D", s=15, fc="white", ec=BLUE, lw=0.85, zorder=4)
    # Offset only overlapping markers in this panel. Calculate distances on the log axis in points.
    period_ms = 1000 * df.fixation_period_s
    display_x = df.ioi_ms.astype(float).copy()
    coords = plot.transData.transform(np.column_stack((display_x, period_ms))) * 72 / fig.dpi
    spacing_pt = 5.5
    dx = spacing_pt * np.ptp(plot.get_xlim()) / (plot.get_window_extent().width * 72 / fig.dpi)
    for _, block in df.groupby("ioi_ms"):
        idx = period_ms.loc[block.index].sort_values().index.to_numpy()
        for cluster in np.split(idx, 1 + np.flatnonzero(np.diff(coords[idx, 1]) > spacing_pt)):
            display_x.loc[np.sort(cluster)] += dx * (np.arange(len(cluster)) - (len(cluster) - 1) / 2)
    plot.scatter(display_x, period_ms, fc=TEAL, s=14, ec="white", lw=0.4, zorder=3)
    xx = display_x.loc[df.model == model.name].item()
    yy = 1000 * model.fixation_period_s
    plot.scatter(xx, yy, s=30, fc="none", ec="black", lw=0.65, zorder=4)
    legend(
        fig, 144.9, 49.5,
        [
            Line2D([], [], marker="o", ms=3.6, ls="none", color=TEAL, label=PERIOD_KEY[0]),
            Line2D(
                [], [],
                lw=0.95,
                marker="D",
                ms=3.1,
                color=BLUE,
                mfc="white",
                mew=0.8,
                label=PERIOD_KEY[1],
            ),
            Line2D([], [], marker="o", ls="none", ms=5, mfc="none", mec="black",
                   mew=0.65, label=EXAMPLE_LABEL),
        ],
        fontsize=6, handlelength=1.15, handletextpad=0.3, columnspacing=0.95,
    )


def draw_main(data):
    fig = plt.figure(figsize=(WIDTH / 25.4, MAIN_HEIGHT / 25.4))
    behavior(fig)
    for x, center, tag, title in zip((0.94, 56.9), (31.8, 89.3), ("D1", "D2"), MAIN_TITLES):
        letter(fig, x, 49.5, tag)
        label(fig, center, 49.5, title, 8)
    letter(fig, 113.1, 49.5, "E")
    df = table("frequencies")
    cohort = table("benefit")
    assert len(df) == df.model.nunique() == 20
    pd.testing.assert_series_equal(
        df.set_index("model").ioi_ms.sort_index(), cohort.set_index("model").ioi_ms.sort_index()
    )
    model = df.set_index("model").loc[data["model"].item()]
    assert model.ioi_ms == data["ioi_ms"].item()
    activity(fig, data)
    periods(fig, df, model)
    return fig


def extended_activity(fig, data):
    # A. Identical time scales in both stages, with the same h and PC1 limits.
    peak = max(data["h_early"].max(), data["h_late"].max())
    limit = 1.10 * max(abs(data["pc1_early"]).max(), abs(data["pc1_late"]).max())
    windows = data["windows_s"]
    spans = np.diff(windows).ravel()
    widths = 64.0 * spans / spans.sum()
    letter(fig, 0.94, 2.95, "A")
    for j, left in enumerate((11.7, 92.3)):
        label(fig, left + 34.3, 2.95, STAGE_TITLES[j], 8)
        for k, key in enumerate(("early", "late")):
            lo, hi = windows[k]
            x = left if not k else left + widths[0] + 4.6
            heat = panel(fig, x, 8.45, widths[k], 20.8)
            image = heatmap(heat, data["h_" + key][:, j], lo, hi, peak)
            strip = panel(fig, x, 30.75, widths[k], 11.6)
            strip.axhline(0, lw=0.55, color=GUIDE, zorder=0)
            pc = data["pc1_" + key][:, j]
            strip.plot(np.linspace(lo, hi, len(pc)), pc, color=STAGE[j], lw=1.0)
            strip.set(
                xlim=(lo, hi), ylim=(-limit, limit), xticks=np.arange(lo, hi + 1), yticks=(-20, 0, 20)
            )
            strip.tick_params(axis="y", labelsize=5.8)
            if k == 0:
                heat.set_ylabel(NEURON)
                strip.set_ylabel(PC_LABELS[0])
            else:
                heat.tick_params(left=False, labelleft=False)
                strip.tick_params(left=False, labelleft=False)
                strip.spines["left"].set_visible(False)
        label(fig, left + 34.3, 47.75, ENTRY_TIME, 7)
    colorbar(fig, image, 162.5, 8.45, 20.8)


def trajectory_axes(ax, coords):
    points = coords.reshape(-1, 2)
    mid = (points.min(axis=0) + points.max(axis=0)) / 2
    xspan, yspan = np.ptp(points, axis=0)
    ratio = 50.0 / 34.0
    half = 0.61 * max(xspan / ratio, yspan)
    ax.set(
        xlim=mid[0] + half * ratio * np.array([-1, 1]),
        ylim=mid[1] + half * np.array([-1, 1]),
        xlabel=SHARED_AXES[0],
        ylabel=SHARED_AXES[1],
        aspect="equal",
    )
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))


def perturbations(fig, data):
    # B. Phase-aligned trajectories. Delay markers sample every 200 ms.
    path = panel(fig, 11.7, 63.9, 50, 34)
    fix, delay = data["overlay"]
    trajectory_axes(path, data["overlay"])
    handles = []
    for i, name in enumerate(KICK_KEY):
        style = "--" if i == 2 else "-"
        path.plot(*fix[:, i].T, color=KICKS[i], lw=1.05, ls=style)
        path.plot(
            *delay[::20, i].T,
            color=KICKS[i],
            ls="none",
            marker="o",
            ms=3.1,
            mfc="white",
            mew=0.8,
            zorder=4,
        )
        handles.append(Line2D([], [], color=KICKS[i], lw=1.05, ls=style, label=name))
    legend(
        fig,
        36.7,
        59.4,
        [
            Line2D([], [], color="black", lw=1, label=STAGES[0]),
            Line2D([], [], mec="black", ls="none", marker="o", ms=3.1, mfc="white", label=STAGES[1]),
        ],
    )
    legend(fig, 36.7, 106.9, handles, fontsize=5.95, handlelength=1.45, columnspacing=0.95)


def multipliers(fig, data):
    # C. Eigenvalues of the ordered Jacobian product across one estimated cycle.
    spectrum = panel(fig, 73.4, 63.9, 34, 34)
    bound = 1.14
    for j, key in enumerate(("fixation", "delay")):
        roots = data[key + "_roots"]
        lead = roots[np.argmax(abs(roots))]
        bound = max(bound, abs(lead) * 1.1)
        style = (
            dict(marker="o", facecolors="none", edgecolors=STAGE[j])
            if j == 0
            else dict(marker="x", color=STAGE[j])
        )
        spectrum.scatter(roots.real, roots.imag, s=7.5, alpha=0.73, linewidths=0.52, **style)
        spectrum.scatter(lead.real, lead.imag, s=26, linewidths=0.95, zorder=4, **style)
    spectrum.add_patch(Circle((0, 0), 1, fill=False, ec="#7D8998", ls="--", lw=0.7, zorder=0))
    spectrum.axhline(0, color=GUIDE, lw=0.5, zorder=0)
    spectrum.axvline(0, color=GUIDE, lw=0.5, zorder=0)
    spectrum.set(
        xlim=(-bound, bound),
        ylim=(-bound, bound),
        xticks=(-1, 0, 1),
        yticks=(-1, 0, 1),
        xlabel=SPECTRUM_AXES[0],
        ylabel=SPECTRUM_AXES[1],
        aspect="equal",
    )
    legend(
        fig,
        90.4,
        59.4,
        [
            Line2D([], [], ls="none", marker=m, ms=3.6, color=c, mfc="white", mew=0.8, label=n)
            for m, c, n in zip(("o", "x"), STAGE, STAGES)
        ],
        handlelength=0.85,
    )


def tangent_angle(fig, data):
    # D. The final point repeats phase 0, so count it only once in the median.
    angle = panel(fig, 123.9, 63.9, 42.2, 34)
    degrees = data["angle_deg"]
    angle.plot(data["phase"], degrees, lw=0.95, color=STAGE[1])
    angle.axvline(data["kick_phase"].item(), color="#748397", ls=":", lw=0.8)
    label(fig, 145, 59.4, MEDIAN_LABEL.format(angle=np.median(degrees[:-1])), 6.4)
    angle.set(
        xlim=(0, 1),
        ylim=(0, max(1, degrees.max() * 1.1)),
        xticks=(0, 0.25, 0.5, 0.75, 1),
        xticklabels=("0.0", "0.25", "0.5", "0.75", "1.0"),
        xlabel=ANGLE_AXES[0],
        ylabel=ANGLE_AXES[1],
    )


def draw_extended(data):
    fig = plt.figure(figsize=(WIDTH / 25.4, EXT_HEIGHT / 25.4))
    extended_activity(fig, data)
    for x, center, tag, title in zip((0.94, 63.5, 115.2), (36.7, 90.4, 145), "BCD", EXT_TITLES):
        letter(fig, x, 54.0, tag)
        label(fig, center, 54.0, title, 8)
    perturbations(fig, data)
    multipliers(fig, data)
    tangent_angle(fig, data)
    return fig


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), dpi=400, metadata={"CreationDate": None})
    fig.savefig(OUT / (name + ".png"), dpi=400)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    data = read_arrays("oscillation")
    with mpl.rc_context(STYLE):
        save(draw_main(data), "fig2")
        save(draw_extended(data), "fig2-sup1")


if __name__ == "__main__":
    main()
