"""Draw Figure 4 and Figure 4--figure supplement 1 using the supplied tables and precomputed statistics."""

from matplotlib.transforms import Bbox
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib.colors import ListedColormap
from matplotlib.patches import Ellipse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "figs"
DATA = BASE / "data" / "fig4"
FAMILY = next(
    (
        n
        for n in ("Arial", "Liberation Sans")
        if any(f.name == n for f in font_manager.fontManager.ttflist)
    ),
    "DejaVu Sans",
)


def table(name):
    return pd.read_csv(DATA / (name + ".csv"), float_precision="round_trip")


RHYTHMIC = "#2B6CB0"
ARRHYTHMIC = "#D64550"
INK = "#000000"
MUTED = "#000000"
OKABE_ITO = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#222222")


def apply_style():
    mpl.rcParams.update(
        {
            "font.family": FAMILY,
            "font.size": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "axes.titleweight": "normal",
            "axes.titlepad": 6,
            "axes.linewidth": 0.7,
            "axes.titlecolor": INK,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "lines.linewidth": 1.2,
            "legend.frameon": False,
            "legend.fontsize": 7,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 400,
            "axes.unicode_minus": True,
        }
    )


NAMES = ("Position", "Interval", "Direction")
COLUMN_TITLES = ("Position", "Interval", "Direction")
STATE_TITLES = ("Neuronal activity", "Synaptic efficacy")
TICK_LABELS = ("0.0", "0.25", "0.5", "0.75", "1.0")
XLABEL_R = "Regularity"
PAIR_NAMES = ("P–P", "I–I", "D–D", "P–I", "P–D", "I–D")
PROC = ("Hilbert evoked power", "Inter-trial Hilbert PLV")
RHY, ARR, REF = RHYTHMIC, ARRHYTHMIC, "#94A3B8"
COLORS = RHY, ARR


def size(height):
    return plt.figure(figsize=(170 / 25.4, height / 25.4))


def stars(q):
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""


def points(ax, x, y, e, side, line=True, marker="o", alpha=1):
    color = COLORS[side]
    ax.errorbar(
        x,
        y,
        yerr=e,
        fmt=marker + "-" if line else marker,
        color=color,
        mfc=color if side == 0 else "white",
        mew=0.8,
        ms=3.1,
        lw=0.85,
        capsize=1.35,
        elinewidth=0.75,
        alpha=alpha,
        zorder=3,
    )


def violin(ax, j, x, mean, error, dense=False):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if not len(x):
        return
    if len(x) > 1 and np.ptp(x) > 0:
        b = ax.violinplot(
            x, positions=[j], widths=0.63, showextrema=False, bw_method=0.56
        )["bodies"][0]
        b.set(facecolor=RHY, edgecolor="none", alpha=0.20, zorder=0)
    jitter = np.random.default_rng(60 + int(j)).uniform(-0.145, 0.145, len(x))
    ax.scatter(j + jitter, x, s=1.55 if dense else 17, color=RHY, edgecolors="none",
               alpha=0.32 if dense else 0.62, zorder=3)
    ax.hlines(mean, j - 0.16, j + 0.16, color=INK, lw=1.1 if dense else 1.55, zorder=5)
    ax.errorbar(j, mean, yerr=error, fmt="none", color=INK,
                capsize=1.2 if dense else 2.1, lw=0.65 if dense else 1, zorder=4)


def colorbar(fig, ax, mesh, text):
    bar = fig.colorbar(mesh, cax=ax)
    bar.set_label(text, size=6.2, labelpad=3)
    bar.outline.set_linewidth(0.55)
    bar.ax.tick_params(labelsize=5.7, pad=1.7, length=2)
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    bar.solids.set_linewidth(0.32)
    return bar


heat_width, heat_height = 37.2, 26.0  # mm
heat_base, heat_gap = 107.5506, 9.6
fig_height = heat_base + 2 * heat_height + heat_gap + 10.003
MID_LABEL_PAD = 4.59  # mm above the B–C axes
GEOM_LABEL_Y = 62.23
GEOM_ROWS = (36.73, 10.72)
GEOM_LEGEND_Y = 3.62
# Match the six onset colors in Figure 3.
onset_colors = ("#596E81", "#244B74", "#7570B3", "#16778B", "#2A9D8F", "#B64D3A")


def at(fig, x, y, **kwargs):
    return fig.text(x / 170, y / fig_height, **kwargs)


def axis_mm(fig, x, y, w, h, **kwargs):
    return fig.add_axes([x / 170, y / fig_height, w / 170, h / fig_height], **kwargs)


def heading(fig, x, y, letter):
    at(fig, x, y, s=letter, fontsize=10.6, fontweight="bold", va="center")


def stat_label(q):
    return stars(q) or "n.s."


def p_label(row):
    # Show the unadjusted p value and use the BH-adjusted q value for stars.
    p = "< 0.001" if row["p"] < 0.001 else f'= {row["p"]:.3g}'
    return f'p {p}  {stat_label(row["q"])}'


def correlation(row):
    return f'ρ = {row["rho"]:.2f}, {p_label(row)}'.replace("-", "−")


def panel_a(fig, data):
    assert data.heat.shape == (2, 3, 8, 8)
    np.testing.assert_array_equal(data.eta_edges, np.linspace(0, 1, 9))
    heading(fig, 0.94, fig_height - 2.753, "A")
    arrow = dict(arrowstyle="-|>", color=INK, lw=0.4, mutation_scale=5, shrinkA=0, shrinkB=0)
    for j, values in enumerate(data.heat):
        y = heat_base + (1 - j) * (heat_height + heat_gap)
        mat = np.log10(np.maximum(values, 1e-12)) if j == 0 else values
        vmin, vmax = mat.min(), mat.max()
        at(
            fig, 2.8, y + heat_height / 2, s=("Power", "PLV")[j],
            ha="center", va="center", rotation=90, fontsize=8, fontweight="bold",
        )
        for k, name in enumerate(NAMES):
            ax = axis_mm(fig, (15.6, 66.9, 118.2)[k], y, heat_width, heat_height)
            mesh = ax.pcolormesh(
                np.arange(9) - 0.5,
                data.eta_edges,
                mat[k],
                cmap=("magma", "viridis")[j],
                vmin=vmin,
                vmax=vmax,
                edgecolors="face",
                linewidth=0.28,
                antialiased=False,
            )
            ax.spines[:].set_visible(True)
            ax.spines[:].set_linewidth(0.6)
            ax.set(xlim=(-0.5, 7.5), ylim=(0, 1))
            # Heatmap ticks mark bin edges, as in Figure 3B.
            ax.set_xticks(np.linspace(-0.5, 7.5, 5), TICK_LABELS)
            ax.set_yticks(data.eta_edges[::2], TICK_LABELS)
            ax.tick_params(labelsize=6, length=2.6, pad=2)
            if k == 0:
                ax.set_ylabel("Selectivity (η²)", fontsize=7, labelpad=2.5)
            if j == 0:
                ax.set_title(COLUMN_TITLES[k], fontsize=8, pad=14.5)
            else:
                ax.set_xlabel(XLABEL_R, fontsize=7, labelpad=2.1)
            r, e = [
                next(
                    v
                    for v in data.rates
                    if (v["estimator"], v["feature"], v["scope"], v["axis"])
                    == (PROC[j], name, "All trials", axis)
                )
                for axis in ("R", "eta")
            ]
            arrow_y = 1 + 0.74 / heat_height
            ax.annotate("", (0.9, arrow_y), (0.1, arrow_y), xycoords="axes fraction",
                        arrowprops=arrow, annotation_clip=False)
            ax.annotate("", (1.02, 0.9), (1.02, 0.1), xycoords="axes fraction",
                        arrowprops=arrow, annotation_clip=False)
            style = dict(transform=ax.transAxes, ha="center", va="center", fontsize=5.1)
            ax.text(0.5, 1 + 2.31 / heat_height, correlation(r), **style)
            ax.text(1.062, 0.5, correlation(e), rotation=90, **style)
        bar = colorbar(fig, axis_mm(fig, 160.6, y, 1.85, heat_height), mesh, "")
        bar.set_ticks([x for x in (-0.8, -0.4, 0, 0.4) if vmin <= x <= vmax]
                      if j == 0 else (0.65, 0.75, 0.85))
        if j == 0:
            bar.ax.set_title("log10", fontsize=5.6, pad=3)


def draw_matrices(fig, m, base, h):
    mask = m["active"]
    values = m["matrices"][:, mask][:, :, mask]
    ordering_matrix = values.mean(0)
    np.fill_diagonal(ordering_matrix, np.nan)
    groups = m["subgroup"][mask]
    ix = np.lexsort((np.flatnonzero(mask), -np.nanmean(ordering_matrix, axis=1), groups))
    cuts = np.cumsum(np.bincount(groups, minlength=4))[:-1]
    n = len(ix)
    with np.load(DATA / "B_delta.npz") as stats:
        np.testing.assert_array_equal(stats["units"], np.flatnonzero(mask))
        delta = stats["delta"]
    assert delta.shape == (n, n)
    span = 0.2
    div = plt.get_cmap("RdBu_r")(np.linspace(0, 1, 257))
    div[128] = [1, 1, 1, 1]
    cmap = ListedColormap(div)
    cmap.set_bad("#A8B1BC")
    heading(fig, 0.94, base + h + MID_LABEL_PAD, "B")
    x = 5.25
    ax = axis_mm(fig, x, base, h, h)
    tile = ax.pcolormesh(
        np.arange(n + 1), np.arange(n + 1), delta[np.ix_(ix, ix)],
        cmap=cmap, norm=TwoSlopeNorm(0, -span, span),
        edgecolors="face", linewidth=0.085, antialiased=False,
    )
    ax.set(xlim=(0, n), ylim=(n, 0), aspect="equal", xticks=[], yticks=[])
    ax.spines[:].set_visible(True)
    ax.spines[:].set_linewidth(0.45)
    ax.set_title("ΔCoherence", fontsize=6.6, pad=4, color=INK)
    for b in cuts:
        for fn in (ax.axvline, ax.axhline):
            fn(b, color="white", lw=0.55)
            fn(b, color="#333C46", lw=0.43, ls=(0, (2.2, 1.8)))
    edges = np.r_[0, cuts, n]
    for g, group in enumerate(("P", "I", "D", "Other")):
        center = (edges[g] + edges[g + 1]) / 2
        ax.text(center, -0.055, group, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=5.5)
        ax.text(-0.055, center, group, transform=ax.get_yaxis_transform(),
                ha="right", va="center", rotation=90, fontsize=5.5)
    bar = axis_mm(fig, x + h + 0.85, base, 1.3, h)
    colorbar(fig, bar, tile, "").set_ticks((-span, 0, span))
    right = axis_mm(fig, 43.6, base, 33.6, h)
    plot_trial_pairs(right)


def plot_trial_pairs(ax):
    trials = table("B_by_trial")
    summary = table("B_groups")
    assert list(summary.pair) == list(PAIR_NAMES) and len(trials) == 258
    diff = trials[list(PAIR_NAMES)].to_numpy()
    ax.set_title(f"Paired trials (n = {len(trials)})", fontsize=6.6, pad=4)
    for j, r in enumerate(summary.itertuples()):
        violin(ax, j, diff[:, j], mean=r.mean, error=r.sem, dense=True)
        ax.text(j, 0.207, stat_label(r.q), fontsize=5.8, ha="center", va="top")
        ax.text(j, 0.178, f"{r.mean:.3f}", fontsize=4.5, ha="center", va="top")
    style_pair_axis(ax, (-0.05, 0.22), [0, 0.05, 0.10, 0.15])


def draw_trends(fig, data, base, h):
    lefts, w = (88.15, 132.4), 35.0
    heading(fig, 79.3, base + h + MID_LABEL_PAD, "C")
    handles = [
        Line2D([], [], color=ARR, marker="o", mfc="white", ms=2.8, lw=0.85, label="Single-trial"),
        Line2D([], [], color="#586776", ls="--", lw=0.85, label="Trial shuffle"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=((sum(lefts) + w) / 340, (base + h + 1.62) / fig_height),
        fontsize=6.3,
        ncol=2,
        handlelength=1.7,
        columnspacing=1.25,
        handletextpad=0.52,
        borderaxespad=0,
        borderpad=0,
    )
    for k, (metric, label) in enumerate((("gamma1", "Eigenvalue share"), ("C_off", "Off-diagonal mean"))):
        ax = axis_mm(fig, lefts[k], base, w, h)
        rows = [v for v in data.csd_bins if v["metric"] == metric]
        a, b, se = [
            np.array([v[j] for v in rows]) for j in ("single_trial", "shuffle", "single_trial_sem")
        ]
        t = np.arange(8)
        ax.fill_between(t, a, b, color=ARR, alpha=0.10, lw=0)
        ax.plot(t, b, color="#586776", ls="--", lw=0.75)
        points(ax, t[:-1], a[:-1], se[:-1], 1)
        ax.plot(t[-2:], a[-2:], color=ARR, lw=0.85)
        points(ax, t[-1:], a[-1:], se[-1:], 0, line=False)
        ax.axvline(6.5, color="#E2E8F0", lw=0.53, zorder=0)
        ax.set(xlim=(-0.65, 7.5))
        ax.set_xticks(np.linspace(0, 7, 5), TICK_LABELS)
        ax.tick_params(labelsize=5.65, length=1.9, pad=1.55)
        ax.set_yticks([0.55, 0.60, 0.65, 0.70, 0.75, 0.80] if not k else [0.50, 0.55, 0.60])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.set_ylabel(label, fontsize=6.25, labelpad=2)
        ax.set_xlabel(XLABEL_R, fontsize=6.5, labelpad=1.7)
        # The plot uses balanced bins. The correlation uses all held-out trials, including R = 1.
        r = next(v for v in data.csd_stats if v["metric"] == metric)
        ax.set_ylim((0.54, 0.84) if not k else (0.48, 0.633))
        ax.text(0.5, 0.96, correlation(r), transform=ax.transAxes, ha="center", va="top", fontsize=5.65)
        assert len(a) == len(t) and [row["bin"] for row in rows] == list(t)
        for j, value in enumerate(a):
            ax.annotate(f"{value:.3f}", xy=(j, value), xytext=(0, 3.4),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=4.25)


def draw_supplement(data):
    width, height = 85.0, 56.5
    fig = plt.figure(figsize=(width / 25.4, height / 25.4))
    ax = fig.add_axes([14.2 / width, 12.1 / height, 68.3 / width, 42.0 / height])
    lo, hi = min(0, np.nanmin(data.diff)), max(0, np.nanmax(data.diff))
    span = hi - lo
    for j, r in enumerate(data.dstats):
        violin(ax, j, data.diff[:, j], mean=r["mean"], error=r["sem"])
        ax.text(j, hi + 0.41 * span, stat_label(r["q"]), fontsize=8.9, ha="center", va="top")
        ax.text(
            j,
            hi + 0.25 * span,
            f'{r["mean"]:.4f}',
            fontsize=7.25,
            ha="center",
            va="top",
        )
    style_pair_axis(ax, (lo - 0.08 * span, hi + 0.5 * span), [-0.01, 0, 0.01, 0.02, 0.03, 0.04],
                    supplement=True)
    return fig


def style_pair_axis(ax, ylim, yticks, supplement=False):
    ax.axhline(0, color=REF, ls="--", lw=0.65)
    ax.axvline(2.5, color="#CBD5E1", ls="--", lw=0.56)
    ax.set(
        xlim=(-0.5, 5.5),
        ylim=ylim,
        xticks=np.arange(6),
        xticklabels=PAIR_NAMES,
    )
    ax.set_yticks(yticks)
    ax.set_ylabel("ΔCoherence", fontsize=8.7 if supplement else 6.6, labelpad=3 if supplement else 2)
    ax.tick_params(labelsize=7.7 if supplement else 5.45, length=2.7 if supplement else 2,
                   pad=2.6 if supplement else 1.55)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    for j, label in ((1, "Within"), (4, "Cross")):
        ax.text(
            j,
            -0.1565,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=8.1 if supplement else 5.6,
            color=MUTED,
        )


def one_sd(points):
    center = points.mean(0)
    lam, vec = np.linalg.eigh(np.cov(points, rowvar=False))
    lam = np.maximum(lam, 0)
    w, h = 2 * np.sqrt(lam[::-1])
    angle = np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))
    radius = np.sqrt((vec**2) @ lam)
    return center, w, h, angle, radius


def draw_lda_examples(fig, a, b, efficacy=False):
    if not efficacy:
        heading(fig, 0.94, GEOM_LABEL_Y, "D1")
    for j, (name, model, colors) in enumerate(
        (
            ("Position", a, onset_colors),
            ("Direction", b, OKABE_ITO),
        )
    ):
        x = ((67.44, 93.24) if efficacy else (13.03, 38.83))[j]
        w = 20.8
        xy, y = model[f"xy_{name}"], model[f"labels_{name}"]
        assert np.array_equal(np.unique(y), np.arange(len(colors)))
        mus = [[one_sd(xy[cond, y == k]) for k in np.unique(y)] for cond in range(2)]
        lower = np.minimum(
            xy.min(axis=(0, 1)), np.min([m[0] - m[4] for cond in mus for m in cond], axis=0)
        )
        upper = np.maximum(
            xy.max(axis=(0, 1)), np.max([m[0] + m[4] for cond in mus for m in cond], axis=0)
        )
        spread = upper - lower
        lim = np.stack([lower - 0.07 * spread, upper + 0.07 * spread], axis=1)
        top = None
        for cond, base in enumerate(GEOM_ROWS):
            ax = axis_mm(fig, x, base, w, 17.9, sharex=top, sharey=top)
            if cond == 0:
                top = ax
                ax.set_title(f"{name}", fontsize=6.2, pad=2.5)
            for k, cc in enumerate(colors):
                pts = xy[cond, y == k]
                center, width, height, angle, _ = mus[cond][k]
                ax.scatter(pts[:, 0], pts[:, 1], s=2.2, alpha=0.23, color=cc, linewidths=0, zorder=2)
                ax.add_patch(
                    Ellipse(
                        center,
                        width,
                        height,
                        angle=angle,
                        fill=False,
                        edgecolor=cc,
                        linewidth=0.90,
                        alpha=0.95,
                        zorder=3,
                    )
                )
                ax.scatter(*center, s=9.5, facecolor=cc, edgecolor="white", linewidth=0.62, zorder=4)
            ax.set(xlim=lim[0], ylim=lim[1])
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.yaxis.set_major_locator(MaxNLocator(3))
            ax.tick_params(labelsize=5.55, length=1.8, pad=1.25)
            if j == 0 and not efficacy:
                ax.set_ylabel("LD2", fontsize=6.2, labelpad=1.6)
                ax.text(
                    -0.42,
                    (0.526, 0.537)[cond],
                    ("Rhythmic", "Arrhythmic")[cond],
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    color="black",
                    fontsize=7,
                    fontweight="bold",
                )
            if cond == 1:
                ax.set_xlabel("LD1", fontsize=6.2, labelpad=1.2)


def geometry_summary(fig, stat):
    colors = COLORS
    features = ("Position", "Direction")
    fig.legend(
        handles=[Patch(fc=c, alpha=0.34, label=t) for c, t in zip(colors, ["Rhythmic", "Arrhythmic"])],
        loc="center",
        bbox_to_anchor=(145.25 / 170, GEOM_LEGEND_Y / fig_height),
        frameon=False,
        ncol=2,
        fontsize=6.4,
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=1.3,
    )
    for row, (series, base, title) in enumerate(zip(("h_samewin", "xu_poststim"), GEOM_ROWS, STATE_TITLES)):
        records = [stat.loc[series, "snr", j] for j in features]
        if row:
            lower = axis_mm(fig, 125.5, base, 39.5, 7.6)
            upper = axis_mm(fig, 125.5, base + 8.65, 39.5, 9.25)
            upper.set_title(title, fontsize=7.3, pad=4)
            upper.spines["bottom"].set_visible(False)
            upper.set_xticks([])
            lower.set_xticks([0, 1], features)
            cap = 3.6
            lower.set_yticks([0, 1, 2, 3])
            upper.set_yticks([20, 30, 40])
            for axis, limits in [(lower, (0, cap)), (upper, (12, 52))]:
                axis.set(xlim=(-0.53, 1.53), ylim=limits)
                axis.tick_params(labelsize=5.8, length=1.8, pad=1.5)
                for i, t in enumerate(["Rhy", "Arr"]):
                    axis.bar(
                        np.arange(2) + (i - 0.5) * 0.38,
                        [r[t] for r in records],
                        width=0.34,
                        yerr=[r[t + "_SEM"] for r in records],
                        color=colors[i],
                        alpha=0.34,
                        error_kw=dict(elinewidth=0.65, capsize=1.45, capthick=0.65, ecolor="black"),
                    )
            for axis, y in [(lower, 1), (upper, 0)]:
                axis.plot(
                    [-0.015, 0.015],
                    [y - 0.044, y + 0.044],
                    transform=axis.transAxes,
                    clip_on=False,
                    color="black",
                    lw=0.6,
                )
            at(
                fig,
                120.2,
                base + 8.95,
                s="Geometric SNR",
                rotation=90,
                ha="center",
                va="center",
                fontsize=6.15,
            )
            for j, axis in enumerate([upper, lower]):
                r = records[j]
                peak = max(r.Rhy + r.Rhy_SEM, r.Arr + r.Arr_SEM)
                scale = 40 if j == 0 else cap
                y = peak + 0.09 * scale
                axis.plot(
                    j + np.array([-0.19, -0.19, 0.19, 0.19]),
                    y + scale * np.array([-0.05, 0, 0, -0.05]),
                    lw=0.55,
                    c="black",
                )
                axis.text(
                    j, y + 0.035 * scale, p_label(r), ha="center", va="bottom", fontsize=5.2
                )
            continue
        ax = axis_mm(fig, 125.5, base, 39.5, 17.9)
        ax.set_title(title, fontsize=7.3, pad=8)

        peak = np.array([max(r.Rhy + r.Rhy_SEM, r.Arr + r.Arr_SEM) for r in records])
        top = peak.max() * 1.42
        for i, t in enumerate(["Rhy", "Arr"]):
            ax.bar(
                np.arange(2) + (i - 0.5) * 0.38,
                [r[t] for r in records],
                width=0.34,
                yerr=[r[t + "_SEM"] for r in records],
                color=colors[i],
                alpha=0.34,
                error_kw=dict(elinewidth=0.65, capsize=1.45, capthick=0.65, ecolor="black"),
            )
        for j, r in enumerate(records):
            y = peak[j] + top * 0.055

            ax.plot(
                j + np.array([-0.19, -0.19, 0.19, 0.19]),
                y + top * np.array([-0.035, 0, 0, -0.035]),
                lw=0.55,
                c="black",
            )
            ax.text(j, y + 0.02 * top, p_label(r), ha="center", va="bottom", fontsize=5.2)
        ax.set(ylim=(0, top), xlim=(-0.53, 1.53))
        ax.set_xticks(range(2), features)
        ax.set_ylabel("Geometric SNR", fontsize=6.15, labelpad=1.5)
        ax.tick_params(labelsize=6, length=1.8, pad=1.5)
        ax.tick_params(axis="x", labelsize=5.8)
        ax.yaxis.set_major_locator(MaxNLocator(3, integer=True))


def draw_figure(data, example, direction, stat):
    fig = size(fig_height)
    panel_a(fig, data)
    mid_y, mid_h = 71.16, 21.8
    draw_matrices(fig, example, mid_y, mid_h)
    draw_trends(fig, data, mid_y, mid_h)
    draw_lda_examples(fig, example, direction)
    heading(fig, 117.04, GEOM_LABEL_Y, "D2")
    geometry_summary(fig, stat)
    return fig


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    apply_style()
    cs = table("C_trends")
    rates = table("A_selectivity")
    assert len(cs) == 2 and (cs.scope == "All trials").all() and (cs.trials_per_model == 1798).all()
    ds = table("D_pairs")
    assert list(ds.pair) == list(PAIR_NAMES)
    # Keep the scatter jitter aligned with the model order used in the analysis.
    by_model = table("D_by_model").set_index("model").sort_index()
    assert by_model.index.nunique() == len(by_model) == 20
    diff = by_model.to_numpy()
    stats = table("geometry_summary")
    assert len(stats) == 4 and (stats.metric == "snr").all()
    assert set(stats.series) == {"h_samewin", "xu_poststim"}
    for v in [cs, rates, ds, stats]:
        assert (v.n == len(by_model)).all()
    with np.load(DATA / "selectivity.npz") as a:
        # A and C share eight Regularity bins, including the isochronous bin.
        raw_r = a["regularity"]
        assert len(raw_r) == 8 and np.all(np.diff(raw_r) > 0)
        data = SimpleNamespace(
            heat=a["heat"],
            eta_edges=a["eta_edges"],
            rates=rates.to_dict("records"),
            csd_stats=cs.to_dict("records"),
            csd_bins=table("C_bins").to_dict("records"),
            dstats=ds.to_dict("records"),
            diff=diff,
        )
    # The independent C8 direction example is for illustration only.
    with np.load(DATA / "example_position.npz") as ex, np.load(DATA / "example_direction.npz") as dr:
        example_name = str(ex["example"])
        assert example_name == "C6_IOI400_3" and ex["active"].sum() == 84
        stat = stats.set_index(["series", "metric", "feature"])
        active_direction = dict(xy_Direction=dr["xy"], labels_Direction=dr["labels"])
        fig = draw_figure(data, ex, active_direction, stat)
        pos = dict(xy_Position=ex["xu_Position"], labels_Position=ex["labels_Position"])
        direct = dict(xy_Direction=dr["xu"], labels_Direction=dr["labels"])
        draw_lda_examples(fig, pos, direct, efficacy=True)
    for prefix, palette, start, x in [("P", onset_colors, 1, 39.04), ("D", OKABE_ITO, 0, 86.94)]:
        handles = [
            Line2D([], [], marker="o", ls="", color=c, ms=3.7, label=prefix + str(j))
            for j, c in enumerate(palette, start)
        ]
        fig.legend(
            handles=handles,
            loc="center",
            bbox_to_anchor=(x / 170, GEOM_LEGEND_Y / fig_height),
            ncol=len(handles),
            fontsize=6.1,
            frameon=False,
            handlelength=0.62,
            handletextpad=0.25,
            columnspacing=0.82,
        )
    for x, title in zip((36.46, 90.56), STATE_TITLES):
        at(fig, x, 59.82, s=title, ha="center", va="center", fontsize=7.3)
    for t in fig.findobj(Text):
        t.set_color("#000000")
    for ax in fig.axes:
        ax.tick_params(colors="black")
        for spine in ax.spines.values():
            spine.set_edgecolor("black")
    for panel, name in [(fig, "fig4"), (draw_supplement(data), "fig4-sup1")]:
        box = Bbox.from_extents(0, 0, *panel.get_size_inches())
        panel.savefig(OUTPUT / (name + ".pdf"), bbox_inches=box, metadata={"CreationDate": None})
        panel.savefig(OUTPUT / (name + ".png"), bbox_inches=box, dpi=400)
        plt.close(panel)


if __name__ == "__main__":
    main()
