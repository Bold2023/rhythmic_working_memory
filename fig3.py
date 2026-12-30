"""Draw Figure 3 using the supplied tables and precomputed statistics."""

from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "fig3"
FAMILY = next((n for n in ("Arial", "Liberation Sans")
               if any(f.name == n for f in font_manager.fontManager.ttflist)), "DejaVu Sans")

REVERSE = "#7570B3"
PAIR = "#CBD5E1"
COLORS = ("#596E81", "#244B74", "#7570B3", "#16778B", "#2A9D8F", "#B64D3A")
POSITION = np.arange(8)
LABEL_POSITION = np.arange(5) * 7 / 4
LABELS = ("0.0", "0.25", "0.5", "0.75", "1.0")
XLABEL_FREQ = r"Relative frequency (f/f$_0$)"
XLABEL_R = "Regularity"
MARKERS = ("o", "s", "^", "v", "D", "P")
MAIN_WIDTH, MAIN_HEIGHT = 40.5, 41.5
MEAN_WIDTH, MEAN_HEIGHT = 23.25, 20.5
# Row offsets measured from the supplied Illustrator layout, in mm.
PAGE_HEIGHT = 137.5
CANVAS_HEIGHT = 225 * 170 / 178
TOP_SHIFT = 6.22 / CANVAS_HEIGHT
ROSE_SHIFT = 9.75 / CANVAS_HEIGHT
DE_SHIFT = 11.51 / CANVAS_HEIGHT


def setup():
    mpl.rcParams.update({
        "font.family": FAMILY,
        "font.size": 7.7,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.labelsize": 7.2,
        "axes.labelpad": 2.8,
        "axes.titlesize": 8.7,
        "axes.titleweight": "bold",
        "axes.titlepad": 5,
        "axes.linewidth": .7,
        "xtick.labelsize": 6.3,
        "ytick.labelsize": 6.45,
        "xtick.major.pad": 2.7,
        "ytick.major.pad": 2.5,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": .65,
        "ytick.major.width": .65,
        "lines.linewidth": 1.2,
        "legend.frameon": False,
        "legend.fontsize": 7,
        "savefig.bbox": None,
        "savefig.facecolor": "white",
        "mathtext.fontset": "custom",
        "mathtext.rm": FAMILY,
        "mathtext.it": FAMILY + ":italic",
        "mathtext.bf": FAMILY + ":bold",
        "mathtext.sf": FAMILY,
        "mathtext.fallback": "stixsans",
    })


def lettering(fig, text, x, y):
    fig.text(x, y, text, fontsize=10.6, fontweight="bold", va="top")


def bands(ax, freq, tag, clr):
    """Mark significant clusters and overlap on A1 and A2."""
    x = freq.frequency_rel.to_numpy()
    edge = np.r_[x[0], (x[1:] + x[:-1]) / 2, x[-1]]
    for y, name, color in ((.027, tag, clr), (.075, "overlap", REVERSE)):
        mask = freq[name].to_numpy(dtype=bool)
        for i, j in np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2):
            ax.axvspan(edge[i], edge[j], ymin=y, ymax=y+.026, color=color, lw=0)


def top_row(fig, freq, rel, power):
    x = freq.frequency_rel.to_numpy()
    for width, x0, tag, column, clr, label, legend_label in (
        (.240, .086, "A1", "mean_response", "#1F4E79",
         "Detrended log-power (a.u.)", "Stimulus-responsive"),
        (.237, .400, "A2", "regularity_omega2", "#8B1E3F",
         "Effect size (ω²)", "Regularity-sensitive"),
    ):
        x0 -= (2.82 if tag == "A1" else 1.41) / 170
        ax = fig.add_axes((x0, .797 + TOP_SHIFT, width, .152))
        y = freq[column].to_numpy()
        err = freq[column + "_sem"].to_numpy()
        if tag == "A1":
            ax.axhline(0, color=PAIR, lw=.7, zorder=0)
            ax.set(ylim=(-.47, .64), yticks=[-.3, 0, .3, .6])
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        else:
            ax.set(ylim=(-.085, .54), yticks=[0, .15, .3, .45])
        ax.fill_between(x, y-err, y+err, color=clr, alpha=.15 if tag == "A1" else .16, lw=0)
        ax.plot(x, y, color=clr, lw=1.7)
        ax.set(xlabel=XLABEL_FREQ, ylabel=label, xlim=(x[0], x[-1]),
               xticks=[1, 1.5, 2, 2.5, 3, 3.5])
        bands(ax, freq, tag, clr)
        ax.legend(handles=[Patch(color=clr, label=legend_label),
                           Patch(color=REVERSE, label="Overlap")],
                  loc="upper right", fontsize=5.5, handlelength=1, handletextpad=.32,
                  borderaxespad=.15)
        lettering(fig, tag, (.91 if tag == "A1" else 55.35) / 170, .983 + 2.29 / CANVAS_HEIGHT)

    freq_b = rel
    edges = np.r_[
        freq_b[0] - (freq_b[1] - freq_b[0]) / 2,
        (freq_b[:-1] + freq_b[1:]) / 2,
        freq_b[-1] + (freq_b[-1] - freq_b[-2]) / 2,
    ]
    first, last = np.flatnonzero((edges[:-1] < 1.5) & (edges[1:] > 0.5))[[0, -1]]
    cells = power[:, first : last + 1]
    inside = (freq_b >= 0.5) & (freq_b <= 1.5)
    peaks = freq_b[inside][power[:, inside].argmax(axis=1)]
    vmin, vmax = -0.5, 0.5

    ax = fig.add_axes((0.713, 0.797 + TOP_SHIFT, 0.203, 0.152))
    cax = fig.add_axes((0.927, 0.797 + TOP_SHIFT, 0.011, 0.152))
    cmap = LinearSegmentedColormap.from_list(
        "fig3_near_f0", ["#244B74", "#70ADD3", "#F9F8F5", "#EB7866", "#971D42"]
    )
    mesh = ax.pcolormesh(
        np.clip(edges[first : last + 2], 0.5, 1.5),
        np.arange(9) - 0.5,
        cells,
        shading="flat",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        antialiased=False,
        edgecolors="face",
        linewidth=.2,
    )
    ax.plot(
        peaks,
        np.arange(8),
        ls="none",
        marker="o",
        ms=3.0,
        mfc="none",
        mec="white",
        mew=0.63,
        zorder=2,
    )
    cb = fig.colorbar(
        mesh, cax=cax, ticks=np.linspace(vmin, vmax, 5), format=FormatStrFormatter("%g")
    )
    # Overlap adjacent cells slightly to prevent white seams in PDF viewers.
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.solids.set_linewidth(.32)
    cb.set_label("Mean detrended response (a.u.)", fontsize=6.65, labelpad=2.0)
    cb.ax.tick_params(labelsize=6, length=2)
    ax.set(
        xlabel=XLABEL_FREQ,
        ylabel=XLABEL_R,
        xlim=(0.5, 1.5),
        xticks=[0.5, 0.75, 1.0, 1.25, 1.5],
        ylim=(-0.5, 7.5),
        yticks=np.arange(5) * 2 - 0.5,
        yticklabels=("0.0", "0.25", "0.5", "0.75", "1.0"),
    )
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.tick_params(axis="y", length=2)
    lettering(fig, "B", 110.61 / 170, .983 + 2.29 / CANVAS_HEIGHT)


def rose(ax, frame, i):
    frame = frame.sort_values("phase_bin_center_deg")
    theta = np.deg2rad(frame.phase_bin_center_deg.to_numpy())
    counts = frame["count"].to_numpy()
    raw_intensity = frame.density_weighted_score.to_numpy()
    valid = frame.in_primary_support.to_numpy(dtype=bool) & np.isfinite(raw_intensity)
    assert valid.any() and counts.max() > 0
    intensity = np.full_like(raw_intensity, np.nan)
    span = np.ptp(raw_intensity[valid])
    intensity[valid] = (
        (raw_intensity[valid] - raw_intensity[valid].min()) / span if span > 1e-12 else 1.0
    )
    radius = 0.70 + 0.30 * intensity
    color = COLORS[i]
    # Draw the grids separately to keep the center and the gap between rings clear.
    ax.set(ylim=(0, 1.02), xticks=[], yticks=[])
    ax.spines["polar"].set_visible(False)
    for degrees in (0, 45, 90, 135, 180, -135, -90, -45):
        angle = np.deg2rad(degrees)
        for inner, outer in ((.25, .55), (.70, 1.0)):
            ax.plot([angle, angle], [inner, outer], color=".78", lw=.30, zorder=1)
        # Allow for the wider diagonal labels without crowding the next rose.
        align = {0: "left", 180: "right"}.get(degrees, "center")
        dx = 1.5 if degrees in (0, 180) else 9.2
        dy = 3.5 if abs(degrees) == 90 else 4.4
        ax.annotate(f"{degrees}°", (angle, 1), xytext=(dx*np.cos(angle), dy*np.sin(angle)),
                    textcoords="offset points", ha=align, va="center", fontsize=5)
    ax.bar(
        theta,
        0.30 * counts / counts.max(),
        bottom=0.25,
        width=np.deg2rad(8.4),
        color=color,
        alpha=0.5,
        edgecolor="none",
        lw=0,
        zorder=2,
    )
    t = np.linspace(0, 2 * np.pi, 361)
    for ring in (.25, .55, .70, 1.0):
        ax.plot(t, np.full(t.shape, ring), color=".50", lw=.32, zorder=3)
    # NaNs break the line at unsupported bins, including at the circular seam.
    ax.plot(
        np.r_[theta[-1] - 2 * np.pi, theta, theta[0] + 2 * np.pi],
        np.r_[radius[-1], radius, radius[0]],
        color=color,
        lw=1.0,
        solid_capstyle="butt",
        zorder=4,
    )
    isolated = valid & ~np.roll(valid, 1) & ~np.roll(valid, -1)
    for angle, level in zip(theta[isolated], radius[isolated]):
        arc = np.linspace(angle - np.deg2rad(4.6), angle + np.deg2rad(4.6), 7)
        ax.plot(arc, np.full(arc.shape, level), color=color, lw=1, zorder=4)
    preferred = frame.preferred_phase_deg.iat[0]
    ax.plot([np.deg2rad(preferred)] * 2, [0, 1], color="#222222", lw=.75, zorder=5)
    for label, r in (("0", .625), ("1", 1.075)):
        ax.text(np.deg2rad(22.5), r, label, ha="center", va="center", fontsize=4, color=".35")
    ax.text(.5, 1.33, f"Onset {i+1}", transform=ax.transAxes, ha="center", va="center", fontsize=7)
    ax.text(.5, 1.19, f"φ* = {preferred:.1f}°", transform=ax.transAxes,
            ha="center", va="center", fontsize=6)


def rose_row(fig, frame):
    lettering(fig, "C", .91 / 170, .744 + ROSE_SHIFT)
    for i, center in enumerate(np.linspace(.100, .922, 6)):
        ax = fig.add_axes((center - .0625, .592 + ROSE_SHIFT, .125, .100), projection="polar")
        rose(ax, frame[frame.onset_number.eq(i + 1)], i)
    handles = [
        Patch(color=".76", linewidth=0, label="Frequency"),
        Line2D([], [], color=".54", lw=1, label="Intensity"),
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(.039, .577 + ROSE_SHIFT),
        ncol=2,
        fontsize=5,
        handlelength=1.68,
        handletextpad=.54,
        columnspacing=2,
        borderaxespad=0,
        borderpad=0,
    )


def _stat_fields(row):
    q = row.q
    suffix = "***" if q < .001 else "**" if q < .01 else "*" if q < .05 else "n.s."
    rho = f"{row.rho:.3f}" if abs(row.rho) < .005 else f"{row.rho:.2f}"
    p = "< 0.001" if row.p < .001 else f"= {row.p:.3g}"
    return rho.replace("-", "−"), f"p {p}", suffix


def correlation(row):
    rho, p, suffix = _stat_fields(row)
    return f"ρ = {rho}, {p}  {suffix}"


def timing_legend(ax, names, tests, is_d):
    """Lay out the curve keys and statistics below the mean plot, in mm."""
    scale = .918 if is_d else .958
    start = -1.45 if is_d else -1.31
    for j, name in enumerate(names):
        i = j + int(not is_d)
        y = -(8.44 + 2.85 * scale * j) / MEAN_HEIGHT
        key = start + scale * np.array([-3.7, -2.2, -.7])
        ax.plot(key / MEAN_WIDTH, [y] * 3,
                color=COLORS[i], marker=MARKERS[i], markevery=[1], ms=3*scale, lw=scale,
                markeredgewidth=.5, transform=ax.transAxes, clip_on=False)
        series = f"Onset {j+1}" if is_d else name
        rho, p, suffix = _stat_fields(tests.loc[name])
        fields = (series, f"ρ = {rho}", p, suffix)
        offsets = (-1.9, 5.2, 14.65, 25.65) if is_d else (-1.9, 4.8, 12.95, 23.95)
        for k, (dx, text) in enumerate(zip(offsets, fields)):
            ax.text((start + (dx + 1.9) * scale) / MEAN_WIDTH, y, text, transform=ax.transAxes,
                    fontsize=5*scale, va="center", ha="center" if k == 3 else "left")


def timing_panel(fig, tag, binned, tests):
    is_d = tag == "D"
    x = 9.18 if is_d else 94.18
    lettering(fig, tag, (.91 if is_d else 85.20) / 170, .558 + DE_SHIFT - .38 / CANVAS_HEIGHT)
    names = [f"O{i}" for i in range(1, 7)] if is_d else [f"IOI {i}" for i in range(1, 6)]
    aggregate = "Mean onset alignment" if is_d else "Mean encoding PLV"
    tests = tests.loc[tests.panel == tag].set_index("metric")
    binned = binned[binned.panel == tag]

    # The top of the mean plot sits 3.5 mm below the top of the main plot.
    top = .535 + DE_SHIFT
    ax = fig.add_axes([x / 170, top - MAIN_HEIGHT / CANVAS_HEIGHT,
                       MAIN_WIDTH / 170, MAIN_HEIGHT / CANVAS_HEIGHT])
    mean = fig.add_axes([(x + MAIN_WIDTH + 7.65) / 170, top - (MEAN_HEIGHT + 3.5) / CANVAS_HEIGHT,
                         MEAN_WIDTH / 170, MEAN_HEIGHT / CANVAS_HEIGHT])
    # Each aggregate uses its own precomputed values and test.
    for j, name in enumerate(names + [aggregate]):
        overall = name == aggregate
        i = j + int(not is_d)
        color = "#1F4E79" if overall else COLORS[i]
        rows = binned[binned.metric == name].sort_values("bin_index")
        a = mean if overall else ax
        a.errorbar(POSITION, rows["mean"], yerr=rows["sem"], color=color,
                   marker="o" if overall else MARKERS[i],
                   ms=2.8 if overall else 3.6, lw=1 if overall else 1.25,
                   elinewidth=.65 if overall else .8, capsize=1.25 if overall else 1.5,
                   markeredgewidth=.65 if overall else .75)
    ax.set(xlim=(-.22, 7.22), xticks=LABEL_POSITION, xticklabels=LABELS, xlabel=XLABEL_R,
           ylim=(0, 64) if is_d else (.45, 1),
           yticks=np.arange(0, 61, 10) if is_d else np.linspace(.5, 1, 6),
           ylabel="Absolute phase deviation (°)" if is_d else "Phase-locking value (PLV)")
    fig.text((x + MAIN_WIDTH / 2 + 14.46) / 170, 1 - 85.58 / CANVAS_HEIGHT,
             "Stimulus onset" if is_d else "Within-IOI locking",
             ha="center", va="center", fontsize=8, fontweight="normal")
    ax.tick_params(labelsize=6, length=2, pad=2)

    mean.set_title("Mean alignment" if is_d else "Mean PLV", fontsize=7,
                   fontweight="normal", pad=4)
    mean.set(xlim=(-.32, 7.32), xticks=LABEL_POSITION[::2], xticklabels=LABELS[::2])
    mean.set_xlabel(XLABEL_R, fontsize=6, labelpad=1.5)
    mean.spines[:].set_linewidth(.6)
    mean.tick_params(labelsize=5.4, length=1.8, pad=1.5, width=.55)
    mean.yaxis.set_major_locator(MaxNLocator(3))
    mean.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    mean.margins(y=.10)
    mean.text(.5 + 1.41 / MEAN_WIDTH, 1.87 / MEAN_HEIGHT, correlation(tests.loc[aggregate]),
              transform=mean.transAxes, ha="center", va="center", fontsize=5.3)
    timing_legend(mean, names, tests, is_d)


def draw(data=DATA, output=BASE / "figs"):
    output.mkdir(parents=True, exist_ok=True)
    def table(name):
        return pd.read_csv(data / f"{name}.csv", float_precision="round_trip")

    freq = table("frequency")
    heat = table("C6_B")
    reference = table("C_example")
    binned = table("C6_DE")
    tests = table("DE_tests")
    assert tests.n.eq(20).all() and tests.n_units.eq(tests.n).all()
    assert tests.scope.eq("balanced_with_R1").all()
    assert tests.groupby("panel").size().to_dict() == {"D": 7, "E": 6}
    assert reference.groupby("onset_number").size().eq(36).all() and len(reference) == 216
    medians = heat.R.to_numpy().reshape(8, -1)
    rel = heat.frequency.to_numpy().reshape(8, -1)
    assert np.allclose(medians, medians[:, :1]) and np.allclose(rel, rel[:1, :])
    assert np.all(np.diff(medians[:, 0]) > 0) and np.isclose(medians[-1, 0], 1)
    power = heat["mean"].to_numpy().reshape(8, -1)

    setup()
    fig = plt.figure(figsize=(170/25.4, CANVAS_HEIGHT/25.4), layout="none")
    for panel in ("D", "E"):
        timing_panel(fig, panel, binned, tests)
    top_row(fig, freq, rel[0], power)
    rose_row(fig, reference)
    w, h = fig.get_size_inches()
    bbox = Bbox.from_extents(0, h - PAGE_HEIGHT / 25.4, w, h)
    fig.savefig(output / "fig3.pdf", bbox_inches=bbox,
                metadata={"Creator": "Matplotlib", "CreationDate": None})
    fig.savefig(output / "fig3.png", bbox_inches=bbox, dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    draw()
