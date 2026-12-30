"""Draw Figure 5 from two fixed examples in A1 and 20 C6 models in A2–D."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.patches import Patch, Ellipse
from matplotlib.ticker import MaxNLocator

root = Path(__file__).resolve().parent
out = root / "figs"
out.mkdir(exist_ok=True)
base = root / "data" / "fig5"
font_names = {f.name for f in font_manager.fontManager.ttflist}
face = next(f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in font_names)
stats = pd.read_csv(base / "A2_stats.csv", float_precision="round_trip")
# Edit display labels here without changing the CSV field values.
conditions = ["Rhythmic", "Arrhythmic"]
stages = ["Early", "Mid", "Late"]
state_titles = ["Neuronal activity", "Synaptic efficacy"]
task_titles = ["Position", "Direction"]
stage_titles = ["Early delay", "Mid delay", "Late delay"]
ld_labels = ["LD1", "LD2"]
class_prefixes = ["P", "D"]
score_label = "s"
snr_label = "Geometric SNR"
error_label = "Phase error (°)"
regularity_label = "Regularity"
decoding_label = "Accuracy above chance (%)"
time_label = "Delay time (s)"
last_label = "Last\n0.4 s"
chance_label = "Chance"
selectivity_label = "Phase selectivity (η²)"
null_label = "95% permutation interval"

# These keys must match the state and task names in the data.
states = ["Activity h", "Efficacy x·u"]
tasks = ["Position", "Direction"]
H = 194.006  # Page height in mm. The page is 170 mm wide.
colors = ["#2B6CB0", "#D64550"]
OKABE_ITO = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#222222")
onset_colors = ("#596E81", "#244B74", "#7570B3", "#16778B", "#2A9D8F", "#B64D3A")


def stars(q):
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else "n.s."


def p_text(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3g}"


def one_sd(points):
    center = points.mean(0)
    lam, vec = np.linalg.eigh(np.cov(points, rowvar=False))
    lam = np.maximum(lam, 0)
    w, h = 2 * np.sqrt(lam[::-1])
    angle = np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))
    radius = np.sqrt((vec**2) @ lam)
    return center, w, h, angle, radius


def bottom():
    mpl.rcParams.update(
        {
            "font.family": face,
            "font.size": 7,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "text.color": "#000000",
            "axes.labelcolor": "#000000",
            "axes.edgecolor": "#000000",
            "xtick.color": "#000000",
            "ytick.color": "#000000",
            "axes.linewidth": 0.7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "xtick.labelsize": 6.4,
            "ytick.labelsize": 6.5,
            "axes.labelpad": 2,
            "legend.frameon": False,
        }
    )

    def read(k):
        return pd.read_csv(base / (k + ".csv"))

    with np.load(base / "C_decoding.npz") as data:
        ids = data["models"].tolist()
        dec = data["E"]
    assert len(ids) == len(set(ids)) == 20
    bins = read("B_bins")
    # Plot bin rank as (i - 1) / 7. Correlations use each trial's raw R.
    np.testing.assert_array_equal(bins["bin"], np.arange(1, 9))

    qvals = read("C_tests").pivot(index="feature", columns="window", values="q")
    qvals = qvals.loc[tasks, range(1, 10)].to_numpy()
    F = read("D_models").set_index("model_id").loc[ids, ["regular", "jitter"]].values
    perm = read("D_estimates").iloc[0]
    gray = "#939DA9"

    # Panels B–D use coordinates in mm from the bottom left.
    def axat(x, y, w, h):
        return fig.add_axes([x / 170, y / H, w / 170, h / H])

    def text(x, y, s, size=7.5, **kw):
        return fig.text(x / 170, y / H, s, fontsize=size, va="center", **kw)

    def line(ax, x, y, e, i):
        ax.errorbar(
            x,
            y,
            yerr=e,
            color=colors[i],
            ls=["-", "--"][i],
            marker="o",
            ms=3.1,
            mew=0.8,
            mfc="white" if i else colors[i],
            capsize=1.35,
            lw=1.0,
            elinewidth=0.7,
        )

    fig = plt.figure(figsize=(170 / 25.4, H / 25.4))
    bottom_y = 10.15
    height = 24.0
    legend_y = 1.83
    c_center = 90.6
    for x, tag in zip([0.94, 46.68, 123.95], "BCD"):
        text(x, H - 156.15, tag, 10.6, weight="bold")

    # B. Seven arrhythmic bins followed by the rhythmic endpoint.
    ax = axat(11.6, bottom_y, 34.4, height)
    line(ax, np.arange(7), bins.degrees[:7], bins["sem"][:7], 1)
    ax.plot([6, 7], bins.degrees[6:], ls="--", color=colors[1], lw=1.0, zorder=1)
    line(ax, [7], bins.degrees[7:], bins["sem"][7:], 0)
    ax.set(
        xticks=np.linspace(0, 7, 5),
        xticklabels=["0.0", "0.25", "0.5", "0.75", "1.0"],
        xlim=(-0.45, 7.45),
        ylim=(25, 70),
        yticks=[30, 40, 50, 60, 70],
        ylabel=error_label,
        xlabel=regularity_label,
    )
    ax.tick_params(axis="x", labelsize=6)
    corr = read("B_correlations")
    assert corr.measure.tolist() == ["combined"]
    t = corr.iloc[0]
    rho = f"{t.rho:.2f}".replace("-", "−")
    ax.text(
        0.493,
        0.861,
        f"ρ = {rho}, {p_text(t.p)}  {stars(t.q)}",
        transform=ax.transAxes,
        fontsize=5.8,
        ha="center",
        va="top",
    )

    # C. The last 400 ms are a separate window, after the break.
    first = None
    for j, task in enumerate(task_titles):
        ax = axat([58.24, 92.3][j], bottom_y, 29.6, height)
        if j:
            ax.sharey(first)
            ax.tick_params(labelleft=False, left=True)
        else:
            first = ax
            ax.set_ylabel(decoding_label, fontsize=6.75)
        ax.set_title(task, fontsize=7.2, pad=3)
        ax.axhline(0, color=gray, lw=0.75, ls="--", zorder=0)
        x = np.r_[np.arange(8), 9.2]
        v = 100 * (dec[:, j] - [1 / 6, 1 / 8][j])
        y = v.mean(0)
        e = v.std(axis=0, ddof=1) / np.sqrt(len(v))
        for i in [0, 1]:
            for sl in [slice(0, 8), slice(8, 9)]:
                line(ax, x[sl], y[sl, i], e[sl, i], i)
        for k, q in enumerate(qvals[j]):
            if q < 0.05:
                ax.text(x[k], (y + e)[k].max() + 0.6, stars(q), ha="center", fontsize=5.2, va="bottom")
        ax.set(
            xlim=(-0.58, 10.05),
            ylim=(-1.3, 27.2),
            xticks=[0, 2, 4, 7, x[-1]],
            xticklabels=["0.2", "0.4", "0.6", "0.9", last_label],
            yticks=[0, 5, 10, 15, 20, 25],
        )
        ax.tick_params(axis="x", labelsize=5.55)
        ax.set_xlabel(time_label, fontsize=7, labelpad=2)
        ax.xaxis.set_label_coords(.5, -.16)
        ax.text(
            8.05,
            -1.3,
            "//",
            ha="center",
            va="center",
            fontsize=7.7,
            bbox=dict(fc="white", ec="none", pad=0.05),
        )
    handles = [
        Line2D(
            [],
            [],
            color=c,
            lw=1,
            ls=["-", "--"][i],
            marker="o",
            ms=3.1,
            mfc="white" if i else c,
            label=conditions[i],
        )
        for i, c in enumerate(colors)
    ]
    handles.append(Line2D([], [], color=gray, lw=0.75, ls="--", label=chance_label))
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(c_center / 170, legend_y / H),
        ncol=3,
        fontsize=6.4,
        handlelength=1.6,
        columnspacing=1.1,
        handletextpad=0.4,
    )

    # D shows permutation intervals in gray and the paired test above the bracket.
    interval_color = "#ADB8C4"
    ax = axat(135, bottom_y, 31, height)
    ax.plot([0, 1], F.T, color="#CBD5E1", lw=0.52, zorder=1)
    for i, key in enumerate(["regular", "jitter"]):
        violin = ax.violinplot(F[:, i], [i], widths=0.75, showextrema=False)["bodies"][0]
        violin.set_facecolor(colors[i])
        violin.set_edgecolor(colors[i])
        violin.set_alpha(0.18)
        ax.axhspan(
            perm[key + "_025"],
            perm[key + "_975"],
            xmin=0.16 + 0.5 * i,
            xmax=0.34 + 0.5 * i,
            fc=interval_color,
        )
        ax.scatter(
            np.full(len(F), i),
            F[:, i],
            s=10,
            edgecolor=colors[i],
            lw=0.65,
            facecolor="white" if i else colors[i],
            zorder=3,
        )
        ax.errorbar(
            i,
            F[:, i].mean(),
            yerr=perm[key + "_sem"],
            fmt="_",
            ms=10,
            mew=1.2,
            lw=0.85,
            capsize=2,
            color="k",
            zorder=4,
        )
    fig.legend(
        handles=[Line2D([], [], color=interval_color, lw=1.8, solid_capstyle="butt", label=null_label)],
        loc="center",
        bbox_to_anchor=(150.5 / 170, legend_y / H),
        fontsize=6.4,
        handlelength=1.6,
        handletextpad=0.4,
    )
    y = F.max() + 0.022
    ax.plot([0, 0, 1, 1], [y - 0.009, y, y, y - 0.009], lw=0.6, color="k")
    ax.text(0.5, y + 0.004, f"{p_text(perm.p)}  {stars(perm.p)}", ha="center", va="bottom", fontsize=6)
    ax.set(
        xticks=[0, 1],
        xticklabels=conditions,
        xlim=(-0.5, 1.5),
        ylim=(0, F.max() + 0.065),
        ylabel=selectivity_label,
    )
    ax.tick_params(axis="x", labelsize=6)
    return fig


def example(task):
    """Load the fixed held-out coordinates and determine the centroid radii for panel A1."""
    with np.load(base / ("example_" + task.lower() + ".npz"), allow_pickle=False) as a:
        xy, y = a["xy"], a["labels"]
    K, n = (6, 240) if task == "Position" else (8, 600)
    assert xy.shape == (2, 2, 3, n, 2) and y.shape == (n,)
    np.testing.assert_array_equal(np.unique(y), np.arange(K))
    # Each row uses fixed LD axes. The dimensions are state, condition, stage, trial and LD.
    mu = np.stack([xy[:, :, :, y == d].mean(3) for d in range(K)], axis=3)
    radius = np.sqrt((mu**2).sum(-1).mean(-1)).reshape(2, 6)
    return xy.reshape(2, 6, n, 2), y, radius


def render():
    fig = bottom()
    plt.rcParams.update(
        {
            "font.family": face,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.58,
            "xtick.major.size": 1.6,
            "ytick.major.size": 1.6,
            "xtick.major.pad": 1.1,
            "ytick.major.pad": 1.1,
        }
    )

    def txt(x, t, v, size=7, b=False, **kw):
        fig.text(
            x / 170, 1 - t / H, v, fontsize=size, va="center", weight="bold" if b else "normal", **kw
        )

    def axat(x, t, w, h):
        return fig.add_axes([x / 170, 1 - (t + h) / H, w / 170, h / H])

    def line(x1, x2, t1, t2, ls="-"):
        fig.add_artist(
            Line2D(
                [x1 / 170, x2 / 170],
                [1 - t1 / H, 1 - t2 / H],
                transform=fig.transFigure,
                color="#b7c4cf",
                lw=0.56,
                ls=ls,
            )
        )

    # A1 measures y from the top of the page. Each row shares LD axes and limits.
    txt(0.94, 3.05, "A1", 10.6, True)
    side = 18.8
    cols_x = [14.88, 39.48, 64.08, 98, 122.6, 147.2]
    for x, name in zip([48.88, 132], conditions):
        txt(x, 3.05, name, 8, True, ha="center")
        line(x - 34, x + 34, 5.55, 5.55)
    ccc = pd.read_csv(base / "example_ccc.csv", index_col=0, float_precision="round_trip")
    columns = [f"{cond} {stage}" for cond in ("Rhy", "Arr") for stage in ("Early", "Mid", "Late")]
    for f, task in enumerate(tasks):
        coords, y, radius = example(task)
        scores = ccc.loc[[f"{task} {state}" for state in states], columns].to_numpy()
        K = len(np.unique(y))
        cols = np.array(OKABE_ITO if K == 8 else onset_colors)
        top = 11.8 + f * 51.8
        line(90.39, 90.39, top - 3.9, top + 45.5, (0, (3, 3)))
        for i, state in enumerate(state_titles):
            v, rad = coords[i], radius[i]
            ell = [[one_sd(x[y == d]) for d in range(K)] for x in v]
            edge = max((abs(e[0]) + e[4]).max() for es in ell for e in es)
            # Include all held-out samples and leave room above them for s.
            L = max(abs(v).max() * 1.07, edge * 1.1, rad[0] * 1.12, v[:, :, 1].max() * 1.42)
            ticks = MaxNLocator(3, steps=[1, 2, 2.5, 5, 10]).tick_values(-L, L)
            tick = max(ticks[(ticks > 0) & (ticks <= L)])
            t = top + i * 22.75
            txt(5.62, t + side / 2, state, 6.2, rotation=90, ha="center")
            for j, x in enumerate(cols_x):
                ax = axat(x, t, side, side)
                ax.set(
                    xlim=(-L, L),
                    ylim=(-L, L),
                    aspect="equal",
                    xticks=[-tick, 0, tick],
                    yticks=[-tick, 0, tick],
                )
                ax.tick_params(labelsize=5.45, labelbottom=True, labelleft=j == 0, pad=1.2, length=1.75)
                if not i:
                    ax.set_title(stage_titles[j % 3], fontsize=6.8, pad=2.5)
                else:
                    ax.set_xlabel(ld_labels[0], fontsize=6.1, labelpad=1.8)
                if not j:
                    ax.set_ylabel(ld_labels[1], fontsize=6.1, labelpad=1.1)
                for fn in [ax.axhline, ax.axvline]:
                    fn(0, c="#dce2e8", lw=0.4, zorder=0)
                ax.scatter(*v[j].T, c=cols[y], s=2.6, lw=0, alpha=0.28)
                for col, (center, w, h, ang, _) in zip(cols, ell[j]):
                    ax.add_patch(Ellipse(center, w, h, angle=ang, fc="none", ec=col, lw=0.8, alpha=0.95))
                    ax.scatter(*center, s=9.5, c=col, ec="white", lw=0.6, zorder=4)
                ax.text(
                    0.985,
                    0.99,
                    f"{score_label} = {scores[i,j]:.3f}",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=5.55,
                    zorder=6,
                )
        labels = [class_prefixes[f] + str(d if f else d + 1) for d in range(K)]
        fig.legend(
            handles=[
                Line2D([], [], marker="o", color=c, ms=3.7, ls="", label=n) for c, n in zip(cols, labels)
            ],
            loc="center",
            bbox_to_anchor=((45.98, 127.8)[f] / 170, 1 - 114 / H),
            ncol=K,
            fontsize=6.1,
            handlelength=0.62,
            handletextpad=0.25,
            columnspacing=0.82,
        )

    # A2 shows raw p values and assigns stars using BH-adjusted q across 12 tests.
    txt(0.94, 120.3, "A2", 10.6, True)
    for x, name in zip([48.3, 130.3], task_titles):
        txt(x, 120.3, name, 8, ha="center")
    fig.legend(
        handles=[Patch(fc=c, alpha=0.34, label=n) for c, n in zip(colors, conditions)],
        loc="center",
        bbox_to_anchor=(0.5, 1 - 151.7 / H),
        ncol=2,
        fontsize=6.4,
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=1.3,
    )
    for index, x in enumerate([12.9, 51.5, 94.9, 133.5]):
        task, state = tasks[index // 2], states[index % 2]
        ax = axat(x, 125.98, 32.2, 20.75)
        sub = stats[(stats.feature == task) & (stats.state == state)]
        assert list(sub.stage) == ["Early", "Mid", "Late"]
        ax.set_title(state_titles[index % 2], fontsize=7.1, pad=3)
        if not index:
            ax.set_ylabel(snr_label, fontsize=6.8, labelpad=1.7)
        peaks = np.maximum(sub.Rhy + sub.Rsem, sub.Arr + sub.Asem).values
        mx = peaks.max() * 1.52
        for side, (a, b) in enumerate([("Rhy", "Rsem"), ("Arr", "Asem")]):
            ax.bar(
                np.arange(3) + (side - 0.5) * 0.38,
                sub[a],
                width=0.34,
                yerr=sub[b],
                color=colors[side],
                alpha=0.34,
                error_kw=dict(elinewidth=0.65, capsize=1.45, capthick=0.65, ecolor="black"),
            )
        for j, row in enumerate(sub.itertuples()):
            ax.plot(
                j + np.array([-0.19, -0.19, 0.19, 0.19]),
                peaks[j] + mx * np.array([0.02, 0.06, 0.06, 0.02]),
                c="black",
                lw=0.55,
            )
            ax.text(
                j,
                peaks[j] + 0.085 * mx,
                f"{stars(row.q)}\n{p_text(row.p)}",
                ha="center",
                fontsize=5.1,
                linespacing=1.35,
            )
        ax.set(ylim=(0, mx), xlim=(-0.53, 2.53), xticks=range(3), xticklabels=stages)
        ax.tick_params(labelsize=6, length=1.8, pad=1.5)
        ax.yaxis.set_major_locator(MaxNLocator(3))
    for t in fig.findobj(Text):
        t.set_color("#000000")
    fig.savefig(out / "fig5.pdf", metadata={
        "CreationDate": None,
        "Title": "Figure 5. Delay-period representations and phase coding",
        "Subject": "Panel D measures single-unit phase selectivity relative to the phase of neuronal population activity.",
    })
    fig.savefig(out / "fig5.png", dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    render()
