"""Draw Figure 5—figure supplement 1 from the 20 paired networks."""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "fig5"
OUT = ROOT / "figs"
INK = "#000000"
BLUE, RED, GRAY = "#2B6CB0", "#C53030", "#969DA4"
NAMES = ["equiv", "reverse", "other"]


def style():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    face = next(f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in installed)
    config = {
        "font.family": face, "font.size": 7, "font.weight": "normal",
        "mathtext.fontset": "custom", "mathtext.rm": face, "mathtext.it": face + ":italic",
        "mathtext.bf": face + ":bold", "mathtext.cal": face, "mathtext.sf": face,
        "mathtext.tt": face, "text.usetex": False, "text.color": INK,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "figure.autolayout": False, "figure.constrained_layout.use": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": True,
        "axes.spines.bottom": True, "axes.grid": False, "axes.edgecolor": INK,
        "axes.linewidth": .7, "axes.titlesize": 8, "axes.titleweight": "normal",
        "axes.titlepad": 3, "axes.labelweight": "normal", "axes.labelsize": 7,
        "axes.labelpad": 2.2, "axes.labelcolor": INK, "axes.unicode_minus": True,
        "xtick.bottom": True, "ytick.left": True, "xtick.top": False, "ytick.right": False,
        "lines.linewidth": 1., "lines.markersize": 3.1, "lines.markeredgewidth": .8,
        "legend.frameon": False, "legend.fontsize": 6.4, "legend.handlelength": 1.6,
        "legend.handletextpad": .4, "legend.columnspacing": 1.2, "legend.borderpad": 0,
        "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.use14corefonts": False,
        "svg.fonttype": "none", "savefig.bbox": None, "savefig.transparent": False,
    }
    for a in ("x", "y"):
        for k, v in {"labelsize": 6.3, "major.size": 2.4, "major.width": .65,
                     "major.pad": 2, "direction": "out", "color": INK}.items():
            config[a + "tick." + k] = v
    return mpl.rc_context(config)


def read_data():
    models = pd.read_csv(DATA / "S1_models.csv", float_precision="round_trip")
    tests = pd.read_csv(DATA / "S1_tests.csv", float_precision="round_trip")
    ids = set(models.model_id)
    assert len(ids) == 20 and len(models) == 120
    pairs = {(level, name) for level in ("six", "four") for name in NAMES}
    assert len(tests) == 6 and set(zip(tests.level, tests.measure)) == pairs
    assert tests.n.eq(20).all() and tests.q.between(0, 1).all()
    for level, name in pairs:
        rows = models[(models.level == level) & (models.measure == name)]
        assert len(rows) == 20 and set(rows.model_id) == ids
    return models, tests


def stars(q):
    return "***" if q < .001 else "**" if q < .01 else "*" if q < .05 else "n.s."


def draw_panel(ax, level, models, tests, rng):
    for j, measure in enumerate(NAMES):
        part = models[(models.level==level)&(models.measure==measure)].sort_values("model_id")
        test = tests[(tests.level==level)&(tests.measure==measure)].iloc[0]
        vals = 100*part[["regular","jitter"]].to_numpy()
        sem = vals.std(axis=0,ddof=1)/np.sqrt(len(vals))
        for k, color in enumerate([BLUE,RED]):
            x = j + (k-.5)*.38
            ax.bar(x,vals[:,k].mean(),width=.34,color=color,alpha=.23)
            ax.scatter(x+rng.uniform(-.103,.103,len(vals)),vals[:,k],s=8,edgecolors=color,
                       facecolors=BLUE if k==0 else "white",linewidth=.55,alpha=.78,zorder=3)
            ax.errorbar(x,vals[:,k].mean(),yerr=sem[k],color="k",fmt="_",ms=8,
                        capsize=2,lw=.75,zorder=5)
        ax.hlines(100*test.chance,j-.43,j+.43,color=GRAY,ls="--",lw=.8,zorder=4)
        y=105
        ax.plot([j-.19,j-.19,j+.19,j+.19],[y-2.7,y,y,y-2.7],color="k",lw=.7)
        ax.text(j,y+.9,stars(test.q),ha="center",va="bottom",fontsize=6.6)
    ax.set(xlim=(-.51,2.51),ylim=(-3,118),yticks=[0,25,50,75,100],
           xticks=[0,1,2],xticklabels=["Equivalent","Reverse","Other"],ylabel="Proportion (%)")
    ax.tick_params(labelsize=6.4)


def main():
    models, tests = read_data()
    rng = np.random.default_rng(51)
    OUT.mkdir(exist_ok=True)
    with style():
        fig = plt.figure(figsize=(170 / 25.4, 75 / 25.4), dpi=150)
        w, h = fig.get_size_inches() * 25.4
        for i, (level, title) in enumerate([("six","All six items"),("four","Four-item subsets")]):
            fig.text((3+85*i)/w, 1-12/h, "AB"[i], ha="center", va="center", weight="bold", fontsize=10.5)
            fig.text((47+85*i)/w, 1-12/h, title, ha="center", va="center", weight="bold", fontsize=7.65)
            ax = fig.add_axes([(13+85*i)/w, 1-63/h, 68/w, 46/h])
            draw_panel(ax, level, models, tests, rng)
        handles = [
            Line2D([],[],color=BLUE,marker="o",ms=3.1,label="Rhythmic"),
            Line2D([],[],color=RED,marker="o",mfc="white",ls="--",ms=3.1,label="Arrhythmic"),
            Line2D([],[],color=GRAY,ls="--",lw=.85,label="Chance")]
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(131/w,1-4.8/h), ncol=3, fontsize=6.8)
        fig.savefig(OUT / "fig5-sup1.pdf", dpi=600, metadata={
            "CreationDate": None,
            "Title": "Figure 5 supplement 1. Circular ordering of delay-period firing phases",
            "Subject": "Firing phases are measured relative to the phase of neuronal population activity as in Figure 5D.",
        })
        fig.savefig(OUT / "fig5-sup1.png", dpi=400)
        plt.close(fig)


if __name__ == "__main__":
    main()
