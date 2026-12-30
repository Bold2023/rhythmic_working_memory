"""Load Figure 6 checkpoints and schedules, build inputs and save model outputs."""
from pathlib import Path
import sys

import numpy as np
import torch

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
sys.path.insert(0, str(ROOT))
from analysis.recurrent import fixed_context

CACHE = ROOT / "work/fig6"
DEST = ROOT / "rebuilt/data/fig6"
CACHE.mkdir(parents=True, exist_ok=True)
DEST.mkdir(parents=True, exist_ok=True)
MODELS = ROOT / "models"
order = sorted(f.stem for f in MODELS.glob("*.pth"))
assert len(order) == 20
device = torch.device("cuda")


def load_model(k):
    cp = torch.load(MODELS / (k + ".pth"), map_location="cpu", weights_only=True)
    return fixed_context(cp, device)


def setup(k, trials="fig6_de"):
    ctx = load_model(k)
    ioi = ctx.p["inter_onset_interval"]
    with np.load(ROOT / "inputs" / f"{trials}.npz") as bank:
        ctx.seq, ctx.test = bank["sample_seq"], bank["test_seq"]
        ctx.source = {"test_onsets": bank[f"test_onsets_{ioi}"]}
        onsets = bank[f"sample_onsets_{ioi}"]
    return ctx, onsets


def save_arrays(name, **arrays):
    np.savez_compressed(CACHE / name, **arrays)
