"""Replay paired sequences under two Sample timing conditions without injected noise."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from f4_onsets import OnsetGenerator

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from analysis import recurrent as osc
from analysis.recurrent import fixed_context

CHECKPOINTS = ROOT / "models"
N_PAIRS = 1200


@torch.inference_mode()
def paired(model_id, bank, device="cpu"):
    """Replay both schedules and return firing rates and synaptic efficacies."""
    device = torch.device(device)
    c = torch.load(CHECKPOINTS / (model_id + ".pth"), map_location="cpu", weights_only=True)
    context = fixed_context(c, device)
    net, de = context.net, context.de
    assert (context.fix, context.stim, context.ds, de, context.res) == tuple(
        int(bank[k]) for k in ("fix", "stim", "ds", "de", "res")
    )
    context.seq, context.test, context.source = bank["seq"], bank["test_seq"], bank
    n = len(bank["seq"])
    h, xu = [np.empty((2, n, de, 100), dtype=np.float32) for _ in range(2)]
    for side in range(2):
        for i in range(0, n, 128):
            ix = np.arange(i, min(n, i + 128))
            onset = bank["onsets"][side, ix]
            drive = context.inputs(ix, onset)
            x = torch.as_tensor(drive, device=device)
            hr, sx, su, _ = osc.scripted_forward(net, x)
            h[side, ix] = hr[:de].transpose(0, 1).cpu().numpy()
            tmp = sx[:de] * su[:de]
            xu[side, ix] = tmp.transpose(0, 1).cpu().numpy()
    return h, xu


@lru_cache(None)
def standard_trials(ioi_ms):
    cp = torch.load(CHECKPOINTS / f"C6_IOI{ioi_ms}_1.pth", map_location="cpu", weights_only=True)
    ctx = fixed_context(cp, torch.device("cpu"))
    k = ctx.items
    assert k == 6 and int(cp["params"]["inter_onset_interval"]) == int(ioi_ms)
    rng = np.random.default_rng(202611251)
    seq = rng.integers(0, 8, size=(2400, k))
    test = seq.copy()
    change = np.repeat([0, k // 2], 1200)
    for i, count in enumerate(change):
        pos = rng.choice(k, int(count), replace=False)
        test[i, pos] = (test[i, pos] + 1) % 8
    g = OnsetGenerator(rng=np.random.default_rng(202611322), **cp["params"])
    rhy, ton = g.generate_onsets("rhythmic")
    arr = np.stack([g.generate_onsets("arrhythmic")[0] for _ in seq])
    on = np.stack([np.broadcast_to(rhy, arr.shape), arr])
    return dict(
        seq=seq,
        test=test,
        change=change,
        onsets=on,
        test_onsets=ton,
        fix=ctx.fix,
        ds=ctx.ds,
        de=ctx.de,
        res=ctx.res,
        stim=ctx.stim,
    )


def regularity(onsets):
    d = np.diff(onsets, axis=-1)
    return 1 - d.std(axis=-1, ddof=0) / d.mean(axis=-1)


def build_bank(items, ioi_ms):
    assert items == 6
    a = standard_trials(ioi_ms)
    change = a["change"]
    rng = np.random.default_rng(121426 + items)
    ids = np.sort(
        np.r_[
            rng.choice(np.flatnonzero(change == 0), N_PAIRS // 2, replace=False),
            rng.choice(np.flatnonzero(change == items // 2), N_PAIRS // 2, replace=False),
        ]
    )
    seq, on, test = a["seq"][ids], a["onsets"][:, ids], a["test"][ids]
    bank = dict(
        seq=seq,
        onsets=on,
        test_seq=test,
        test_onsets=a["test_onsets"],
        pair_ids=ids,
        half_change=change[ids] > 0,
        regularity=regularity(on),
        **{k: int(a[k]) for k in ("fix", "ds", "de", "res", "stim")},
    )
    _, group = np.unique(seq, axis=0, return_inverse=True)
    heldout, fit = next(
        StratifiedGroupKFold(4, shuffle=True, random_state=19).split(
            seq, bank["half_change"], group
        )
    )
    assert not np.intersect1d(group[heldout], group[fit]).size
    r = bank["regularity"]
    bins = np.array_split(heldout[np.argsort(r[1, heldout], kind="stable")], 7)
    rng.shuffle(heldout)
    bins += [np.sort(heldout[: len(bins[0])])]
    assert min(map(len, bins)) > 100
    assert (np.diff(on, axis=-1) >= bank["stim"]).all()
    assert np.all(on[..., -1] + bank["stim"] == bank["ds"] - bank["fix"])
    return dict(
        **bank,
        ioi_ms=int(ioi_ms),
        fit=np.sort(fit),
        heldout=np.sort(heldout),
        bin_id=np.stack([np.isin(np.arange(len(seq)), b) for b in bins]),
        gap_width=int((np.diff(on, axis=-1) - bank["stim"]).min()),
    )


@lru_cache(None)
def bank(ioi):
    return build_bank(6, int(ioi))
