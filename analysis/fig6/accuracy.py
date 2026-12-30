"""Replay networks and decode held-out item directions at 10 ms intervals."""
import time
import numpy as np
import torch
from common import order, device, load_model, ROOT, save_arrays
from analysis import recurrent as osc
from analysis.metrics import _causal_complex_phase_amp, project, robust_axis


def causal_phase(trace, f0=2.5):
    return _causal_complex_phase_amp(trace, 100.0, 0.8 * f0, 1.2 * f0)


@torch.no_grad()
def predict(x, y, fold):
    # x has shape (time, trial, feature). Columns of w index items and directions.
    labels = torch.nn.functional.one_hot(y.long(), 8).flatten(1).float() * 2 - 1
    result = torch.empty((*x.shape[:2], y.shape[1]), device=x.device, dtype=torch.bool)
    for f in range(5):
        train, test = fold != f, fold == f
        a, b = x[:, train], x[:, test]
        sd, m = torch.std_mean(a, dim=1, unbiased=False, keepdim=True)
        sd = torch.where(sd > 1e-12, sd, 1.0)

        def design(z):
            z = (z - m) / sd
            return torch.cat((z, torch.ones_like(z[:, :, :1])), 2)

        a, b = design(a), design(b)
        target = labels[train]
        # Precondition each time point independently using an upper bound on the Hessian.
        gram = a.transpose(1, 2) @ a
        gram.diagonal(dim1=1, dim2=2).add_(5.0)
        inv = torch.linalg.inv(torch.linalg.cholesky(gram)).transpose(1, 2)
        z = a @ inv
        reg = 5 * (inv.transpose(1, 2) @ inv)
        w = torch.zeros((len(x), 101, target.shape[1]), device=x.device)
        v = w
        # Each column minimizes a squared hinge loss with L2 regularization.
        # With C = 0.1, the gradient coefficient is 1 / (2C) = 5.
        for i in range(140):
            residual = (1.0 - (z @ v) * target).clamp_min_(0).mul_(target)
            new = v + torch.baddbmm(z.transpose(1, 2) @ residual, reg, v, alpha=-1)
            v = new + (i / (i + 3)) * (new - w)
            w = new
        result[:, test] = (b @ (inv @ w)).unflatten(-1, (-1, 8)).argmax(-1) == y[test]
    return result.cpu().numpy()


def outgoing(ctx, ev, h):
    tr = {key[6:]: v for key, v in ev.items() if key.startswith("train_")}
    assert not set(map(tuple, tr["seq"])) & set(map(tuple, ev["seq"]))
    training, _ = replay(ctx, tr, "sample_onsets", train=True)
    ds, de, K = ctx.ds, ctx.de, ctx.items
    on = ev["sample_onsets"] + ctx.fix
    f0 = 1000.0 / ctx.p["inter_onset_interval"]
    htr = training.cpu().numpy()
    basis = robust_axis(htr, np.arange(400), 0, de, np.random.default_rng(82411))
    P = np.empty((6, 800, K - 1))
    for c in range(6):
        phase, amp = causal_phase(project(h[c, :, :ds].cpu().numpy(), basis), f0=f0)
        sign = 1 if np.median(np.diff(np.unwrap(phase[:, ctx.fix : ds], axis=1))) >= 0 else -1
        z = amp * np.exp(1j * sign * phase)
        for k in range(K - 1):
            gaps = on[c, :, k + 1] - on[c, :, k]
            for gap in np.unique(gaps):
                ids = np.flatnonzero(gaps == gap)
                times = on[c, ids, k, None] + np.arange(gap)
                assert times.max() < ds
                zz = z[ids[:, None], times]
                P[c, ids, k] = abs(zz @ np.exp(-2j * np.pi * np.arange(gap) / gap)) / abs(zz).sum(1)

    assert np.isfinite(P).all()

    return P


def load_bank(ioi, group):
    # Directions and folds are shared across IOIs. Only the onset times vary.
    with np.load(ROOT / "inputs" / f"fig6_{group}.npz") as bank:
        suffix = f"_{ioi}"
        return {key.removesuffix(suffix): bank[key] for key in bank.files
                if "onsets" not in key or key.endswith(suffix)}


@torch.inference_mode()
def replay(ctx, bank, key, train=False):
    ctx.seq, ctx.test, ctx.source = bank["seq"], bank["test_seq"], bank
    on = bank[key]
    n = len(ctx.seq)
    h = torch.empty((len(on), n, ctx.de, 100), device=device)
    eff = None if train else torch.empty_like(h)
    for j, schedule in enumerate(on):
        for i in range(0, n, 128):
            ids = np.arange(i, min(i + 128, n))
            drive = ctx.inputs(ids, schedule[ids])
            z, x, u, _ = osc.scripted_forward(ctx.net, torch.as_tensor(drive, device=device))
            h[j, ids] = z[: ctx.de].transpose(0, 1)
            if eff is not None:
                eff[j, ids] = (x[: ctx.de] * u[: ctx.de]).transpose(0, 1)
    return h, eff


def decode_wide(ctx, ev, model):
    h, eff = replay(ctx, ev, "sample_onsets")
    plv = outgoing(ctx, ev, h)
    gaps = np.diff(ev["sample_onsets"], axis=-1)
    R = 1 - gaps.std(axis=-1) / gaps.mean(axis=-1)
    keep = R.ravel() >= 0.5
    seq = np.tile(ev["seq"], (6, 1))[keep]
    folds = np.tile(ev["fold"], 6)[keep]
    _, groups = np.unique(seq, axis=0, return_inverse=True)
    assert all(len(np.unique(folds[groups == g])) == 1 for g in np.unique(groups))
    times = np.arange(ctx.fix, ctx.de)
    values = []
    for features in (h, eff):
        chunks = []
        for i in range(0, len(times), 64):
            t = times[i : i + 64]
            x = features.flatten(0, 1)[:, t].transpose(0, 1)[:, keep].contiguous()
            chunks.append(
                predict(x, torch.tensor(seq, device=device), torch.tensor(folds, device=device))
            )
        values.append(np.concatenate(chunks))
    on = ev["sample_onsets"].reshape(-1, 6)[keep] + ctx.fix
    save_arrays(
        model + "_AB.npz", correct=values, R=R.ravel()[keep], plv=plv[R >= 0.5], on=on, times=times
    )


def decode_paired(ctx, bank, model):
    h, eff = replay(ctx, bank, "onsets")
    times = np.arange(ctx.fix, ctx.de)
    seq = torch.tensor(bank["seq"], device=device)
    fold = torch.tensor(bank["cv"], device=device) - 1
    correct = np.empty((2, 2, 1200, 6, len(times)), bool)
    for j, features in enumerate((h, eff)):
        for side in range(2):
            for i in range(0, len(times), 128):
                x = features[side, :, times[i : i + 128]].transpose(0, 1).contiguous()
                correct[j, side, :, :, i : i + 128] = predict(x, seq, fold).transpose(1, 2, 0)
    save_arrays(model + "_C.npz", correct=correct, on=bank["onsets"] + ctx.fix, times=times)


def main():
    tic = time.time()
    for model in order:
        ctx = load_model(model)
        io = ctx.p["inter_onset_interval"]
        # Run C first to preserve the rounding of the first TorchScript call.
        decode_paired(ctx, load_bank(io, "paired"), model)
        decode_wide(ctx, load_bank(io, "wide"), model)
        print("A-C", model, round(time.time() - tic, 1), flush=True)


if __name__ == "__main__":
    main()
