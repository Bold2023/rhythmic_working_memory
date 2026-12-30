"""Decode item directions at each time point with five folds grouped by sample sequence."""
import numpy as np
import torch
from common import setup, order, save_arrays
from analysis import recurrent as osc
import torch.nn.functional as F, time
from sklearn.model_selection import GroupKFold


def g(x):
    return torch.as_tensor(x, device="cuda")


def decode(z, mask, y):
    # Standardize within each training fold. The one-vs-rest squared hinge SVM
    # uses C = 0.1 and penalizes the intercept.
    N = len(z)
    a = mask.expand(N, -1, -1, -1).reshape(-1, 800, 1)
    X = z[:, None].expand(-1, 5, -1, -1).reshape(-1, 800, 100)
    X = X - (X * a).sum(1, True) / a.sum(1, True)
    X = X / ((X.square() * a).sum(1, True) / a.sum(1, True)).sqrt().clamp_min(1e-10)
    X = F.pad(X, (0, 1), value=1)
    T = X.transpose(1, 2)
    H = T @ (a * X) + 5 * torch.eye(101, device="cuda")
    M = torch.linalg.inv_ex(H)[0]
    v = w = torch.zeros((N * 5, 101, 8), device="cuda")
    for j in range(48):
        grad = T @ ((X @ v - y).mul_(y).clamp_max_(0).mul_(y).mul_(a)) + 5 * v
        u = v - M @ grad
        v = u + (j / (j + 3)) * (u - w)
        w = u
    out = X @ w
    correct = (out.argmax(2) == y.argmax(1)) * (1 - a[:, :, 0])
    return correct.reshape(N, -1).sum(1) / 800


@torch.inference_mode()
def run(k, sides=range(6)):
    c, on = setup(k)
    L = c.de - c.fix - c.stim
    _, groups = np.unique(c.seq, axis=0, return_inverse=True)
    mask = np.ones((5, 800, 1), np.float32)
    for j, (_, te) in enumerate(GroupKFold(5).split(c.seq, groups=groups)):
        mask[j, te] = 0
    mask = g(mask)
    Y = [F.one_hot(g(y.astype("int64")), 8).float() * 2 - 1 for y in c.seq.T]
    curves = [[], []]
    for side in sides:
        s = on[side]
        ids = np.arange(800)
        x = c.inputs(ids, s)
        # Match test onsets to sample onsets so every item has the same decoding window.
        x[c.de : c.res, :, :-1] = 0
        for i in range(6):
            x[c.de + s[:, i] + np.arange(c.stim)[:, None], ids, :-1] = c.tuning[c.test[:, i]]

        inputs = g(x[: c.res])
        h, xx, uu, _ = osc.scripted_forward(c.net, inputs)
        eff = xx * uu
        del xx, uu
        for signal, z in enumerate([h, eff]):
            acc = []
            for i in range(6):
                start = g(c.fix + s[:, i] + c.stim)
                assert np.all(c.fix + s[:, i] + c.stim + L == c.de + s[:, i])
                blocks = [
                    decode(
                        z[start + torch.arange(t, min(t + 48, L), device="cuda")[:, None], g(ids)],
                        mask,
                        Y[i],
                    )
                    for t in range(0, L, 48)
                ]
                acc.append(torch.cat(blocks))
            curves[signal].append(torch.stack(acc).cpu().numpy())
        del z, h, eff
    return np.asarray(curves)


def main():
    tic = time.time()
    for k in order:
        h, xu = run(k)
        save_arrays(k + "_D.npz", activity=h, efficacy=xu)
        print("D", k, round(time.time() - tic, 1), flush=True)


if __name__ == "__main__":
    main()
