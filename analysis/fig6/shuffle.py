"""Shuffle selected units at delay onset and simulate through the response period."""
import time
import numpy as np
import torch
import torch.nn.functional as F
from common import order, setup, device, save_arrays
from analysis import recurrent as osc

DOSES = (15, 30, 50, 100)
N = 800
D = 12


def draw_maps(flags):
    # Draw donor permutations within each response class to preserve the
    # random number sequence used for the subsequent unit shuffles.
    rng = np.random.default_rng(606)
    for _ in range(D):
        for label in [True, False]:
            rng.permutation(np.flatnonzero(flags == label))
    priority = rng.random((D, N, 100)).argsort(2).astype("uint8")
    ranks = np.argsort(priority, axis=-1)
    identity = np.broadcast_to(np.arange(100, dtype="uint8"), priority.shape)
    maps = []
    for pct in DOSES:
        chosen = ranks[..., :pct]
        channels = []
        for _ in range(3):
            m = identity.copy()
            np.put_along_axis(m, chosen, rng.permuted(chosen, axis=-1), axis=-1)
            assert np.all(m[priority >= pct] == identity[priority >= pct])
            assert (np.sort(m, axis=-1) == identity).all()
            channels.append(m)
        maps.append(np.stack(channels, axis=2))
    return torch.as_tensor(np.stack(maps), dtype=torch.long, device=device)


@torch.jit.script
def response_resume(
    drive: torch.Tensor,
    init: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor,
    ad: torch.Tensor,
    af: torch.Tensor,
    ubase: torch.Tensor,
    alpha: torch.Tensor,
    dt: float,
    start: int,
):
    h, x, u = init[0], init[1], init[2]
    response = torch.jit.annotate(list[torch.Tensor], [])
    for t in range(drive.size(0)):
        x = torch.clamp(x + ad * (1 - x) - dt * u * x * h, 0.0, 1.0)
        u = torch.clamp(u + af * (ubase - u) + dt * ubase * (1 - u) * h, 0.0, 1.0)
        current = drive[t] + F.linear(u * x * h, w.t(), bias)
        # Keep the current sum separate from the CUDA state update to preserve float32 rounding.
        h = torch.relu(h * (1 - alpha) + current.contiguous() * alpha)
        if t >= start:
            response.append(h)
    return torch.stack(response)


@torch.inference_mode()
def run(model, *, warmup=True):
    # Figure 6F uses the same paired trials as Figure 2.
    ctx, onsets = setup(model, "fig2")
    net, p = ctx.net, ctx.p
    changed = (ctx.seq != ctx.test).any(1)
    assert len(changed) == N and changed.sum() == 400
    maps = draw_maps(changed)
    flags = torch.as_tensor(changed, device=device)
    assert ctx.response == ctx.res + 1 and ctx.full - ctx.response == 9 and not net.is_noise
    args = (
        net.h2h.effective_weight(),
        net.h2h.bias,
        p["alpha_std"],
        p["alpha_stf"],
        p["U"],
        net.unit_alpha,
        float(p["dt_sec"]),
        ctx.response - ctx.ds,
    )

    def scores(y):
        # Accuracy uses all nine response steps. The margin uses the first eight.
        correct = (y.argmax(-1) == 1 + flags.long()).all(0)
        margin = (y[:8, ..., 1] - y[:8, ..., 2]).mean(0) * (1 - 2 * flags.float())
        return torch.stack([correct, margin], -1)

    states = torch.empty((6, N, 3, 100), device=device)
    raw = torch.empty((6, N, 2), device=device)
    for j, schedule in enumerate(onsets):
        drive = ctx.inputs(np.arange(N), schedule)
        if j == 0:
            drive_tail = drive[ctx.ds :].copy()
            tail = net.input2h(torch.as_tensor(drive_tail, device=device)).contiguous()
        assert np.array_equal(drive_tail, drive[ctx.ds :])
        h, x, u, y = osc.scripted_forward(net, torch.as_tensor(drive, device=device))
        raw[j] = scores(y[ctx.response :])
        states[j] = torch.stack([v[ctx.ds - 1] for v in (h, x, u)], 1)
        del h, x, u, y

    def resume(src):
        initial = src.permute(2, 0, 1, 3).contiguous()
        yh = response_resume(tail, initial, *args)
        return scores(net.h2output(yh))

    checks = resume(states)
    assert torch.equal(checks[..., 0], raw[..., 0])
    # Warm up the kernel for 12 draws to match the two donor control calls
    # that preceded the original permutation measurements.
    if warmup:
        for _ in range(2):
            resume(states[:1].expand(D, -1, -1, -1))
    ans = torch.empty((2, 4, 6, D, N, 2), device=device)
    for b in range(6):
        base = states[b].expand(D, -1, -1, -1)
        for j in range(len(DOSES)):
            shuffled = base.gather(3, maps[j])
            for s, sl in enumerate((slice(0, 1), slice(1, 3))):
                modified = base.clone()
                modified[:, :, sl] = shuffled[:, :, sl]
                ans[s, j, b] = resume(modified)
    assert torch.isfinite(ans).all()
    save_arrays(model + "_F.npz", raw=raw.cpu().numpy(), out=ans.cpu().numpy())


def main():
    tic = time.time()
    for i, model in enumerate(order):
        run(model, warmup=i == 0)
        print("F", model, round(time.time() - tic, 1), flush=True)


if __name__ == "__main__":
    main()
