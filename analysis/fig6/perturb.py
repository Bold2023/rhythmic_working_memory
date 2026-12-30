"""Independently shuffle synaptic resources and utilization after the third sample item."""
import torch
import numpy as np
import pandas as pd
from common import CACHE, setup, order
from analysis import recurrent as osc
import torch.nn.functional as F


def gpu(x):
    return torch.as_tensor(x, device="cuda")


def simulate(c, drive, ends, target):
    net = c.net
    w, b = net.h2h.effective_weight().t(), net.h2h.bias
    p = c.p
    ad, af, U, alpha, dt = (
        p["alpha_std"],
        p["alpha_stf"],
        p["U"],
        net.unit_alpha,
        float(p["dt_sec"]),
    )
    assert net.masse_update and c.full - c.response == 9
    start = int(ends.min()) // 5 * 5
    active = torch.arange(start, c.full, device="cuda")[:, None, None] >= ends[None, :, None]
    st = torch.zeros((3, len(ends), 100), device="cuda")
    buf = torch.zeros_like(drive[:5])
    mask = torch.zeros_like(active[:5])
    trace = torch.zeros_like(buf)

    def step():
        h, x, u = st.unbind()
        for i in range(5):
            xx = (x + ad * (1 - x) - dt * u * x * h).clamp(0, 1)
            uu = (u + af * (U - u) + dt * U * (1 - u) * h).clamp(0, 1)
            hh = torch.relu(h * (1 - alpha) + (buf[i] + F.linear(uu * xx * h, w, b)) * alpha)
            h, x, u = [torch.where(mask[i], new, old) for new, old in ((hh, h), (xx, x), (uu, u))]
            trace[i].copy_(h)
        st[0].copy_(h)
        st[1].copy_(x)
        st[2].copy_(u)

    for _ in range(3):
        step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        step()

    def run(state):
        # Keep graph inputs and parameters alive.
        _ = step
        st.copy_(state)
        ok = torch.ones_like(target, dtype=torch.bool)
        for t in range(start, c.full, 5):
            buf.copy_(drive[t : t + 5])
            mask.copy_(active[t - start : t - start + 5])
            graph.replay()
            if t + 5 > c.response:
                # Panel E scores only the first eight response steps.
                y = net.h2output(trace[max(0, c.response - t) : c.response + 8 - t])
                ok.logical_and_((y.argmax(-1) == target).all(0))
        return ok

    return run


@torch.no_grad()
def measure(model):
    c, schedule = setup(model)
    labels = (c.seq != c.test).any(1)
    key2 = np.random.default_rng(601216).random((12, 800, 100))
    nr, n, k = schedule.shape
    print(model, n, k, c.ds, c.de, c.full, flush=True)
    assert (nr, n, k) == (6, 800, c.items) and not c.net.is_noise and c.full % 5 == 0
    assert labels.sum() == 400
    target = gpu(np.tile(labels.astype(int) + 1, nr))
    ends = (c.fix + schedule[:, :, k // 2 - 1] + c.stim).astype(int).reshape(-1)
    drive = torch.empty((c.full, nr * n, 100), device="cuda")
    states = []
    for j, on in enumerate(schedule):
        for i in range(0, n, 400):
            ids = np.arange(i, i + 400)
            idx = slice(j * n + i, j * n + i + 400)
            inp = gpu(c.inputs(ids, on[ids]))
            drive[:, idx] = c.net.input2h(inp)
            h, x, u, y = osc.scripted_forward(c.net, inp)
            states.append(
                torch.stack([v[gpu(ends[idx] - 1), gpu(np.arange(400))] for v in (h, x, u)])
            )
            del h, x, u, y
    st = torch.cat(states, dim=1)
    sim = simulate(c, drive, gpu(ends), target)
    raw = sim(st)
    af, ad = [c.p[key].flatten().cpu().numpy() for key in ("alpha_stf", "alpha_std")]
    E = (c.net.h2h.ei_matrix[:, 0] > 0).cpu().numpy()
    keys = np.random.default_rng(601215).random((12, n, 100))

    def scores(v):
        acc = v.reshape(-1, nr, n).double().mean((0, 2)).cpu().numpy() * 100
        return acc[0], acc[1:].mean()

    r, a = scores(raw)
    rows = []
    for group, mask in [("STF", af < ad), ("STD", af > ad)]:
        assert mask.sum() == 50 and E[mask].sum() == 40
        units = np.flatnonzero(mask)
        order = units[keys[:, :, mask].argsort(axis=2)]
        results = []
        for rep, ix in enumerate(order):
            src = st.clone()
            for j, key in enumerate([ix, units[key2[rep][:, mask].argsort(axis=1)]], 1):
                src[j, :, gpu(units)] = st[j].gather(1, gpu(key).repeat(nr, 1))
            results.append(sim(src))
        sr, sa = scores(torch.stack(results))
        rows.append(
            dict(
                model=model,
                group=group,
                raw_rhy=r,
                raw_arr=a,
                after_rhy=sr,
                after_arr=sa,
                rhy_loss=r - sr,
                arr_loss=a - sa,
                delta=(r - sr) - (a - sa),
            )
        )
        print(group, round(r - sr, 3), round(a - sa, 3), flush=True)
    return rows


def main():
    with torch.cuda.stream(torch.cuda.Stream()):
        for k in order:
            pd.DataFrame(measure(k)).to_csv(CACHE / (k + "_E.csv"), index=False)


if __name__ == "__main__":
    main()
