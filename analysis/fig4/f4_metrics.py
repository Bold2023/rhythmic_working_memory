"""Selectivity, coherence, Hilbert pseudovalues and held-out LDA geometry."""
import numpy as np
from scipy import fft, signal, stats
from analysis.metrics import BLOCK, factors, geometry_values, mean_range, shared_lda

PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def assign_groups(eta, tie_draws):
    """Choose the highest feature midrank above 0.5, breaking ties at random."""
    ranks = (stats.rankdata(eta, method="average", axis=0) - 0.5) / len(eta)
    best = ranks.max(axis=1)
    ties = ranks == best[:, None]
    winner = np.argmax(np.where(ties, tie_draws[:len(eta)], -1), axis=1)
    group = np.where(best > 0.5, winner, 3)
    return group


def finite_mean(values):
    count = np.isfinite(values).sum(axis=-1)
    total = np.nansum(values, axis=-1)
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)


def spectral_metrics(z):
    """Compute coherence from Fourier coefficients normalized by sqrt(K * F)."""
    zh = z.conj().swapaxes(-1, -2)
    csd = z @ zh
    power = np.maximum(csd.diagonal(axis1=-2, axis2=-1).real, 0)
    scale = np.sqrt(power[:, :, None] * power[:, None, :])
    coherence = np.divide(np.abs(csd), scale, out=np.full_like(scale, np.nan), where=scale > 0)
    np.clip(coherence, 0, 1, out=coherence)
    diag = np.arange(z.shape[1])
    coherence[:, diag, diag] = 1
    # The small Hermitian Gram matrix has the same nonzero eigenvalues as the CSD.
    eig = np.linalg.eigvalsh(zh @ z)[:, -1]
    trace = power.sum(axis=1)
    gamma = np.divide(eig, trace, out=np.full_like(eig, np.nan), where=trace > 0)
    upper = np.triu_indices(z.shape[1], k=1)
    off = finite_mean(coherence[:, upper[0], upper[1]])
    return coherence, np.stack((gamma, off), axis=-1)


def build_theta_from_onsets(onsets_abs: np.ndarray, n_time: int):
    """Interpolate one cycle per onset interval to obtain unwrapped phase for each trial.

    Extrapolate before the first onset and after the last using the nearest interval.
    """
    onsets_abs = np.asarray(onsets_abs).astype(int)
    n_trial = onsets_abs.shape[0]
    theta = np.zeros((n_trial, n_time), dtype=float)

    for tr in range(n_trial):
        ons = onsets_abs[tr]
        iois = np.diff(ons)
        if iois.size == 0 or np.any(iois <= 0):
            raise ValueError(f"Trial {tr} requires at least two strictly increasing onsets.")

        phase_at_onset = 2 * np.pi * np.arange(ons.size)

        for k in range(ons.size - 1):
            t0, t1 = int(ons[k]), int(ons[k + 1])
            phi0, phi1 = phase_at_onset[k], phase_at_onset[k + 1]
            theta[tr, t0:t1] = np.linspace(phi0, phi1, t1 - t0, endpoint=False)

        t_first = int(ons[0])
        T0 = int(iois[0])
        if t_first > 0:
            theta[tr, :t_first] = np.linspace(
                -2 * np.pi * (t_first / (T0 + 1e-12)), 0.0, t_first, endpoint=False
            )

        t_last = int(ons[-1])
        Tn = int(iois[-1])
        if t_last < n_time:
            theta[tr, t_last:] = phase_at_onset[-1] + 2 * np.pi * np.arange(n_time - t_last) / (
                Tn + 1e-12
            )

    return theta


def shuffle_donors(n, orders, shifts):
    """Generate four within-bin shuffles using a distinct circular shift for each neuron."""
    donors = np.empty((4, n, 100), dtype=np.int16)
    for d in range(4):
        order = orders[d, :n]
        assert np.array_equal(np.sort(order), np.arange(n))
        assert len(np.unique(shifts[d])) == 100
        assert np.all((shifts[d] > 0) & (shifts[d] < n))
        donors[d, order] = order[(np.arange(n)[:, None] + shifts[d]) % n]
    assert np.all(donors != np.arange(n)[None, :, None])
    return donors


def sample_factors(h, a):
    fix, ds = int(a["fix"]), int(a["ds"])
    f0 = 1000 / int(a["ioi_ms"])
    freqs = fft.rfftfreq(ds - fix, d=0.01)
    band = (freqs >= 0.8 * f0) & (freqs <= 1.2 * f0)
    assert band.any()
    taper = signal.windows.dpss(ds - fix, 2.5, Kmax=4).astype(np.float32)
    return np.stack([factors(values[:, fix:ds].transpose(0, 2, 1), taper, band) for values in h])


def coherence(h, a, tie, order, shift):
    z = sample_factors(h, a)
    fit, held = a["fit"], a["heldout"]
    candidate = [np.flatnonzero(row) for row in a["bin_id"]]
    low = np.concatenate(candidate[:2])
    active = (z[:, low] != 0).any(axis=(1, 3)).all(axis=0)
    from f4_selectivity import SelectivityConfig, compute_eta2_for_trial_batch

    fix, ds, sd = int(a["fix"]), int(a["ds"]), int(a["stim"])
    scores = compute_eta2_for_trial_batch(
        h[:, fit, fix:ds].reshape(-1, ds - fix, 100).transpose(0, 2, 1),
        a["onsets"][:, fit].reshape(2 * len(fit), -1),
        np.tile(a["seq"][fit], (2, 1)),
        SelectivityConfig(stim_len_steps=sd, pre_len_steps=10),
        n_id=8,
    )
    group = np.full(100, 4)
    group[active] = assign_groups(scores[active], tie)
    i, j = np.triu_indices(100, k=1)
    use = [
        ((group[i] == a) & (group[j] == b)) | ((group[i] == b) & (group[j] == a)) for a, b in PAIRS
    ]
    means, matrix = np.zeros((8, 4)), np.zeros((2, 100, 100))
    counts = np.zeros_like(matrix, dtype=int)
    pair_means = np.empty((2, len(held), len(use)))
    single = np.empty((2, len(held), 2), dtype=np.float32)
    for c in range(2):
        for start in range(0, len(held), BLOCK):
            sl = slice(start, start + BLOCK)
            idx = held[sl]
            coh, single[c, sl] = spectral_metrics(z[c, idx])
            for k, edge in enumerate(use):
                pair_means[c, sl, k] = finite_mean(coh[:, i[edge], j[edge]])
            take = np.isin(idx, low)
            matrix[c] += np.nansum(coh[take], axis=0)
            counts[c] += np.isfinite(coh[take]).sum(0)
    mats = np.divide(matrix, counts, out=np.full_like(matrix, np.nan), where=counts > 0)
    regularities = []
    for b, idx in enumerate(candidate):
        c = int(b < 7)
        fc = z[c, idx]
        donors = shuffle_donors(len(idx), order[b], shift[b])
        real, shuffle = [], []
        for start in range(0, len(idx), BLOCK):
            sl = slice(start, start + BLOCK)
            real.append(spectral_metrics(fc[sl])[1])
            shuffle.append(
                np.mean([spectral_metrics(fc[d[sl], np.arange(100)])[1] for d in donors], axis=0)
            )
        means[b] = np.r_[
            np.nanmean(np.concatenate(real), axis=0), np.nanmean(np.concatenate(shuffle), axis=0)
        ]
        regularities.append(np.median(a["regularity"][c, idx]))
    paired = np.isfinite(pair_means).all(0)
    pair_out = np.stack([np.nanmean(np.where(paired, p, np.nan), axis=0) for p in pair_means])
    return dict(
        csd=means, matrices=mats, subgroup=group, active=active,
        subgroup_means=pair_out, selectivity=scores, bin_R=regularities,
        csd_trial=single,
        low_pair_ids=a["pair_ids"][low],
    )


def unit_metrics(h, a, active):
    f0 = 1000 / int(a["ioi_ms"])
    B, A = signal.butter(4, [0.6 * f0, 1.4 * f0], fs=100, btype="band")
    fix, ds = int(a["fix"]), int(a["ds"])
    assert h.shape[2] == int(a["de"]) and ds < h.shape[2]
    held = a["heldout"]
    u = np.flatnonzero(active)
    n = len(held)
    bins = [np.searchsorted(held, np.flatnonzero(mask)) for mask in a["bin_id"]]
    assert all(
        np.array_equal(held[ix], np.flatnonzero(mask)) for ix, mask in zip(bins, a["bin_id"])
    )

    reg = a["regularity"][:, held]
    data = np.full((2, 8, 100), np.nan)
    r_eta = np.full((2, 100), np.nan)
    # Pool both conditions for trial-level pseudovalues of evoked power and PLV.
    by_trial = np.full((2, 100, 2 * n), np.nan)
    demod = []
    for c in range(2):
        theta = build_theta_from_onsets(a["onsets"][c, held] + fix, n_time=ds)
        demod.append(np.exp(-1j * theta[:, fix:ds]))

    for j in range(0, len(u), 12):
        group = u[j : j + 12]
        y = [h[c, :, :ds].transpose(0, 2, 1)[held[:, None], group] for c in range(2)]
        # Apply zero-phase filtering to fixation and Sample, then discard fixation.
        z = [signal.hilbert(signal.filtfilt(B, A, x, axis=-1), axis=-1)[..., fix:] for x in y]
        v = [np.exp(1j * np.angle(x)) * demod[c][:, None, :] for c, x in enumerate(z)]
        # Both power and PLV are averaged over the entire Sample.
        for b, ids in enumerate(bins):
            c = int(b < 7)
            data[0, b, group] = (abs(z[c][ids].mean(0)) ** 2).mean(-1)
            data[1, b, group] = abs(v[c][ids].mean(0)).mean(-1)
        za, va = np.concatenate(z, axis=0), np.concatenate(v, axis=0)
        za_avg, va_avg = za.mean(0), va.mean(0)
        P = (abs(za_avg) ** 2).mean(-1)
        L = abs(va_avg).mean(-1)
        r_eta[:, group] = np.stack((P, L))
        N = len(za)
        # Compute exact leave-one-out pseudovalues for both metrics.
        for start in range(0, N, 100):
            sl = slice(start, start + 100)
            p0 = (abs((N * za_avg - za[sl]) / (N - 1)) ** 2).mean(-1)
            v0 = abs((N * va_avg - va[sl]) / (N - 1))
            by_trial[0, group, sl] = (N * P - (N - 1) * p0).T
            by_trial[1, group, sl] = (N * L - (N - 1) * v0.mean(-1)).T
    return dict(bins=data, unit_average=r_eta, trial_all=by_trial, held_R=reg)


def geometry(key, b, h, xu):
    tr, te = b['fit'], b['heldout']
    assert len(tr) == 301 and len(te) == 899 and b['stim'] == 10 and b['gap_width'] >= 5
    a = b['fix'] + b['onsets']
    assert np.all(a[:, :, :-1] + 15 <= a[:, :, 1:])
    pos = np.broadcast_to(np.arange(6), b['seq'].shape)
    data = {}
    for state, v in [('h', h), ('xu', xu)]:
        def win(l, r):
            return np.stack([mean_range(v[c], a[c] + l, a[c] + r) for c in range(2)])
        # Include stimulus-window efficacy in the six-test Benjamini–Hochberg correction.
        windows = [('samewin', win(0, 10))]
        if state == 'xu':
            windows.append(('poststim', win(10, 15)))
        for window, sample in windows:
            centered = sample - sample[:, tr].mean((0, 1), dtype=float)
            for feature, x, y in [('Position', sample, pos), ('Direction', centered, b['seq'])]:
                mean, w = shared_lda(x[:, tr].reshape(-1, 100), np.tile(y[tr].ravel(), 2))
                z = (x[:, te].reshape(2, -1, 100) - mean) @ w
                lab = y[te].ravel()
                tag = f'{state}_{window}_{feature}'
                data[tag] = geometry_values([z[:, lab == j] for j in np.unique(lab)])
                if key == 'C6_IOI400_3' and tag in ('h_samewin_Position', 'xu_poststim_Position'):
                    data['xy_' + tag] = z[:, :, :2]
                    data['labels_' + tag] = lab
    return data
