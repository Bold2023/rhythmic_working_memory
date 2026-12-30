"""Shared discriminant geometry, spectral factors and phase measurements."""
import numpy as np
from scipy import fft, linalg, signal
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

SHRINKAGE = 0.30
BLOCK = 96
K = 4


def geometry_values(groups):
    centroids = np.stack([x.mean(axis=-2) for x in groups], axis=-2)
    radial_sum = sum(
        np.linalg.norm(x - centroids[..., d, None, :], axis=-1).sum(axis=-1)
        for d, x in enumerate(groups)
    )
    within = radial_sum / sum(g.shape[-2] for g in groups)
    left, right = np.triu_indices(len(groups), 1)
    between = np.linalg.norm(centroids[..., left, :] - centroids[..., right, :], axis=-1).mean(
        axis=-1
    )
    return between / within


def shared_lda(train, classes):
    """Compute whitened canonical axes for shrinkage LDA fitted with LSQR."""
    train = train.astype(np.float64)
    mean, scale = train.mean(axis=0), train.std(axis=0)
    scale[scale < 1e-8] = 1
    scaled = (train - mean) / scale
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=SHRINKAGE).fit(scaled, classes)
    center = lda.priors_ @ lda.means_
    chol = linalg.cholesky(lda.covariance_, lower=True)
    weighted = ((lda.means_ - center) * np.sqrt(lda.priors_)[:, None]).T
    between = linalg.solve_triangular(chol, weighted, lower=True)
    axes, _, _ = linalg.svd(between, full_matrices=False)
    dof = len(lda.classes_) - 1
    basis = linalg.solve_triangular(chol.T, axes[:, :dof], lower=False)
    np.testing.assert_allclose(basis.T @ lda.covariance_ @ basis, np.eye(dof), atol=1e-8)
    return mean + scale * center, basis / scale[:, None]


def mean_range(h, start, stop):
    assert np.all(start >= 0) and np.all(start < stop) and np.all(stop <= h.shape[1])
    output = np.empty((*start.shape, h.shape[-1]), np.float32)
    for i in range(0, len(h), 128):
        s = slice(i, i + 128)
        c = np.pad(np.cumsum(h[s], axis=1, dtype=np.float64), ((0, 0), (1, 0), (0, 0)))
        index = np.arange(len(c))[:, None]
        output[s] = (c[index, stop[s]] - c[index, start[s]]) / (stop[s] - start[s])[..., None]
    return output


def project(h, basis):
    lo, hi, m, s, w, offset = basis
    out = np.empty(h.shape[:-1], dtype=np.float64)
    for first in range(0, len(h), 128):
        sl = slice(first, first + 128)
        z = np.clip((np.clip(h[sl], lo, hi) - m) / s, -10, 10)
        out[sl] = z @ w - offset
    return out


def robust_axis(arrays, ids, start, stop, rng):
    # Weight the retained principal components by their explained variance.
    length = stop - start
    n = len(ids) * len(arrays) * length
    draw = rng.choice(n, size=min(n, 50000), replace=False)
    c = draw // (length * len(ids))
    pair = ids[(draw // length) % len(ids)]
    time = draw % length + start
    data = np.empty((len(draw), arrays[0].shape[-1]))
    for i, array in enumerate(arrays):
        use = c == i
        data[use] = array[pair[use], time[use]]
    lo, hi = np.percentile(data, [0.1, 99.9], axis=0)
    data = np.clip(data, lo, hi)
    center = data.mean(axis=0)
    stdev = np.maximum(data.std(axis=0), 1e-3)
    z = np.clip((data - center) / stdev, -10, 10)
    fit = PCA(svd_solver="full").fit(z)
    k = np.searchsorted(np.cumsum(fit.explained_variance_ratio_), 0.90) + 1
    evr = fit.explained_variance_ratio_[:k]
    axis = (evr / evr.sum()) @ fit.components_[:k]
    return lo, hi, center, stdev, axis, fit.mean_ @ axis


def factors(sample, taper, band):
    result = np.empty((*sample.shape[:2], K * band.sum()), dtype=np.complex64)
    for first in range(0, len(sample), BLOCK):
        sl = slice(first, first + BLOCK)
        t = sample[sl] - sample[sl].mean(axis=-1, keepdims=True)
        x = fft.rfft(t[:, :, None, :] * taper, axis=-1)[..., band]
        result[sl] = x.reshape(*t.shape[:2], -1) / np.sqrt(K * band.sum())
    return result


def _causal_complex_phase_amp(
    signals,
    fs,
    f_low_hz,
    f_high_hz,
    n_sigma=4.0,
    max_support_sec=0.45,
):
    """Estimate phase and amplitude with a causal filter of bounded duration and left padding."""
    signals = np.asarray(signals, dtype=float)
    if signals.ndim != 2:
        raise ValueError("signals must have shape (n_trial, n_time)")

    f_c = 0.5 * (f_low_hz + f_high_hz)
    bw = max(float(f_high_hz - f_low_hz), 1e-3)

    sigma_f = bw / 2.355
    sigma_t = 1.0 / (2.0 * np.pi * sigma_f)

    raw_kernel_len = max(3, int(np.ceil(n_sigma * sigma_t * fs)))
    max_support_steps = max(3, int(np.round(max_support_sec * fs)))
    kernel_len = min(raw_kernel_len, max_support_steps)

    lags = np.arange(kernel_len, dtype=float) / fs
    kernel = np.exp(-(lags**2) / (2.0 * sigma_t**2)) * np.exp(-2j * np.pi * f_c * lags)
    kernel = kernel / np.sqrt(np.sum(np.abs(kernel) ** 2))

    pad_len = kernel_len
    pad = np.repeat(signals[:, :1], pad_len, axis=1)

    padded = np.concatenate([pad, signals], axis=1)
    z_pad = signal.lfilter(kernel, [1.0], padded, axis=-1)
    z = z_pad[:, pad_len : pad_len + signals.shape[1]]

    return np.angle(z), np.abs(z)
