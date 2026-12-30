"""PCA, Morlet power and amplitude-gated onset phase estimates."""
import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA
from analysis.metrics import _causal_complex_phase_amp

ONSET_AMP_QUANTILE = 0.25
ONSET_PHASE_BIN_WIDTH_DEG = 10.0
ONSET_SUPPORT_MIN_COUNT = 2
ONSET_DENSITY_GAMMA = 0.70
ONSET_SMOOTH_RADIUS = 1


def fit_pca_scores_auto_stable(
    data_sel,
    evr_threshold=0.90,
    max_fit_samples=50000,
    random_state=0,
    transform_chunk_size=100000,
    raw_clip_percentiles=(0.1, 99.9),
    z_clip=10.0,
    std_floor=1e-3,
):
    """Fit PCA to clipped, standardized activity and project all trials in chunks.

    Estimate percentile bounds, means and standard deviations on the fit sample.
    Retain enough components to reach the cumulative explained variance threshold.
    """
    rng = np.random.default_rng(random_state)

    n_trial, n_hidden, n_time = data_sel.shape
    X = np.transpose(data_sel, (0, 2, 1)).reshape(-1, n_hidden).astype(np.float64, copy=False)
    if not np.isfinite(X).all():
        raise FloatingPointError("PCA requires finite firing rates.")

    n_samples = X.shape[0]
    if n_samples > max_fit_samples:
        fit_idx = rng.choice(n_samples, size=max_fit_samples, replace=False)
    else:
        fit_idx = np.arange(n_samples)

    X_fit_raw = X[fit_idx]

    q_low = np.percentile(X_fit_raw, raw_clip_percentiles[0], axis=0)
    q_high = np.percentile(X_fit_raw, raw_clip_percentiles[1], axis=0)
    X_fit_raw = np.clip(X_fit_raw, q_low, q_high)

    mean_ = X_fit_raw.mean(axis=0)
    std_ = X_fit_raw.std(axis=0, ddof=0)
    std_safe = np.maximum(std_, std_floor)

    X_fit = (X_fit_raw - mean_) / std_safe
    X_fit = np.clip(X_fit, -z_clip, z_clip)

    n_fit_components = min(n_hidden, X_fit.shape[0])
    pca_full = PCA(n_components=n_fit_components, svd_solver="full", random_state=random_state)
    pca_full.fit(X_fit)

    evr_all = pca_full.explained_variance_ratio_
    if not np.isfinite(evr_all).all():
        raise FloatingPointError("PCA requires nonzero variance in the fit sample.")
    cum_evr_all = np.cumsum(evr_all)
    n_pcs = int(np.searchsorted(cum_evr_all, evr_threshold) + 1)
    n_pcs = min(n_pcs, len(evr_all))

    components = pca_full.components_[:n_pcs]
    evr_selected = evr_all[:n_pcs]
    evr_selected = evr_selected / np.maximum(evr_selected.sum(), 1e-12)

    scores_flat = np.empty((n_samples, n_pcs), dtype=np.float64)
    for start in range(0, n_samples, transform_chunk_size):
        end = min(start + transform_chunk_size, n_samples)
        raw_chunk = np.clip(X[start:end], q_low, q_high)
        X_chunk = (raw_chunk - mean_) / std_safe
        X_chunk = np.clip(X_chunk, -z_clip, z_clip)
        scores_flat[start:end] = np.dot(X_chunk, components.T)

    scores = scores_flat.reshape(n_trial, n_time, n_pcs).transpose(0, 2, 1)

    if not np.all(np.isfinite(scores)):
        raise FloatingPointError("Non-finite values detected in PCA scores.")

    return scores, evr_selected


def compute_composite_neural_signal(pc_scores, pc_weights):
    """Average component scores using their shares of explained variance."""
    w = np.asarray(pc_weights, dtype=np.float64)
    w = w / np.maximum(w.sum(), 1e-12)
    return np.tensordot(w, pc_scores, axes=(0, 1))


def compute_morlet_power_batch(signals, fs, freqs_hz):
    """Compute Morlet power for each trial, frequency and time step."""
    n_trial, n_time = signals.shape
    n_freq = len(freqs_hz)

    n_cycles = np.linspace(2.0, 5.0, n_freq)

    power = np.zeros((n_trial, n_freq, n_time), dtype=np.float64)

    for fi, (f, cyc) in enumerate(zip(freqs_hz, n_cycles)):
        sigma_t = cyc / (2 * np.pi * f)
        half_width_sec = 4.0 * sigma_t
        half_width_samp = int(np.ceil(half_width_sec * fs))
        t = np.arange(-half_width_samp, half_width_samp + 1) / fs

        wavelet = np.exp(2j * np.pi * f * t) * np.exp(-(t**2) / (2 * sigma_t**2))
        wavelet /= np.sqrt(np.sum(np.abs(wavelet) ** 2))

        conv = signal.fftconvolve(signals, wavelet[None, :], mode="same")
        power[:, fi, :] = np.abs(conv) ** 2

    return power


def compute_detrended_response(sample_spec, freq_mults, sigma_mult=0.30, eps=1e-12):
    """Subtract the Gaussian-smoothed trend from the log spectrum."""
    if not np.isfinite(sample_spec).all() or np.any(sample_spec < 0):
        raise FloatingPointError("Morlet power must be finite and nonnegative.")
    log_spec = np.clip(np.log(sample_spec + eps), -12.0, 12.0)

    delta_m = np.median(np.diff(freq_mults))
    sigma_pts = max(sigma_mult / max(delta_m, 1e-12), 1.0)

    trend = gaussian_filter1d(log_spec, sigma=sigma_pts, axis=1, mode="nearest")
    return log_spec - trend


def compute_oneway_anova_stats(Y, groups):
    """Compute one-way ANOVA and bounded omega-squared at each frequency."""
    Y = np.asarray(Y, dtype=np.float64)
    groups = np.asarray(groups)
    uniq = np.unique(groups)

    n_trial, n_freq = Y.shape
    k = len(uniq)

    grand_mean = Y.mean(axis=0)
    ss_between = np.zeros(n_freq)
    ss_within = np.zeros(n_freq)

    for g in uniq:
        idx = np.where(groups == g)[0]
        Yg = Y[idx]
        ng = len(idx)
        mg = Yg.mean(axis=0)
        ss_between += ng * (mg - grand_mean) ** 2
        ss_within += np.sum((Yg - mg) ** 2, axis=0)

    dfb = k - 1
    dfw = n_trial - k
    msb = ss_between / max(dfb, 1)
    msw = ss_within / max(dfw, 1)
    F = msb / (msw + 1e-12)
    sst = ss_between + ss_within
    omega2 = (ss_between - dfb * msw) / (sst + msw + 1e-12)
    omega2 = np.clip(omega2, 0.0, 1.0)
    return F, omega2, dfb, dfw


def _wrap_phase_deg(x_deg):
    x_deg = np.asarray(x_deg, dtype=float)
    return ((x_deg + 180.0) % 360.0) - 180.0


def _build_phase_bins_deg(phase_bin_width_deg=10.0):
    if phase_bin_width_deg <= 0:
        raise ValueError("phase_bin_width_deg must be > 0")

    n_bins = int(np.round(360.0 / phase_bin_width_deg))
    if not np.isclose(n_bins * phase_bin_width_deg, 360.0):
        raise ValueError("360 must be divisible by phase_bin_width_deg")

    edges_deg = np.linspace(-180.0, 180.0, n_bins + 1)
    centers_deg = edges_deg[:-1] + phase_bin_width_deg / 2.0
    centers_deg = ((centers_deg + 180.0) % 360.0) - 180.0
    return edges_deg, centers_deg


def _contiguous_runs_circular(mask):
    mask = np.asarray(mask, dtype=bool)
    n = len(mask)
    if n == 0 or not np.any(mask):
        return []

    idx = np.where(mask)[0]
    runs = []
    s = idx[0]
    p = idx[0]
    for k in idx[1:]:
        if k == p + 1:
            p = k
        else:
            runs.append((s, p))
            s = k
            p = k
    runs.append((s, p))

    if len(runs) >= 2 and runs[0][0] == 0 and runs[-1][1] == n - 1:
        merged = (runs[-1][0], runs[0][1])
        runs = [merged] + runs[1:-1]

    return runs


def _mask_from_runs(n, runs):
    out = np.zeros(n, dtype=bool)
    for s, e in runs:
        if s <= e:
            out[s : e + 1] = True
        else:
            out[s:] = True
            out[: e + 1] = True
    return out


def _select_primary_component(mask, weights):
    """Select the circular run with the most weight, breaking ties by width."""
    mask = np.asarray(mask, dtype=bool)
    n = len(mask)
    runs = _contiguous_runs_circular(mask)
    if len(runs) == 0:
        return np.zeros(n, dtype=bool)

    weights = np.asarray(weights, dtype=float)

    scores = []
    for run in runs:
        comp_mask = _mask_from_runs(n, [run])
        mass = float(np.sum(weights[comp_mask]))
        width = int(np.sum(comp_mask))
        scores.append((mass, width))

    best_idx = max(range(len(scores)), key=lambda i: scores[i])
    return _mask_from_runs(n, [runs[best_idx]])


def _circular_weighted_smooth(values, weights, valid_mask, radius=1):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid_mask = np.asarray(valid_mask, dtype=bool)

    out = np.full_like(values, np.nan, dtype=float)
    kernel = np.arange(1, radius + 2, dtype=float)
    kernel = np.concatenate([kernel, kernel[-2::-1]])

    num = np.zeros_like(values, dtype=float)
    den = np.zeros_like(values, dtype=float)

    offsets = np.arange(-radius, radius + 1)
    for off, kw in zip(offsets, kernel):
        v = np.roll(values, off)
        w = np.roll(weights, off)
        m = np.roll(valid_mask, off).astype(float)
        num += kw * v * w * m
        den += kw * w * m

    good = den > 0
    out[good] = num[good] / den[good]
    return out


def _compute_phase_bin_stats(
    phases_rad,
    values,
    valid_mask,
    phase_bin_width_deg=10.0,
    support_component_min_count=2,
    smooth_radius_bins=1,
    density_gamma=0.7,
):
    """Smooth responses across phase bins and weight them by phase density.

    Restrict scores to the main contiguous group of supported bins. Return
    the peak phase as a fallback when the circular centroid is poorly defined.
    """
    phases_rad = np.asarray(phases_rad, dtype=float)
    values = np.asarray(values, dtype=float)

    if phases_rad.shape != values.shape:
        raise ValueError(
            f"phases_rad and values must have the same shape, got "
            f"{phases_rad.shape} vs {values.shape}"
        )

    valid_mask = np.asarray(valid_mask, dtype=bool)
    if valid_mask.shape != phases_rad.shape:
        raise ValueError("valid_mask must have the same shape as phases_rad")
    valid = valid_mask & np.isfinite(phases_rad) & np.isfinite(values)

    phases_rad = phases_rad[valid]
    values = values[valid]

    edges_deg, centers_deg = _build_phase_bins_deg(phase_bin_width_deg=phase_bin_width_deg)
    n_bins = len(centers_deg)

    phases_deg = _wrap_phase_deg(np.rad2deg(phases_rad))
    bin_idx = np.digitize(phases_deg, edges_deg[1:-1], right=False)

    mean_resp = np.full(n_bins, np.nan, dtype=float)
    counts = np.zeros(n_bins, dtype=int)

    for b in range(n_bins):
        idx = np.where(bin_idx == b)[0]
        counts[b] = len(idx)
        if len(idx) > 0:
            vals = values[idx]
            mean_resp[b] = np.mean(vals)

    support_mask = counts > 0

    support = counts.astype(float)
    if np.max(support) > 0:
        support = support / np.max(support)

    smooth_resp = _circular_weighted_smooth(
        values=np.nan_to_num(mean_resp, nan=0.0),
        weights=counts.astype(float),
        valid_mask=support_mask,
        radius=smooth_radius_bins,
    )

    support_candidate = counts >= support_component_min_count
    if not np.any(support_candidate):
        support_candidate = support_mask.copy()

    support_component_mask = _select_primary_component(
        mask=support_candidate,
        weights=counts.astype(float),
    )

    score_resp = np.full(n_bins, np.nan, dtype=float)
    valid_score = support_component_mask & np.isfinite(smooth_resp)
    if np.any(valid_score):
        score_resp[valid_score] = smooth_resp[valid_score] * (
            np.clip(support[valid_score], 0.0, 1.0) ** density_gamma
        )

    idx_score = np.where(np.isfinite(score_resp))[0]
    if len(idx_score) == 0:
        pref_phase_deg = np.nan
        pref_phase_rad = np.nan
    else:
        max_val = np.nanmax(score_resp[idx_score])
        tied = idx_score[np.isclose(score_resp[idx_score], max_val)]
        if len(tied) == 1:
            pref_bin_index = int(tied[0])
        else:
            pref_bin_index = int(tied[np.argmax(counts[tied])])

        pref_phase_deg = float(centers_deg[pref_bin_index])
        pref_phase_rad = float(np.deg2rad(pref_phase_deg))

    return {
        "centers_deg": centers_deg,
        "centers_rad": np.deg2rad(centers_deg),
        "score_resp": score_resp,
        "counts": counts,
        "support_component_mask": support_component_mask,
        "pref_phase_deg": pref_phase_deg,
        "pref_phase_rad": pref_phase_rad,
    }


def _phase_response_fit(phase_native, response, valid_mask):
    return _compute_phase_bin_stats(
        phases_rad=phase_native,
        values=response,
        valid_mask=valid_mask,
        phase_bin_width_deg=ONSET_PHASE_BIN_WIDTH_DEG,
        support_component_min_count=ONSET_SUPPORT_MIN_COUNT,
        density_gamma=ONSET_DENSITY_GAMMA,
        smooth_radius_bins=ONSET_SMOOTH_RADIUS,
    )


def _training_amplitude_threshold(amplitude, train_indices, quantile=ONSET_AMP_QUANTILE):
    values = np.asarray(amplitude, dtype=float)[train_indices]
    values = values[np.isfinite(values)]
    if values.size < 20:
        return np.nan
    return float(np.quantile(values, quantile))


def safe_average(x):
    x = np.asarray(x, dtype=float)
    out = np.full(x.shape[0], np.nan, dtype=float)
    valid_counts = np.sum(np.isfinite(x), axis=1)
    has_valid = valid_counts > 0
    if np.any(has_valid):
        out[has_valid] = np.nanmean(x[has_valid], axis=1)
    return out
