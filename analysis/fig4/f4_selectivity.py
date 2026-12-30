"""Estimate each neuron's selectivity for stimulus identity, position and interval."""
from __future__ import annotations
from dataclasses import dataclass
from typing import List

import numpy as np

@dataclass
class SelectivityConfig:
    stim_len_steps: int = 10
    pre_len_steps: int = 10


def _eta2_from_groups(groups: List[np.ndarray]) -> float:
    valid = [g[np.isfinite(g)] for g in groups if np.isfinite(g).sum() >= 2]
    if len(valid) < 2:
        return np.nan

    allv = np.concatenate(valid, axis=0)
    gm = np.nanmean(allv)
    ss_between = 0.0
    for g in valid:
        mu = np.nanmean(g)
        ss_between += g.size * (mu - gm) ** 2
    ss_total = np.nansum((allv - gm) ** 2)
    eta2 = ss_between / (ss_total + 1e-12)
    return float(eta2)


def eta2_identity_per_neuron(
    stim_resp_pos: np.ndarray,  # (trial, position, neuron)
    sample_id: np.ndarray,  # (trial, position)
    n_id: int,
) -> np.ndarray:
    stim_resp_pos = np.asarray(stim_resp_pos, float)
    sample_id = np.asarray(sample_id, int)
    n_neuron = stim_resp_pos.shape[-1]

    X = stim_resp_pos - np.nanmean(stim_resp_pos, axis=0, keepdims=True)

    y = sample_id.reshape(-1)
    Xf = X.reshape(-1, n_neuron)

    eta2 = np.full(n_neuron, np.nan, float)
    for n in range(n_neuron):
        r = Xf[:, n]
        groups = [r[y == i] for i in range(n_id)]
        eta2[n] = _eta2_from_groups(groups)
    return eta2


def eta2_interval_index_per_neuron(int_resp: np.ndarray) -> np.ndarray:
    int_resp = np.asarray(int_resp, float)
    _, n_int, n_neuron = int_resp.shape
    eta2 = np.full(n_neuron, np.nan, float)
    for n in range(n_neuron):
        groups = [int_resp[:, k, n] for k in range(n_int)]
        eta2[n] = _eta2_from_groups(groups)
    return eta2


def eta2_stim_position_per_neuron(stim_resp_pos: np.ndarray) -> np.ndarray:
    stim_resp_pos = np.asarray(stim_resp_pos, float)
    _, n_pos, n_neuron = stim_resp_pos.shape
    eta2 = np.full(n_neuron, np.nan, float)
    for n in range(n_neuron):
        groups = [stim_resp_pos[:, k, n] for k in range(n_pos)]
        eta2[n] = _eta2_from_groups(groups)
    return eta2


def extract_interval_resp_pre(
    data: List[np.ndarray],  # (trial, neuron, time) per condition
    sample_onset: List[np.ndarray],  # (trial, position) per condition
    stim_len_steps: int,
    pre_len_steps: int,
) -> List[np.ndarray]:
    """Average the final pre_len_steps of each gap, excluding both adjacent stimuli.

    Use the entire gap if it is shorter than the window. Each condition yields
    an array indexed by trial, interval and neuron.
    """
    sample_onset = [np.asarray(so, int) for so in sample_onset]

    n_cond = len(data)
    _, n_pos = sample_onset[0].shape
    n_int = n_pos - 1

    out = []
    for c in range(n_cond):
        n_trial, n_neuron, n_time = data[c].shape
        out_c = np.full((n_trial, n_int, n_neuron), np.nan, float)
        for tr in range(n_trial):
            for k in range(n_int):
                t_k = int(sample_onset[c][tr, k])
                t_next = int(sample_onset[c][tr, k + 1])
                t0_true = t_k + stim_len_steps
                t1_true = t_next
                if t0_true < 0 or t1_true > n_time or t1_true <= t0_true:
                    continue

                t1 = t1_true
                t0 = max(t1 - pre_len_steps, t0_true)
                seg = data[c][tr, :, t0:t1]
                if seg.shape[1] == 0:
                    continue

                # Short gaps used float64 padding. Preserve their accumulation precision.
                dtype = float if seg.shape[1] < pre_len_steps else None
                out_c[tr, k, :] = np.nanmean(seg, axis=-1, dtype=dtype)
        out.append(out_c)
    return out


def extract_stim_resp_pos(
    data: List[np.ndarray],  # (trial, neuron, time) per condition
    sample_onset: List[np.ndarray],  # (trial, position) per condition
    stim_len_steps: int,
) -> List[np.ndarray]:
    """Return mean stimulus responses by trial, position and neuron for each condition."""
    sample_onset = [np.asarray(so, int) for so in sample_onset]

    n_cond = len(data)
    _, n_pos = sample_onset[0].shape

    out = []
    for c in range(n_cond):
        n_trial, n_neuron, n_time = data[c].shape
        out_c = np.full((n_trial, n_pos, n_neuron), np.nan, float)
        for tr in range(n_trial):
            for k in range(n_pos):
                t0 = int(sample_onset[c][tr, k])
                t1 = t0 + stim_len_steps
                if t0 < 0 or t1 > n_time:
                    continue
                out_c[tr, k, :] = np.nanmean(data[c][tr, :, t0:t1], axis=-1)
        out.append(out_c)
    return out


def zscore_data_across_time(data: np.ndarray) -> np.ndarray:
    """Standardize each neuron across trials and time points within each condition."""
    xz = []
    for data_c in data:
        n_trial, n_neuron, n_time = data_c.shape
        xc = data_c.transpose(0, 2, 1).reshape(-1, n_neuron)
        mu = np.nanmean(xc, axis=0, keepdims=True)
        sd = np.nanstd(xc, axis=0, ddof=1, keepdims=True) + 1e-12
        xzc = (xc - mu) / sd
        xz.append(xzc.reshape(n_trial, n_time, n_neuron).transpose(0, 2, 1))
    return xz


def compute_eta2_for_trial_batch(
    data: List[np.ndarray],  # (trial, neuron, time)
    sample_onset: List[np.ndarray],  # (trial, position)
    sample_id: List[np.ndarray],  # (trial, position)
    cfg: SelectivityConfig,
    n_id: int,
):
    data = [data]
    sample_onset = [sample_onset]
    sample_id = [sample_id]

    data_use = zscore_data_across_time(data)

    stim_resp_pos = extract_stim_resp_pos(data_use, sample_onset, cfg.stim_len_steps)
    int_resp_pre = extract_interval_resp_pre(
        data_use, sample_onset, cfg.stim_len_steps, cfg.pre_len_steps
    )

    return np.stack([
        eta2_stim_position_per_neuron(stim_resp_pos[0]),
        eta2_interval_index_per_neuron(int_resp_pre[0]),
        eta2_identity_per_neuron(stim_resp_pos[0], sample_id[0], n_id=n_id),
    ], axis=1)
