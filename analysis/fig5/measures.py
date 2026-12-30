"""LDA geometry, phase estimation, trial-level permutation and decoding."""
import numpy as np
from scipy import signal
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


def direction_scores(cohort):
    labels, responses = cohort.seq_train, cohort.responses
    directions = np.unique(labels)
    part_means = np.stack(
        [
            np.stack([responses[labels[:, k] == d, k].mean(axis=0) for d in directions])
            for k in range(labels.shape[1])
        ]
    )
    return directions, part_means.mean(axis=0)


def grouped_phasors(z, labels, items):
    n = labels.shape[0]
    indices = (np.arange(n)[:, None] * items + labels).ravel()
    counts = np.bincount(indices, minlength=n * items).reshape(n, items)
    real = np.bincount(indices, weights=np.tile(z.real, n), minlength=n * items)
    imag = np.bincount(indices, weights=np.tile(z.imag, n), minlength=n * items)
    return (real + 1j * imag).reshape(n, items), counts


def aggregate_labels(ids, labels, values, perm, items):
    group_sums = np.empty((len(perm), len(ids), items), dtype=np.complex128)
    counts = np.empty(group_sums.shape, dtype=np.int32)
    for u in range(len(ids)):
        keep = ids[u] >= 0
        shuffled = perm[:, ids[u, keep], labels[u, keep]]
        group_sums[:, u], counts[:, u] = grouped_phasors(values[u, keep], shuffled, items)
    return group_sums, counts


def decode(train_rows, train_labels, test_rows, test_labels, classes):
    assert np.array_equal(np.unique(train_labels), np.arange(classes))
    model = LinearDiscriminantAnalysis(
        solver="lsqr", shrinkage=0.1, priors=np.full(classes, 1 / classes)
    )
    model.fit(train_rows, train_labels)
    correct = model.predict(test_rows) == test_labels
    counts = np.bincount(test_labels, minlength=classes)
    assert (counts > 0).all()
    return correct / (classes * counts[test_labels])


def pad_units(position, phasors, items):
    trial_lists = [np.flatnonzero(p < items) for p in position.T]
    width = max(map(len, trial_lists))
    ids = np.full((len(trial_lists), width), -1, dtype=np.int64)
    labels = np.full(ids.shape, items, dtype=np.int64)
    values = np.zeros(ids.shape, dtype=np.complex128)
    for i, trials in enumerate(trial_lists):
        limit = len(trials)
        ids[i, :limit] = trials
        labels[i, :limit] = position[trials, i]
        values[i, :limit] = phasors[trials, i]
    return ids, labels, values


def phase_reference(cohort, band):
    fs = 1000 / cohort.dt
    # Restrict the phase reference to fixation, Sample and delay to exclude Test activity.
    pad = int(1.5 * fs)
    sos = signal.butter(3, band, fs=fs, btype="bandpass", output="sos")
    filtered = signal.sosfiltfilt(sos, cohort.population, axis=-1, padlen=pad)
    analytic = signal.hilbert(np.pad(filtered, ((0, 0), (pad, pad)), mode="reflect"), axis=-1)[
        :, pad:-pad
    ]
    delay_ref = analytic[:, cohort.ds : cohort.de]
    theta = np.angle(delay_ref)
    weighted = np.einsum("ntu,nt->nu", cohort.rates.astype(np.float64), np.exp(1j * theta))
    summed_rate = cohort.rates.sum(axis=1, dtype=np.float64)
    valid = (
        (summed_rate > 0)
        & (np.abs(weighted) > 1e-12 * summed_rate)
        & (np.max(np.abs(delay_ref), axis=1)[:, None] > 1e-12)
    )
    return np.where(valid, np.exp(1j * np.angle(weighted)), 0)


def unit_phase(values):
    phase = np.angle(values)
    return np.concatenate([np.cos(phase), np.sin(phase)], axis=-1)
