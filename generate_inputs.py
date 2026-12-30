"""Regenerate trial inputs for Figures 2, 3, 6A–C and 6F in rebuilt/inputs/."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from task import IOIS, Task

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'analysis/fig4'))
from f4_replay import bank, regularity, standard_trials

EDGES = (.45, .55, .65, .75, .85, .95)


def proposals(rng, ioi, alpha):
    """Reserve 150 ms per gap, then allocate the remaining 10 ms steps by largest remainder."""
    free = 5 * (ioi // 10 - 15)
    draw = rng.dirichlet(np.full(5, alpha), size=4096) * free
    gaps = np.floor(draw).astype(np.int64)
    order = np.argsort(-(draw - gaps), axis=1, kind='stable')
    missing = free - gaps.sum(axis=1)
    gaps[np.arange(len(gaps))[:, None], order] += np.arange(5) < missing[:, None]
    return np.column_stack((np.zeros(len(gaps), dtype=np.int64), (gaps + 15).cumsum(axis=1)))


def schedules(rng, ioi, n, wide=False):
    """Figure 2 fills all bins from one distribution. Figure 6A–B draws each bin separately."""
    groups = [(range(5), 3.)]
    if wide:
        groups = [([i], alpha) for i, alpha in enumerate((1.25, 2., 3., 6., 22.))]
    onsets = np.empty((6, n, 6), dtype=np.int32 if wide else np.int64)
    onsets[5] = np.arange(6) * (ioi // 10)
    count = np.zeros(5, dtype=int)
    for bins, alpha in groups:
        while any(count[i] < n for i in bins):
            candidates = proposals(rng, ioi, alpha)
            r = regularity(candidates)
            for i in bins:
                keep = (EDGES[i] <= r) & (r < EDGES[i + 1])
                chosen = candidates[keep][:n - count[i]]
                onsets[i, count[i]:count[i] + len(chosen)] = chosen
                count[i] += len(chosen)
    return onsets


def behavior_sequences():
    """Use the same 400 Match and 400 three-change Nonmatch trials for all six IOIs."""
    task = Task(IOIS[0], seed=[263201, 6, 0])
    rng = task.sequence_rng
    changed = task.shuffle_rng.permutation(np.repeat([False, True], 400))
    sample = np.empty((800, 6), dtype=np.int64)
    test = np.empty_like(sample)
    for i, nonmatch in enumerate(changed):
        sample[i] = test[i] = rng.integers(8, size=6)
        if nonmatch:
            pos = rng.choice(6, 3, replace=False)
            test[i, pos] = (sample[i, pos] + 1) % 8
    return dict(sample_seq=sample, test_seq=test)


def folds(seq, changed, seed):
    """Keep all trials with the same sample sequence in a single fold."""
    groups = np.unique(seq, axis=0, return_inverse=True)[1]
    fold = np.empty(len(seq), dtype=np.int32)
    split = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for i, (_, test) in enumerate(split.split(seq, changed, groups)):
        fold[test] = i
    return fold


def wide_sequences(a):
    """Draw disjoint evaluation and PCA training sequences for Figure 6A–B."""
    groups = np.unique(a['seq'], axis=0, return_inverse=True)[1]
    split = GroupShuffleSplit(1, test_size=.36, random_state=20261126)
    _, pool = next(split.split(a['seq'], groups=groups))
    rng = np.random.default_rng(94843)
    changed = a['change'] > 0
    ids = np.r_[rng.choice(pool[~changed[pool]], 400, replace=False),
                rng.choice(pool[changed[pool]], 400, replace=False)]
    seq = a['seq'][ids]

    training_rng = np.random.default_rng(20261237)
    exclude = set(map(tuple, seq))
    train, test = [], []
    for rank in training_rng.permutation(8**6):
        key = np.unravel_index(rank, (8,) * 6)
        if key in exclude:
            continue
        probe = np.array(key)
        if len(train) >= 200:
            pos = training_rng.choice(6, 3, replace=False)
            # Consume the direction draw even though each change advances by one step.
            training_rng.integers(2)
            probe[pos] = (probe[pos] + 1) % 8
        train.append(key)
        test.append(probe)
        if len(train) == 400:
            break
    data = dict(seq=seq, test_seq=a['test'][ids], fold=folds(seq, changed[ids], 2433),
                train_seq=np.stack(train), train_test_seq=np.stack(test))
    return data, rng, training_rng


def main():
    out = ROOT / 'rebuilt/inputs'
    out.mkdir(parents=True, exist_ok=True)
    behavior = behavior_sequences()
    source = standard_trials(IOIS[0])
    # The first 1,200 trials in each standard bank are Match trials.
    match = dict(sample_seq=source['seq'][:1200])
    pairs = bank(IOIS[0])
    cv = folds(pairs['seq'], pairs['half_change'], 43)
    paired = dict(seq=pairs['seq'], test_seq=pairs['test_seq'], cv=(cv + 1).astype(np.int8))
    wide, eval_rng, train_rng = wide_sequences(source)

    # Restart each timing stream at the same state for every training IOI.
    for ioi in IOIS:
        a = standard_trials(ioi)
        timing = np.random.default_rng([263201, 6, 1])
        behavior[f'sample_onsets_{ioi}'] = schedules(timing, ioi, 800)
        match[f'sample_onsets_{ioi}'] = a['onsets'][:, :1200].astype(np.int32)
        paired[f'onsets_{ioi}'] = bank(ioi)['onsets'].astype(np.int32)
        wide[f'sample_onsets_{ioi}'] = schedules(deepcopy(eval_rng), ioi, 800, wide=True)
        wide[f'train_sample_onsets_{ioi}'] = schedules(deepcopy(train_rng), ioi, 400, wide=True)
        t = a['test_onsets'].astype(np.int32)
        wide[f'train_test_onsets_{ioi}'] = t
        for data in (behavior, match, paired, wide):
            data[f'test_onsets_{ioi}'] = t

    for name, data in [('fig2', behavior), ('fig3', match), ('fig6_paired', paired), ('fig6_wide', wide)]:
        np.savez_compressed(out / f'{name}.npz', **data)
        print('Generated', out / f'{name}.npz')


if __name__ == '__main__':
    main()
