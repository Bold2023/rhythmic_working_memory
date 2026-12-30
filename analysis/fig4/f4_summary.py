"""Summarize the Fig. 4 example network and the across-network analyses."""
from itertools import product
from shutil import copyfile

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import false_discovery_control as bh

from f4_metrics import BLOCK, PAIRS, geometry, sample_factors, spectral_metrics
from f4_replay import ROOT, bank, paired
from analysis.stats import sem, signed_p

NAMES = ('Position', 'Interval', 'Direction')
PAIR_NAMES = ('P–P', 'I–I', 'D–D', 'P–I', 'P–D', 'I–D')
PROC = ('Hilbert evoked power', 'Inter-trial Hilbert PLV')
ALL = 'All trials'


def average(x):
    count = np.isfinite(x).sum(axis=0)
    return np.divide(np.nansum(x, axis=0), count, out=np.full(count.shape, np.nan), where=count > 0)


def trial_rhos(reg, values):
    rr = stats.rankdata(reg, axis=0).astype(np.float64)
    yy = stats.rankdata(values, axis=0, nan_policy='omit')
    both = np.isfinite(yy)
    xx = np.where(both, rr[:, None], np.nan)
    if not both.all():
        xx = stats.rankdata(np.where(both, reg[:, None], np.nan), axis=0, nan_policy='omit')
    x = xx - average(xx)
    y = yy - average(yy)
    denom = np.sqrt(np.nansum(x*x, axis=0)*np.nansum(y*y, axis=0))
    return np.divide(np.nansum(x*y, axis=0), denom, where=denom > 0, out=np.full(values.shape[-1], np.nan))


def correlate(x, y):
    use = np.isfinite(x) & np.isfinite(y)
    if use.sum() > 2 and np.ptp(x[use]) > 0 and np.ptp(y[use]) > 0:
        return stats.spearmanr(x[use], y[use]).statistic
    return np.nan


def panel_a(names, models, work, data):
    # Eight fixed η² intervals per feature. The final interval includes 1.
    eta_edges = np.linspace(0, 1, 9)
    active = [m['active'] for m in models]
    eta = np.concatenate([m['selectivity'][a] for m, a in zip(models, active)])
    assert np.isfinite(eta).all() and eta.min() >= 0 and eta.max() <= 1
    membership = np.full((len(names), 3, 100), -1, dtype=int)
    unit_ids = np.concatenate([np.flatnonzero(a) for a in active])
    model_ids = np.repeat(np.arange(len(names)), [a.sum() for a in active])
    for j in range(3):
        bins = np.searchsorted(eta_edges[1:-1], eta[:, j], side='right')
        membership[model_ids, j, unit_ids] = bins
    heat = np.full((len(names), 2, 3, 8, 8), np.nan)
    values = np.full((len(names), 2, 3, 2), np.nan)
    individual = []
    for i, (name, m, use) in enumerate(zip(names, models, active)):
        with np.load(work / (name + '.npz')) as z:
            y = z['trial_all']
        reg = m['held_R'].ravel()
        assert len(reg) == y.shape[-1] == 1798
        for j in range(3):
            means = np.full((2, 8, len(reg)), np.nan)
            for q in range(8):
                mask = membership[i, j] == q
                if mask.any():
                    heat[i, :, j, q] = average(m['bins'][:, :, mask].transpose(2, 0, 1))
                    means[:, q] = average(y[:, mask].transpose(1, 0, 2))
            for k in range(2):
                values[i, k, j, 0] = correlate(m['selectivity'][use, j], m['unit_average'][k, use])
                values[i, k, j, 1] = np.nanmedian(trial_rhos(reg, means[k].T))
        for k, j, t in product(range(2), range(3), range(2)):
            individual.append((name, PROC[k], NAMES[j], ('eta','R')[t], ALL, values[i,k,j,t]))
    pd.DataFrame(individual, columns='model estimator feature axis scope rho'.split()).to_csv(
        data / 'A_by_model.csv', index=False)
    rows = []
    for k, j, t in product(range(2), range(3), range(2)):
        x = values[:, k, j, t]
        rows.append((PROC[k], NAMES[j], ('eta','R')[t], ALL, x.mean(), signed_p(x), len(x)))
    table = pd.DataFrame(rows, columns='estimator feature axis scope rho p n'.split())
    table['q'] = table.groupby('estimator').p.transform(bh)
    table.to_csv(data / 'A_selectivity.csv', index=False)
    r = np.median(np.stack([m['bin_R'] for m in models]), axis=0)
    heat = average(heat)
    np.savez(data / 'selectivity.npz', heat=heat, regularity=r, eta_edges=eta_edges)


def panel_c(names, models, data):
    rows = []
    for name, m in zip(names, models):
        reg, csd = m['held_R'], m['csd_trial']
        assert reg.shape == (2, 899) and np.all(reg[0] == 1.) and np.isfinite(csd).all()
        assert len(m['low_pair_ids']) == 258
        assert np.all((reg[1] >= .5) & (reg[1] < 1.))
        for j, metric in enumerate(['gamma1', 'C_off']):
            r, y = reg.ravel(), csd[:, :, j].ravel()
            rows.append(dict(model=name, metric=metric, scope=ALL, trials=len(r), rho=correlate(r,y)))
    individual = pd.DataFrame(rows)
    individual.to_csv(data / 'C_by_model.csv', index=False)
    summary = []
    for metric, group in individual.groupby('metric', sort=False):
        assert group.model.tolist() == names
        z = np.arctanh(group.rho.to_numpy())
        summary.append(dict(metric=metric, scope=ALL, rho=np.tanh(z.mean()), p=signed_p(z),
                            n=len(z), trials_per_model=int(group.trials.iloc[0])))
    trends = pd.DataFrame(summary)
    trends['q'] = bh(trends.p)
    trends.to_csv(data / 'C_trends.csv', index=False)
    csd = np.stack([m['csd'] for m in models])
    rows = []
    for k, metric in enumerate(['gamma1', 'C_off']):
        raw = csd[:, :, k]
        centered = (raw - raw.mean(1, keepdims=True)) * np.sqrt(8/7)
        for b in range(8):
            rows.append(dict(metric=metric, bin=b,
                             single_trial=raw[:,b].mean(), shuffle=csd[:,b,k+2].mean(),
                             single_trial_sem=sem(centered[:,b])))
    pd.DataFrame(rows).to_csv(data / 'C_bins.csv', index=False)


def panel_d(names, models, data):
    """Summarize paired coherence differences for Figure 4 supplement 1 (D_* files)."""
    diff = np.stack([m['subgroup_means'][0] - m['subgroup_means'][1] for m in models])
    cols = ['delta_PP', 'delta_II', 'delta_DD', 'delta_PI', 'delta_PD', 'delta_ID']
    pairs = pd.DataFrame(diff, columns=cols, index=pd.Index(names, name='model'))
    pairs.to_csv(data / 'D_by_model.csv')
    rows = [dict(pair=pair, mean=x.mean(), sem=sem(x), n=len(x),
                 p=signed_p(x)) for pair, x in zip(PAIR_NAMES, diff.T)]
    frame = pd.DataFrame(rows)
    frame['q'] = bh(frame.p)
    frame.to_csv(data / 'D_pairs.csv', index=False)


def panel_e(names, work, data):
    """Summarize geometric SNR for Figure 4D2 and return the position example for 4D1."""
    rows, detail = [], []
    files = []
    for name in names:
        with np.load(work / 'geometry' / (name + '.npz')) as a:
            files.append({k:a[k] for k in a.files})
    # Correct all six SNR tests together, including the two omitted from panel D2.
    family = []
    for series in ['h_samewin', 'xu_samewin', 'xu_poststim']:
        for feat in ['Position', 'Direction']:
            x, y = np.stack([a[series+'_'+feat] for a in files]).T
            delta = 100 * (x/y - 1)
            family.append(signed_p(delta))
            if series == 'xu_samewin':
                continue
            rows.append(dict(series=series, feature=feat, metric='snr',
                             Rhy=x.mean(), Rhy_SEM=sem(x), Arr=y.mean(), Arr_SEM=sem(y),
                             delta_pct=delta.mean(), p=family[-1], n=len(x)))
            detail.extend((mid,series,feat,'snr',r,a,d) for mid,r,a,d in zip(names,x,y,delta))
    frame = pd.DataFrame(rows)
    assert len(family) == 6 and len(frame) == 4
    frame['q'] = bh(family)[[0, 1, 4, 5]]
    frame.to_csv(data / 'geometry_summary.csv', index=False)
    points = pd.DataFrame(detail, columns='model series feature metric Rhy Arr delta_pct'.split())
    points.sort_values('model', kind='stable').to_csv(data / 'by_model.csv', index=False)
    return files[names.index('C6_IOI400_3')]


def panel_b(h, b, m, data):
    """Pair matching edges on the same trials in the two lowest arrhythmic bins."""
    units = np.flatnonzero(m['active'])
    groups = m['subgroup'][units]
    low = np.flatnonzero(b['bin_id'][:2].any(axis=0))
    ids = b['pair_ids'][low]
    assert len(units) == 84 and len(low) == 258 and np.isin(low, b['heldout']).all()
    np.testing.assert_array_equal(np.sort(m['low_pair_ids']), np.sort(ids))
    i, j = np.triu_indices(len(units), 1)
    def edges(z):
        blocks = []
        for start in range(0, len(z), BLOCK):
            coh = spectral_metrics(z[start:start + BLOCK])[0]
            blocks.append(coh[:, units[i], units[j]])
        return np.concatenate(blocks).astype(float)
    rhythmic, arrhythmic = sample_factors(h[:, low], b)
    diff = edges(rhythmic) - edges(arrhythmic)
    delta = np.full((len(units), len(units)), np.nan)
    delta[i,j] = delta[j,i] = average(diff)
    np.savez_compressed(data / 'B_delta.npz', units=units, delta=delta)

    # The right panel averages each pair class within a trial before averaging trials.
    masks = [((groups[i] == a) & (groups[j] == c)) | ((groups[i] == c) & (groups[j] == a))
             for a, c in PAIRS]
    finite = np.column_stack([np.isfinite(diff[:, e]).sum(1) for e in masks])
    assert (finite > 0).all()
    y = np.column_stack([np.nanmean(diff[:, e], axis=1) for e in masks])
    mean = y.mean(0)
    _, cluster, counts = np.unique(b['seq'][low], axis=0, return_inverse=True, return_counts=True)
    n = len(counts)
    assert n == 257
    raw = pd.DataFrame(y, columns=PAIR_NAMES)
    raw.insert(0, 'sequence_id', cluster)
    raw.insert(0, 'trial_id', ids)
    raw.to_csv(data / 'B_by_trial.csv', index=False)

    # Sequence-clustered SEM and one sign per sequence, shared by all six classes.
    subtotal = np.zeros((n, len(PAIRS)))
    np.add.at(subtotal, cluster, y)
    residuals = subtotal - counts[:, None] * mean
    sem = np.sqrt((residuals**2).sum(axis=0) * n / (n - 1)) / len(ids)
    rng = np.random.default_rng(40613)
    observed = abs(subtotal.sum(axis=0)) - 1e-12
    hits = np.zeros(len(PAIRS), dtype=int)
    permutations = 999999
    for start in range(0, permutations, 4096):
        size = min(4096, permutations - start)
        signs = rng.integers(0, 2, (size, n), dtype=np.int8) * 2.0 - 1.0
        hits += np.count_nonzero(abs(signs @ subtotal) >= observed, axis=0)
    p = (hits + 1) / (permutations + 1)
    out = pd.DataFrame(dict(pair=PAIR_NAMES, n_trials=len(y), n_sequences=n,
                            min_edges=finite.min(0), max_edges=finite.max(0),
                            mean=mean, sem=sem, hits=hits, permutations=permutations, p=p, q=bh(p)))
    out.to_csv(data / 'B_groups.csv', index=False)


def illustrations(names, models, geometry_example, data):
    key = 'C6_IOI400_3'
    m = models[names.index(key)]
    active, groups = m['active'], m['subgroup']
    # Use the same noise-free CPU replay for the matrix, trial pairs and activity example.
    b = bank(int(m['ioi_ms']))
    h, xu_cpu = paired(key, b, 'cpu')
    panel_b(h, b, m, data)
    cpu = geometry(key, b, h, xu_cpu)
    del h, xu_cpu
    y = cpu['labels_h_samewin_Position']
    np.testing.assert_array_equal(y, geometry_example['labels_xu_poststim_Position'])
    xy = cpu['xy_h_samewin_Position']
    xu = geometry_example['xy_xu_poststim_Position']
    # Orient both LDA axes using the centroid of the first stimulus position.
    xy *= np.sign(xy[:, y == 0].mean((0,1))) * [-1, 1]
    xu *= np.sign(xu[:, y == 0].mean((0,1))) * [-1,-1]
    np.savez_compressed(data / 'example_position.npz', example=key, active=active, subgroup=groups,
                        matrices=m['matrices'], xy_Position=xy, labels_Position=y, xu_Position=xu)
    # The fixed direction example is excluded from group statistics.
    copyfile(ROOT / 'data/fig4/example_direction.npz', data / 'example_direction.npz')


def summarize(jobs, work, data):
    names = [job[0] for job in jobs]
    assert len(set(names)) == len(names) == 20
    columns = ('active', 'subgroup', 'matrices', 'selectivity', 'bins', 'held_R',
               'unit_average', 'bin_R', 'csd', 'csd_trial', 'subgroup_means', 'low_pair_ids', 'ioi_ms')
    models = []
    for name in names:
        with np.load(work / (name + '.npz')) as z:
            models.append({k:z[k] for k in columns})
    panel_a(names, models, work, data)
    panel_c(names, models, data)
    panel_d(names, models, data)
    example = panel_e(names, work, data)
    illustrations(names, models, example, data)
