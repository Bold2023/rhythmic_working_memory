"""Test group effects by flipping signs independently across models."""
import numpy as np
import pandas as pd
from scipy import stats
from analysis.stats import signed_p

def signs(k):
    """Generate all 2**k sign patterns in blocks to limit memory use."""
    shifts = np.arange(k,dtype=np.uint32)
    for start in range(0,1<<k,4096):
        ids = np.arange(start,min(start+4096,1<<k),dtype=np.uint32)
        yield 2.*((ids[:,None]>>shifts)&1)-1.

def se(values):
    return stats.sem(values,axis=0,nan_policy='omit')

def spectral(x, curves, display):
    records = []
    def test(y,panel):
        k = len(y)
        cutoff = stats.t.ppf(.95,k-1)
        ss = np.sum(y**2,axis=0)
        def t(v):
            return v*np.sqrt((k-1)/np.maximum(k*ss-v*v,1e-24))
        observed = t(y.sum(axis=0))
        edges = np.flatnonzero(np.diff(np.r_[False,observed>cutoff,False])).reshape(-1,2)
        masses = np.array([observed[i:j].sum() for i,j in edges])
        hits = np.zeros(len(edges),dtype=np.int64)
        # One-sided maximum cluster mass, with the same sign across each model's spectrum.
        for block in signs(k):
            peak = running = np.zeros(len(block))
            for v in t(block@y).T.copy():
                running = np.where(v>cutoff,running+v,0.)
                peak = np.maximum(peak,running)
            hits += np.count_nonzero(peak[:,None]>=masses-1e-9,axis=0)
        mask = np.zeros(len(x),bool)
        for (i,j),mass,p in zip(edges,masses,hits/(1<<k)):
            records.append(dict(panel=panel,start=x[i],end=x[j-1],mass=mass,p_fwer=p))
            mask[i:j] = p<.05
        return mask
    a,raw = curves.transpose(1,0,2)
    a1,a2 = test(a,'A1'),test(raw,'A2')
    freq = pd.DataFrame(dict(frequency_rel=x,mean_response=a.mean(0),mean_response_sem=se(a),
        regularity_omega2=display.mean(0),regularity_omega2_sem=se(display),A1=a1,A2=a2,overlap=a1&a2))
    return freq,pd.DataFrame(records)

def tests(coverage, keys):
    results = []
    for (panel,metric),part in coverage.groupby(['panel','metric']):
        v = part.set_index('model').loc[keys,'rho'].to_numpy()
        z = v[np.isfinite(v)]
        n = len(z)
        results.append(dict(panel=panel,metric=metric,scope='balanced_with_R1',n=n,n_units=n,
                            rho=z.mean(),p=signed_p(z)))
    tab = pd.DataFrame(results)
    assert tab.groupby('panel').size().to_dict()=={'D':7,'E':6}
    tab['q'] = tab.groupby('panel').p.transform(stats.false_discovery_control)
    return tab

