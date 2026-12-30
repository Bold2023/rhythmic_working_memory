"""Summarize paired trial accuracy and regress rhythmic gain on training IOI."""
import json
import os
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, t as student
import torch
from network import ROOT, load, inputs
from evaluate import PAIRED_NOISE_SEED, paired_scores

OUT = ROOT/'rebuilt/data/fig2'


@torch.inference_mode()
def trial_flags(t, capture_entry=False):
    if capture_entry:
        # The delay orbit starts at the end of Sample on the first rhythmic trial.
        # Replay the full batch to give that trial the same noise as in the paired test.
        sample = inputs(t,-1,np.arange(800))[:t.task.delay_start]
        generator = torch.Generator().manual_seed(PAIRED_NOISE_SEED)
        state = t.model(sample, noisy=True, generator=generator, return_state=True)
        return torch.cat([v[0] for v in state]).cpu().numpy()
    scores = paired_scores(t.model, t.task, t.trials)
    return np.stack([(s.response, s.waiting) for s in scores])


def summarize(meta,acc,timing):
    n = len(meta)
    assert n == meta.model.nunique() == 20
    mean = acc.mean(0)
    sem = (100*acc).std(axis=0,ddof=1)/np.sqrt(n)
    reg = np.stack([timing[i].mean(1) for i in meta.ioi]).mean(0)
    pd.DataFrame(dict(regularity=reg,accuracy_pct=100*mean,sem_pct=sem)).to_csv(
        OUT/'accuracy.csv',index=False)
    benefit = 100*(acc[:,-1]-acc[:,:5].mean(1))
    pd.DataFrame(dict(model=meta.model,ioi_ms=meta.ioi,acc_gain_pp=benefit)).to_csv(
        OUT/'benefit.csv',index=False)
    def design(ioi):
        return np.column_stack([np.ones(len(ioi)),(ioi-375)/100])
    X = design(meta.ioi.to_numpy())
    beta = np.linalg.lstsq(X,benefit,rcond=None)[0]
    inv = np.linalg.inv(X.T@X)
    df = n - X.shape[1]
    resid = benefit-X@beta
    cov = inv*(resid@resid/df)
    r,p = pearsonr(meta.ioi.to_numpy(),benefit,alternative='two-sided')
    summary = dict(n=n, df=df, pearson_r=r, pearson_p=p,
                   intercept_at375=beta[0], slope_pp_per_100ms=beta[1])
    (OUT/'behavior.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    grid = np.linspace(250.,500.,251)
    Xg = design(grid)
    fitted = Xg@beta
    half = student.ppf(.975,df)*np.sqrt(np.einsum('ij,jk,ik->i',Xg,cov,Xg))
    pd.DataFrame(dict(ioi_ms=grid,fit_pp=fitted,lower95_pp=fitted-half,upper95_pp=fitted+half)).to_csv(
        OUT/'confidence.csv',index=False)
    np.savez_compressed(OUT/'timing.npz',jittered=np.stack([timing[i][:5] for i in sorted(timing)]))


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    meta = pd.read_csv(ROOT/'data/models.csv')
    timing,acc = {},[]
    for row in meta.itertuples():
        t = load(row.model,row.ioi,'cpu')
        diff = np.diff(t.sample_onsets,axis=2)
        timing[row.ioi] = 1-diff.std(2)/diff.mean(2)
        whole = trial_flags(t).all(1)
        acc.append(whole.mean(1))
        print(row.model,'correct',whole.sum(1),flush=True)
    summarize(meta,np.asarray(acc),timing)


if __name__=='__main__':
    main()
