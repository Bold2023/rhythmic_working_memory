"""Analyze sample-period spectra and onset phases for one C6 model."""
import os
os.environ.update(MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4')
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy import stats
from network import ROOT, load, responses
import methods as m

WORK = ROOT/'work/fig3/replay'
OUT = ROOT/'rebuilt/data/fig3'


def cohort(row,device):
    t = load(row.model,row.ioi,device)
    hidden,arr,ids = responses(t)
    onsets = t.sample_onsets[arr.astype(int),ids] + t.fix
    gap = np.diff(onsets,axis=-1)
    r = 1-gap.std(axis=-1)/gap.mean(axis=-1)
    jitter = np.flatnonzero(arr)
    bins = list(np.array_split(jitter[np.argsort(r[jitter],kind='stable')],7))
    # Each model's stream ID determines the PCA sample, folds and balanced trial subset.
    rng = np.random.default_rng(1000*row.stream+18)
    bins.append(np.sort(rng.choice(np.flatnonzero(~arr),round(len(jitter)/7),replace=False)))
    return SimpleNamespace(model=row.model, f0=1000/row.ioi, stream=row.stream, r=r, onsets=onsets,
                           arr=arr, ids=ids, fix=t.fix, end=t.end, sd=t.sd, bins=bins),hidden


def composite(d,hidden):
    scores,weights = m.fit_pca_scores_auto_stable(hidden.transpose(0,2,1), random_state=d.stream)
    return m.compute_composite_neural_signal(scores,weights)


def spectrum(d,hidden,folder):
    comp = composite(d,hidden)
    rel = np.linspace(.35,3.8,96)
    spec = np.empty((len(comp),len(rel)))
    for start in range(0,len(comp),96):
        sl = slice(start,start+96)
        p = m.compute_morlet_power_batch(comp[sl],100.,d.f0*rel)
        spec[sl] = p[:,:,d.fix:d.end].mean(axis=2)
    response = m.compute_detrended_response(spec,rel)
    ix = np.concatenate(d.bins)
    band = (rel>=.5)&(rel<=3.6)
    y = response[:,band]
    labels = np.repeat(np.arange(8),list(map(len,d.bins)))
    F,display,df1,df2 = m.compute_oneway_anova_stats(y[ix],labels)
    # Use the unclipped effect size for cluster tests and the bounded value for plotting.
    raw = df1*(F-1)/(df1*F+df2+1)
    curves = np.stack([y.mean(0),raw])
    medians = np.array([np.median(d.r[i]) for i in d.bins])
    power = np.stack([response[i].mean(0) for i in d.bins])
    np.savez(folder/'spectrum.npz',medians=medians,rel=rel,power=power,x=rel[band],display=display,
             curves=curves,n_jitter=d.arr.sum(),n_r1=(~d.arr).sum(),n_balanced=len(ix))
    pd.DataFrame(dict(trial=ix,pair=d.ids[ix],bin=labels,R=d.r[ix])).to_csv(folder/'trials.csv',index=False)


def centroids(d,native,amp,response,folder):
    jitter = np.flatnonzero(d.arr)
    folds = np.array_split(np.random.default_rng(d.stream).permutation(jitter),5)
    preferred = np.full_like(native,np.nan,dtype=float)
    valid = np.zeros_like(native,dtype=bool)
    records,examples = [],[]
    # Hold out each arrhythmic fold in turn. For rhythmic trials, fit on all arrhythmic trials.
    for fold,evaluation in enumerate([*folds,np.flatnonzero(~d.arr)]):
        train = np.setdiff1d(jitter,evaluation)
        for j in range(6):
            threshold = m._training_amplitude_threshold(amp[:,j],train)
            gate = (amp[:,j]>=threshold)&np.isfinite(amp[:,j]+native[:,j]+response[:,j])
            mask = gate & np.isin(np.arange(len(d.r)),train)
            fit = m._phase_response_fit(native[:,j],response[:,j],mask)
            score = fit['score_resp']
            ok = np.isfinite(score)
            w = np.maximum(0,score[ok]-score[ok].mean())**2
            z = w@np.exp(1j*fit['centers_rad'][ok])
            length = abs(z)/w.sum() if w.sum() else 0.
            # Use the peak bin when the circular centroid has no stable direction.
            fallback = w.sum()==0 or length<1e-6
            phi = fit['pref_phase_rad'] if fallback else np.arctan2(z.imag,z.real)
            valid[evaluation,j] = gate[evaluation]&np.isfinite(phi)
            preferred[evaluation,j] = phi
            records.append(dict(model=d.model,fold=fold+1 if fold<5 else 'ref',onset=j+1,
                                argmax=fit['pref_phase_deg'],centroid=np.degrees(phi),
                                R_res=length,fallback=fallback))
            if fold==5 and d.model=='C6_IOI400_3':
                examples.append(pd.DataFrame(dict(
                    onset_number=j+1,phase_bin_center_deg=fit['centers_deg'],
                    density_weighted_score=score,count=fit['counts'],
                    in_primary_support=fit['support_component_mask'],preferred_phase_deg=np.degrees(phi),
                    all_arrhythmic_amplitude_threshold=threshold)))
    pd.DataFrame(records).to_csv(folder/'fits.csv',index=False)
    if examples:
        pd.concat(examples).to_csv(folder/'example.csv',index=False)
    delta = (native-preferred+np.pi)%(2*np.pi)-np.pi
    delta[~valid] = np.nan
    return np.abs(np.degrees(delta))


def phase(d,hidden,folder):
    comp = composite(d,hidden[:,:d.end])
    native,amp = m._causal_complex_phase_amp(comp,100.,d.f0*.8,d.f0*1.2,max_support_sec=.45)
    ix = np.arange(len(d.r))[:,None],d.onsets
    response = np.array([[row[o:o+d.sd].T.mean() for o in trial]
                         for row,trial in zip(hidden,d.onsets)])
    error = centroids(d,native[ix],amp[ix],response,folder)
    alignment = m.safe_average(np.cos(np.radians(error[:,1:])))
    unwrapped = np.unwrap(native,axis=1)
    sign = 1 if np.nanmedian(np.diff(unwrapped[:,d.fix:d.end],axis=1))>=0 else -1
    plv = np.empty((len(d.r),5))
    for i,times in enumerate(d.onsets):
        for j,(start,stop) in enumerate(zip(times,times[1:])):
            theta = 2*np.pi*np.arange(stop-start)/(stop-start)
            delta = (unwrapped[i,start:stop]*sign-theta+np.pi)%(2*np.pi)-np.pi
            plv[i,j] = abs(np.mean(np.exp(1j*delta)))
    rows,coverage = [],[]
    ids = np.concatenate(d.bins)
    for panel,mat,avg,label in [('D',error,alignment,'Mean onset alignment'),('E',plv,plv.mean(1),'Mean encoding PLV')]:
        for i,v in enumerate([*mat.T,avg]):
            metric = label if i==mat.shape[1] else ('O' if panel=='D' else 'IOI ')+str(i+1)
            good = ids[np.isfinite(v[ids]+d.r[ids])]
            x,y = d.r[good],v[good]
            rho = stats.spearmanr(x,y)[0] if len(x)>1 and np.ptp(x) and np.ptp(y) else np.nan
            coverage.append(dict(model=d.model,panel=panel,metric=metric,n_valid=len(x),n_R1=(x==1).sum(),
                                 n_jitter=(x<1).sum(),rho=rho))
            for k,ix in enumerate(d.bins):
                values = v[ix][np.isfinite(v[ix])]
                mean = float(values.mean()) if len(values) else np.nan
                rows.append(dict(panel=panel,metric=metric,bin_index=k,mean=mean))
    for data,name in [(rows,'bins'),(coverage,'coverage')]:
        pd.DataFrame(data).to_csv(folder/(name+'.csv'),index=False)


def run(row,device):
    folder = WORK/row.model
    folder.mkdir(exist_ok=True,parents=True)
    d,hidden = cohort(row,device)
    print(row.model,'response correct:',d.arr.sum(),(~d.arr).sum(),flush=True)
    phase(d,hidden,folder)
    spectrum(d,hidden,folder)
