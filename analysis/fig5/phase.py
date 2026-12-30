"""Replay the paired stimuli from Fig. 4 without injected noise for Fig. 5B–D."""
from setup5 import WORK, STREAMS, OUTPUT
from concurrent.futures import ProcessPoolExecutor
from analysis.stats import sem, signed_p
import circular_order
from types import SimpleNamespace
import time
import torch
import numpy as np
import pandas as pd
from scipy import signal,fft
from scipy.stats import false_discovery_control, spearmanr
from f4_replay import bank, paired
from analysis.metrics import factors, mean_range, project, robust_axis
import measures as m


def preferred_directions(h,a):
    start = int(a["fix"]) + a["onsets"]
    stop = start + int(a["stim"])
    sample = np.stack([mean_range(h[c],start[c],stop[c]) for c in range(2)])
    pre = np.stack([mean_range(h[c],start[c]-10,start[c]) for c in range(2)])
    fit = a['fit']
    dirs,score = m.direction_scores(SimpleNamespace(
        seq_train=np.tile(a["seq"][fit],(2,1)),
        responses=(sample-pre)[:,fit].reshape(-1,start.shape[-1],100)))
    return dirs[score.argmax(0)]


def active_units(h,a):
    # Apply the same spectral activity criterion as in Fig. 4.
    fix,ds=int(a['fix']),int(a['ds'])
    f0=1000/int(a['ioi_ms'])
    freqs=fft.rfftfreq(ds-fix,d=.01)
    band=(freqs>=.8*f0)&(freqs<=1.2*f0)
    taper=signal.windows.dpss(ds-fix,2.5,Kmax=4).astype(np.float32)
    low=np.concatenate([np.flatnonzero(row) for row in a['bin_id'][:2]])
    z=np.stack([factors(v[:,fix:ds].transpose(0,2,1),taper,band) for v in h])
    return (z[:,low]!=0).any(axis=(1,3)).all(axis=0)


def selectivity(h,population,a,preferred,active,rng,period):
    ds,de,held=a['ds'],a['de'],a['heldout']
    eta,orders=[],[]
    for c in (0,1):
        inp=SimpleNamespace(rates=h[c,held,ds:de],population=population[c,held],ds=ds,de=de,dt=10)
        phase=m.phase_reference(inp,(60/period,140/period))[:,active]
        match=a['seq'][held,:,None]==preferred[active]
        known=match.sum(1)==1
        pos=np.where(known & (phase!=0),match.argmax(1),6)
        valid=(pos<6).any(0)
        ix,labels,z=m.pad_units(pos[:,valid],phase[:,valid],6)
        perm=np.empty((1001,len(held),7),np.int8)
        perm[0,:,:6]=np.arange(6)
        perm[1:,:,:6]=rng.random((1000,len(held),6),dtype=np.float32).argsort(axis=-1)
        perm[:,:,6]=6
        sums,cnt=m.aggregate_labels(ix,labels,z,perm,6)
        # Index zero is the observed assignment, before the Fig. 5D permutations.
        orders.append(circular_order.order_counts(sums[0],cnt[0]))
        n=cnt[0].sum(-1)
        total=abs(sums[0].sum(-1))**2/np.maximum(n,1)
        numer=(abs(sums)**2/np.maximum(cnt,1)).sum(-1)-total
        den=n-total
        q=np.divide(numer,den,out=np.full(numer.shape,np.nan),where=den>1e-10)
        eta.append(np.nanmean(np.clip(q,0,1),axis=1))
    return np.array(eta),np.array(orders)


def decode_windows(h,a,period):
    w=40
    design=designs(a)
    ds,de=int(a['ds']),int(a['de'])
    starts=[ds+10*k for k in range(8)]+[de-w]
    assert starts[-2]+w<=de and starts[-1]>=ds
    ker=signal.windows.hann(w,sym=False)*np.exp(-2j*np.pi*np.arange(w)/period)
    scores=np.empty((2,2,9))
    for c in range(2):
        for k,t in enumerate(starts):
            z=np.einsum('ntu,t->nu',signal.detrend(h[c,:,t:t+w],axis=1),ker)
            scores[c,:,k]=decode_features(m.unit_phase(z),design)
    return scores


def run(k):
    torch.set_num_threads(1)
    t=time.monotonic()
    ioi=int(k.split('IOI')[1].split('_')[0])
    a=bank(ioi)
    h,xu=paired(k,a,'cpu')
    del xu
    period=ioi//10
    rng=np.random.default_rng(0)
    rng.bit_generator.state=dict(rng.bit_generator.state,state=STREAMS[k]['phase'])
    axis=robust_axis(h,a['fit'],a['ds'],a['de'],rng)
    errors=boundary(h,a['ds'],axis,period)
    active=active_units(h,a)
    pref=preferred_directions(h,a)
    # Neuronal population activity for Fig. 5D and its supplement is the
    # pointwise mean of h across all 100 units, including the target unit.
    population=h.mean(axis=-1,dtype=np.float64)
    values,orders=selectivity(h,population,a,pref,active,rng,period)
    dec=decode_windows(h,a,period)
    assert np.isfinite(dec).all() and np.isfinite(values).all()
    np.savez_compressed(WORK/(k+'_phase.npz'),phase_error=errors,phase_decode=dec,
                        eta_null=values,order_counts=orders,heldout=a['heldout'],fit=a['fit'],
                        regularity=a['regularity'])
    print('Fig5B-D',k,round(time.monotonic()-t,1),'s',flush=True)


def main():
    WORK.mkdir(parents=True,exist_ok=True)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(run,STREAMS))
    summarize()


def boundary(h,ds,axis,w):
    ker=signal.windows.hann(w,sym=False)*np.exp(-2j*np.pi*np.arange(w)/w)
    ker*=2/signal.windows.hann(w,sym=False).sum()
    tr=np.stack([project(h[c,:,ds-w:ds+w],axis) for c in (0,1)])
    z=np.stack([signal.detrend(v.reshape(-1,w),axis=1)@ker for v in np.split(tr,2,axis=2)],-1)
    z=z.reshape(2,len(h[0]),2)
    good=(abs(z)>1e-6).all(-1)
    er=abs(np.angle(z[...,1]*z[...,0].conj(),deg=True))
    return np.where(good,er,np.nan)


def designs(a):
    tr,te=a['fit'],a['heldout']
    q=a['seq'][:,:,None]==np.arange(8)
    unique=q.sum(1)==1
    indices=[]
    for d in range(8):
        i,j=tr[unique[tr,d]],te[unique[te,d]]
        indices.append((i,q[i,:,d].argmax(1),j,q[j,:,d].argmax(1),6))
    for j in range(6):
        indices.append((tr,a['seq'][tr,j],te,a['seq'][te,j],8))
    return indices


def decode_features(x,design):
    s=[m.decode(x[i],a,x[j],b,n).sum() for i,a,j,b,n in design]
    return [np.mean(s[:8]),np.mean(s[8:])]


def decoding_tests(dec):
    """Test paired accuracy differences across both features and all nine windows."""
    rows = []
    for j, (feature, chance) in enumerate([('Position', 1/6), ('Direction', 1/8)]):
        for k in range(9):
            scores = 100 * (dec[:, j, k] - chance)
            delta = scores[:, 0] - scores[:, 1]
            rows.append((feature, k + 1, delta.mean(), signed_p(delta)))
    tests = pd.DataFrame(rows, columns=['feature', 'window', 'delta', 'p'])
    tests['q'] = false_discovery_control(tests.p)
    return tests


def summarize():
    ids=list(STREAMS)
    assert len(ids)==20
    bins,corr,eta,dec=[],[],[],[]
    orders=[]
    for k in ids:
        with np.load(WORK/(k+'_phase.npz'),allow_pickle=False) as c:
            test=c['heldout']
            assert len(test)==899 and len(c['fit'])==301
            assert not set(test).intersection(c['fit'])
            R=c['regularity'][:,test]
            e=c['phase_error'][:,test]
            assert (R[0]==1).all() and (R[1]<1).all()
            groups_R=np.array_split(np.argsort(R[1],kind='stable'),7)+[np.arange(len(test))]
            for j,ix in enumerate(groups_R):
                side=int(j<7)
                bins.append(dict(bin=j+1,mean_R=R[side,ix].mean(),degrees=np.nanmean(e[side,ix])))
            good=np.isfinite(e)
            corr.append(spearmanr(R[good],e[good]).statistic)
            eta.append(c['eta_null'])
            orders.append(c['order_counts'])
            # Store scores by feature, time window and timing condition.
            dec.append(c['phase_decode'].transpose(1,2,0))
    bins=pd.DataFrame(bins)
    B=pd.DataFrame([dict(bin=j,mean_R=g.mean_R.mean(),degrees=g.degrees.mean(),
                         sem=sem(g.degrees.to_numpy())) for j,g in bins.groupby('bin')])
    # Pool both timing conditions for one held-out correlation per model.
    z=np.arctanh(np.clip(corr,-.9999999,.9999999))
    p=signed_p(z)
    assoc=pd.DataFrame([dict(measure='combined',rho=np.tanh(z.mean()),p=p,q=p)])
    eta=np.array(eta)
    assert eta.shape==(len(ids),2,1001)
    obs=eta[:,:,0]
    model_D=pd.DataFrame(dict(model_id=ids,regular=obs[:,0],jitter=obs[:,1]))
    null=eta[:,:,1:].mean(0)
    lower,upper=np.quantile(null,[.025,.975],axis=1)
    D=pd.DataFrame([dict(regular_sem=sem(obs)[0],jitter_sem=sem(obs)[1],
                        regular_025=lower[0],regular_975=upper[0],jitter_025=lower[1],jitter_975=upper[1],
                        p=signed_p(obs[:,0]-obs[:,1]))])

    dec = np.stack(dec)
    results={'B_bins':B,'B_correlations':assoc,'C_tests':decoding_tests(dec),
             'D_models':model_D,'D_estimates':D,
             'D_permutation_means':pd.DataFrame(dict(permutation=np.arange(1,1001),regular=null[0],jitter=null[1]))}
    results.update(circular_order.tables(ids,orders))
    for name,table in results.items():
        table.to_csv(OUTPUT/(name+'.csv'),index=False)
    np.savez_compressed(OUTPUT/'C_decoding.npz',models=ids,E=dec)

if __name__=='__main__':
    main()
