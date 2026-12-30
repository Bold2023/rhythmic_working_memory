"""Rebuild Figure 3 A-E from C6 weights and fixed stimulus schedules."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import time
import analyze  # Set thread limits before importing the numerical libraries.
import numpy as np
import pandas as pd
import torch
from analyze import OUT, WORK
from network import HERE, ROOT
from group import se, spectral, tests


def summarize(meta):
    OUT.mkdir(exist_ok=True,parents=True)
    def save(df,filename):
        df.to_csv(OUT/(filename+'.csv'),index=False)
    names = meta.model.to_list()
    assert len(names)==len(set(names))==20
    def collect(key):
        return pd.concat([pd.read_csv(WORK/k/(key+'.csv')).assign(model=k) for k in names],ignore_index=True)
    save(collect('fits'),'reference_and_folds')
    save(collect('trials'),'bin_membership')
    coverage = collect('coverage')
    save(coverage,'R_coverage')
    spectra = []
    for k in names:
        with np.load(WORK/k/'spectrum.npz') as z:
            spectra.append(dict(z))
    def stack(key):
        return np.stack([s[key] for s in spectra])
    cohort = meta[['model','ioi']].copy()
    for key in ['n_jitter','n_r1','n_balanced']:
        cohort[key] = stack(key)
    cohort['n_r1_balanced'] = cohort.n_balanced-cohort.n_jitter
    save(cohort,'cohort')
    curves,x,rel,display = stack('curves'),stack('x')[0],stack('rel')[0],stack('display')
    freq,cls = spectral(x,curves,display)
    save(freq,'frequency')
    save(cls,'clusters')
    np.savez_compressed(OUT/'spectral_input.npz',model=np.asarray(names),curves=curves,freq=x,
                        display_omega2=display)
    med,power = stack('medians').mean(0),stack('power')
    save(pd.DataFrame(dict(R=np.repeat(med,len(rel)),frequency=np.tile(rel,8),
                           mean=power.mean(0).ravel())),'C6_B')
    (OUT/'C_example.csv').write_bytes((WORK/'C6_IOI400_3/example.csv').read_bytes())
    grouped = collect('bins').pivot(index=['panel','metric','bin_index'],columns='model',values='mean')[names]
    summary = grouped.agg(['mean','count'],axis=1)
    summary['sem'] = se(grouped.to_numpy().T)
    save(summary[['mean','sem','count']].reset_index(),'C6_DE')
    save(tests(coverage,names),'DE_tests')


def process_batch(meta,device,batch):
    # Keep the same five batches because the first CUDA pass in each process
    # can round differently before JIT optimization, affecting the O1 amplitude threshold.
    queue = list(meta.sort_values('stream').itertuples())
    selected = queue[:1] if batch==0 else queue[batch::4]
    for row in selected:
        start = time.perf_counter()
        analyze.run(row,device)
        print(row.model,'completed',round(time.perf_counter()-start,1),'s',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--workers',type=int,default=1,choices=range(1,6),help='Independent replay processes')
    parser.add_argument('--batch',type=int,choices=range(5),help=argparse.SUPPRESS)
    args = parser.parse_args()
    meta = pd.read_csv(ROOT/'data/models.csv')
    print('Figure 3 device',args.device,flush=True)
    if args.batch is None:
        def launch(i):
            subprocess.run([sys.executable,'-B',str(HERE/'run.py'),'--device',args.device,'--batch',str(i)],check=True)
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(launch,[1,2,3,4,0]))
        summarize(meta)
    else:
        process_batch(meta,args.device,args.batch)
