"""Recompute Fig. 4 and its supplement from 20 checkpoints and paired trial inputs."""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import pandas as pd
import torch

from f4_replay import ROOT, bank, paired
from f4_metrics import coherence, geometry, unit_metrics

HERE = Path(__file__).resolve().parent
WORK = ROOT / 'work/fig4'
DATA = ROOT / 'rebuilt/data/fig4'


def make_jobs():
    rows = pd.read_csv(ROOT / 'data/models.csv').sort_values('model')
    return [(r.model, r.ioi, r.randomization_row) for r in rows.itertuples()]


def run_cpu(job):
    torch.set_num_threads(1)
    key, ioi, index, device = job
    print('CPU replay', key, flush=True)
    b = bank(ioi)
    h, xu = paired(key, b, 'cpu')
    if device == 'cpu':
        np.savez_compressed(WORK / 'geometry' / (key + '.npz'), **geometry(key, b, h, xu))
    del xu
    with np.load(HERE / 'randomization.npz') as r:
        spectral = coherence(h, b, r['tie'][index], r['order'][index], r['shift'][index])
    exact = unit_metrics(h, b, spectral['active'])
    np.savez_compressed(WORK / (key + '.npz'), **spectral, **exact, ioi_ms=ioi)
    return key + ' complete'


def run_gpu(job):
    key, ioi, _, device = job
    print('LDA replay', key, device, flush=True)
    b = bank(ioi)
    h, xu = paired(key, b, device)
    np.savez_compressed(WORK / 'geometry' / (key + '.npz'), **geometry(key, b, h, xu))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=2, help='CPU processes for panels A–C and the supplement')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='replay device for panel D, default CUDA if available')
    args = parser.parse_args()
    torch.set_num_threads(1)
    jobs = make_jobs()
    (WORK / 'geometry').mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    merged = [(*job, args.device) for job in jobs]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = [pool.submit(run_cpu, job) for job in merged]
        if args.device == 'cuda':
            for job in merged:
                run_gpu(job)
        for result in results:
            print(result.result(), flush=True)
    from f4_summary import summarize
    summarize(jobs, WORK, DATA)
    print('Rebuilt Fig. 4 in', DATA)


if __name__ == '__main__':
    main()
