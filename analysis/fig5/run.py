"""Rebuild Fig. 5 inputs. Only the two fixed 2D examples are read from data/."""
from setup5 import ROOT, HERE, OUTPUT
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd


def examples():
    scores={}
    for label in ('Position','Direction'):
        name='example_'+label.lower()+'.npz'
        source=ROOT/'data/fig5'/name
        shutil.copyfile(source,OUTPUT/name)
        with np.load(source,allow_pickle=False) as a:
            labels=a['labels']
            for state,xy in zip(['Activity h','Efficacy x·u'],a['xy']):
                early=xy[:,0]
                centers=np.stack([early[:,labels==j].mean(axis=(0,1)) for j in np.unique(labels)])
                template=centers[labels]
                s=2*(xy*template).sum((2,3))/((xy**2).sum((2,3))+(template**2).sum())
                scores[label+' '+state]=s.ravel()
    names=[c+' '+t for c in ('Rhy','Arr') for t in ('Early','Mid','Late')]
    pd.DataFrame(scores,index=names).T.to_csv(OUTPUT/'example_ccc.csv')


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    examples()
    for script in ['delay.py','phase.py']:
        subprocess.run([sys.executable,'-B',str(HERE/script)],check=True)


if __name__=='__main__':
    main()
