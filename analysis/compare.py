"""Compare recomputed data and rendered figures with the supplied references."""
import csv
import json
import numpy as np
import pandas as pd
from PIL import Image, ImageChops

ATOL=1e-8
RTOL=1e-7
FIXED={'fig4/example_direction.npz','fig5/example_direction.npz','fig5/example_position.npz'}


def load(path):
    if path.suffix=='.json':
        return {k:np.asarray([v]) for k,v in json.loads(path.read_text(encoding='utf8')).items()}
    if path.suffix=='.npz':
        with np.load(path,allow_pickle=False) as z:
            return {k:z[k] for k in z.files}
    table=pd.read_csv(path,float_precision='round_trip')
    return {k:table[k].to_numpy() for k in table}


def inspect(name,key,x,y,origin):
    row=dict(file=name,field=key,source=origin,count=x.size,changed=0,outside=0,
             max_abs=0.,decisions=0,stars=0,status='exact')
    if x.shape!=y.shape:
        row.update(status='shape changed',outside=max(x.size,y.size,1))
        return row
    if x.dtype.kind in 'iufc' and y.dtype.kind in 'iufc':
        dtype=np.complex128 if 'c' in (x.dtype.kind,y.dtype.kind) else np.float64
        x,y=x.astype(dtype),y.astype(dtype)
        finite=np.isfinite(x)&np.isfinite(y)
        same=(x==y)|(np.isnan(x)&np.isnan(y))
        close=np.isclose(y,x,rtol=RTOL,atol=ATOL,equal_nan=True)
        row['max_abs']=float(np.abs(y[finite]-x[finite]).max(initial=0.))
        if key in ('p','q','p_fwer','pearson_p'):
            row['decisions']=int(((x<.05)!=(y<.05)).sum())
            flips=[(x<t)!=(y<t) for t in (.05,.01,.001)]
            row['stars']=int(np.logical_or.reduce(flips).sum())
    else:
        # Labels, categories and Boolean arrays must match exactly.
        same=close=np.asarray(pd.Series(x.ravel()).fillna('').astype(str)==
                              pd.Series(y.ravel()).fillna('').astype(str))
    row.update(changed=int((~same).sum()),outside=int((~close).sum()))
    if row['outside'] or row['stars']:
        row['status']='review'
    elif row['changed']:
        row['status']='within tolerance'
    return row


def compare(root, number):
    figure=f'fig{number}'
    reference=root/'data'/figure
    replay=root/'rebuilt/data'/figure
    report=root/'rebuilt/comparison'
    report.mkdir(exist_ok=True,parents=True)
    extensions={'.csv','.npz','.json'}
    files=sorted(p.name for p in reference.iterdir() if p.suffix in extensions)
    actual={p.name for p in replay.iterdir() if p.suffix in extensions}
    if set(files)!=actual:
        raise ValueError(f'{figure} result file set differs: {set(files)^actual}')
    rows=[]
    for filename in files:
        a,b=load(reference/filename),load(replay/filename)
        if a.keys()!=b.keys():
            raise ValueError(f'{filename} fields differ: {a.keys()^b.keys()}')
        source='replayed'
        if figure+'/'+filename in FIXED:
            source='fixed projection'
        elif filename=='example_ccc.csv':
            source='recomputed from fixed projections'
        for key in a:
            rows.append(inspect(filename,key,a[key],b[key],source))
    with (report/(figure+'.csv')).open('w',newline='',encoding='utf-8-sig') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    violations=sum(r['outside'] for r in rows)
    decisions=sum(r['decisions'] for r in rows)
    stars=sum(r['stars'] for r in rows)
    images=[]
    extras={2:['fig2-sup1'],4:['fig4-sup1'],5:['fig5-sup1']}
    for stem in [figure,*extras.get(number,[])]:
        before=root/'figs'/(stem+'.png')
        image_status='no supplied image'
        if before.exists():
            with Image.open(before) as a,Image.open(root/'rebuilt/figs'/(stem+'.png')) as b:
                same=a.size==b.size and ImageChops.difference(a.convert('RGB'),b.convert('RGB')).getbbox() is None
            image_status='identical pixels' if same else 'pixels differ'
        images.append(f'{stem} {image_status}')
    print(f'{figure}: {len(files)} data files, {violations} values outside tolerance, '
          f"{decisions} changes at 0.05, {stars} changes across significance thresholds. PNG: {', '.join(images)}.",flush=True)
    alert=[r for r in rows if r['outside'] or r['stars']]
    for r in alert[:10]:
        print(f"  {r['file']} / {r['field']}: {r['outside']} outside tolerance, "
              f"max absolute error {r['max_abs']:.6g}, threshold changes {r['stars']}",flush=True)
    return not (violations or stars)
