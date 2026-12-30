"""Fit LDA axes on noisy training trials and measure held-out geometry for Fig. 5A2."""
from setup5 import ROOT, STREAMS, OUTPUT
from analysis.stats import sem, signed_p
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import torch
from scipy.stats import false_discovery_control
from f4_replay import bank
from analysis.recurrent import fixed_context, integrate
from analysis.metrics import geometry_values, shared_lda

stages = ['Early','Mid','Late']
states = ['Activity h','Efficacy x·u']
keys = ['model','feature','state','stage']
ukeys = keys + ['target']


def noise(x):
    """Keep the CUDA normal stream at 36,864 lanes across different launch grids."""
    if not x.is_cuda:
        return torch.randn_like(x)
    prop = torch.cuda.get_device_properties(x.device)
    stride = prop.multi_processor_count * prop.max_threads_per_multi_processor
    width = 36864
    if stride < width:
        raise RuntimeError("Figure 5A2 needs at least 36,864 resident CUDA threads across the GPU "
                           f"to match the reference noise stream. This device provides {stride:,}. "
                           "Use python reproduce.py --figure 5 --plot-only to draw the supplied data.")
    rows = 4*((x.numel()-1)//(4*width)+1)
    vals = torch.randn((rows,stride), dtype=x.dtype, device=x.device)
    return vals[:, :width].contiguous().flatten()[:x.numel()].view_as(x)


def noisy_forward(net, inputs):
    p = net.params
    assert net.masse_update and p["is_noise"]
    alpha = net.unit_alpha
    scale_in = np.sqrt(2 / p["alpha_neuron"]) * p["noise_in"]
    scale_rec = np.sqrt(2 * p["alpha_neuron"]) * p["noise_rnn"]
    drive = net.input2h(inputs + noise(inputs) * scale_in)
    drive = drive + (noise(drive) * scale_rec) / alpha
    n = inputs.shape[1]
    return integrate(drive, net.h2h.effective_weight(), net.h2h.bias,
                         net.init_hidden.expand(n,-1).contiguous(),
                         net.init_syn_x_state(n), net.init_syn_u_state(n),
                         p['alpha_std'],p['alpha_stf'],p['U'],alpha,float(p['dt_sec']))


@torch.inference_mode()
def replay(k, device):
    cp = torch.load(ROOT/'models'/(k+'.pth'), map_location='cpu', weights_only=True)
    ctx = fixed_context(cp, device)
    b = bank(ctx.p['inter_onset_interval'])
    seq = b['seq']
    _, groups = np.unique(seq,axis=0,return_inverse=True)
    tr,te = next(StratifiedGroupKFold(2, shuffle=True, random_state=415).split(seq,b['half_change'],groups))
    assert len(tr)==len(te)==600 and not set(groups[tr]) & set(groups[te])
    ctx.seq,ctx.test,ctx.source = seq,b['test_seq'],b
    torch.manual_seed(STREAMS[k]['noise'])
    starts = (ctx.ds,(ctx.ds+ctx.de-40)//2,ctx.de-40)
    X = np.empty((2,3,2,len(seq),100),np.float64)
    for side in range(2):
        for lo in range(0,len(seq),200):
            ix = np.arange(lo,lo+200)
            x = ctx.inputs(ix,b['onsets'][side,ix])
            h,r,u = noisy_forward(ctx.net,torch.as_tensor(x[:ctx.de],device=device))
            for j,t in enumerate(starts):
                sl = slice(t,t+40)
                X[0,j,side,lo:lo+len(ix)] = h[sl].double().mean(0).cpu().numpy()
                X[1,j,side,lo:lo+len(ix)] = (r[sl]*u[sl]).double().mean(0).cpu().numpy()
    assert np.isfinite(X).all()
    return tr,te,X,seq


def scores(k,device):
    tr,te,X,seq = replay(k,device)
    rows=[]
    for task,count,K in [('Position',8,6),('Direction',6,8)]:
        for idx in range(count):
            if task == 'Position':
                hit = seq==idx
                good = hit.sum(1)==1
                a,b=tr[good[tr]],te[good[te]]
                y,tag = hit.argmax(1),'D'+str(idx)
            else:
                a,b=tr,te
                y,tag=seq[:,idx],'S'+str(idx+1)
            assert len(np.unique(y[a]))==len(np.unique(y[b]))==K
            for i,state in enumerate(states):
                c,w = shared_lda(X[i][:,:,a].reshape(-1,100),np.tile(y[a],6))
                v = (X[i][:,:,b]-c)@w
                snr=geometry_values([v[:,:,y[b]==j] for j in range(K)])
                for stage,vals in zip(stages,snr):
                    rows.append((k,task,state,stage,tag,len(a),len(b),*vals))
    return pd.DataFrame(rows,columns=ukeys+['train','held','Rhy','Arr'])


def main():
    torch.set_num_threads(1)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cpu':
        print('CPU random draws differ from the reference CUDA stream. A2 results may differ.',flush=True)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    # The first JIT call can round differently from the optimized recurrence.
    # Keep simulation order fixed, then restore the table's model order.
    first = ['C6_IOI250_2', 'C6_IOI350_1', 'C6_IOI500_1']
    order = first + [k for k in STREAMS if k not in first]
    frames={}
    for k in order:
        t=time.monotonic()
        frames[k]=scores(k,device)
        print('Fig5A2',k,device,round(time.monotonic()-t,1),'s',flush=True)
    df=pd.concat([frames[k] for k in STREAMS],ignore_index=True)
    summary=aggregate(df,list(STREAMS))
    df.to_csv(OUTPUT/'A2_by_target.csv',index=False)
    summary.to_csv(OUTPUT/'A2_stats.csv',index=False)


def aggregate(df, models):
    n = len(models)
    assert n == len(set(models)) == 20
    assert len(df)==84*n and not df.duplicated(ukeys).any() and np.isfinite(df[['Rhy','Arr']]).all().all()
    for feat,t in df.groupby('feature'):
        assert t.groupby(keys).size().eq(8 if feat=='Position' else 6).all()
    agg = df.groupby(keys,sort=False)[['Rhy','Arr']].mean().reset_index()
    rows = []
    for label,sub in agg.groupby(keys[1:],sort=False):
        a,b = sub.set_index('model').loc[models,['Rhy','Arr']].to_numpy().T
        p = signed_p(a-b)
        rows.append((*label,a.mean(),sem(a),b.mean(),sem(b),p))
    s = pd.DataFrame(rows,columns='feature state stage Rhy Rsem Arr Asem p'.split())
    s['q'] = false_discovery_control(s.p)
    return s


if __name__=="__main__":
    main()
