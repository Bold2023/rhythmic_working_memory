"""Replay fixed Match trials and select responses for Figure 3."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn.functional import linear

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from analysis.recurrent import TimelineCreator, integrate


def load(model, ioi, device):
    cp = torch.load(ROOT/'models'/(model+'.pth'), weights_only=True, map_location=device)
    p, w = cp['params'], cp['model_state_dict']
    assert p['inter_onset_interval'] == ioi and p['stimulus_num'] == 6
    assert p['dale_mode'] == 'projection' and p['neuron_update_version'] == 'masse_outer_relu'
    t = TimelineCreator(**p)
    with np.load(ROOT/'inputs/fig3.npz') as z:
        t.sample_seq = z['sample_seq']
        t.sample_onsets = z[f'sample_onsets_{ioi}']
        t.test_onsets = z[f'test_onsets_{ioi}']
    t.w = w
    t.sd, t.end, t.test = t.stim, t.ds, t.de
    t.recurrent = w['h2h.weight']*p['w_rnn_mask']
    t.alpha = torch.full((1,p['hidden_size']),p['alpha_neuron'],device=device)
    t.alpha[:,p['e_size']:] = p['time_step']/p['inhibitory_tau_ms']
    return t


def inputs(t, side, ids):
    drive = np.zeros((t.full, len(ids), t.p['input_size']), dtype=np.float32)
    drive[:t.res,:,-1] = 4
    offset = np.arange(t.sd)[:,None]
    trial = np.arange(len(ids))
    for j in range(6):
        # Match trials repeat the sample directions at test.
        direction = t.tuning[t.sample_seq[ids,j]]
        drive[t.fix + t.sample_onsets[side,ids,j] + offset, trial, :-1] = direction
        drive[t.test + int(t.test_onsets[j]) + offset, trial, :-1] = direction
    return torch.as_tensor(drive, device=t.recurrent.device)


def initial(t, n):
    return tuple(x.expand(n,-1).contiguous() for x in (t.w['init_hidden'],t.p['init_syn_x'],t.p['init_syn_u']))


@torch.inference_mode()
def responses(t):
    """Keep noise-free trials with a Match choice at every scored response step."""
    p,w = t.p,t.w
    hidden,conditions,pairs = [],[],[]
    for side in (1,0):
        for start in range(0,1200,160):
            ids = np.arange(start,start+160)
            n = min(len(ids),1200-start)
            # Pad the last batch for the CUDA kernel. Only the first n trials are scored.
            ids = np.minimum(ids,1199)
            d = linear(inputs(t,side,ids),w['input2h.weight'].T,w['input2h.bias'])
            h = integrate(d,t.recurrent,w['h2h.bias'],*initial(t,len(ids)),
                          p['alpha_std'],p['alpha_stf'],p['U'],t.alpha,float(p['dt_sec']))[0]
            pred = linear(h,w['h2output.weight'].T,w['h2output.bias']).argmax(-1)
            ok = (pred[t.res+p['grace_steps']:,:n] == 1).all(0).cpu().numpy()
            selected = np.flatnonzero(ok)
            hidden.append(h[:t.test,selected].transpose(0,1).cpu().numpy())
            conditions.extend([side]*len(selected))
            pairs.extend(ids[selected])
    return np.concatenate(hidden),np.asarray(conditions,dtype=bool),np.asarray(pairs)
