"""Load the shared C6 model and the parameters needed for the orbit analysis."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import model_from_checkpoint, paired_trials
from task import Task


def load(model, ioi, device):
    cp = torch.load(ROOT/'models'/(model+'.pth'), weights_only=True, map_location='cpu')
    p, w = cp['params'], cp['model_state_dict']
    net, checkpoint_ioi = model_from_checkpoint(cp)
    assert checkpoint_ioi == ioi and p['is_noise']
    assert p['dale_mode'] == 'projection' and p['neuron_update_version'] == 'masse_outer_relu'
    task = Task(ioi, seed=0)  # Only encode the fixed trials loaded from disk.
    t = SimpleNamespace(p=p, w=w, model=net.eval().to(device), task=task, trials=paired_trials(task))
    t.sample_onsets = np.stack([trials.sample_onsets for trials in t.trials])
    t.recurrent = w['h2h.weight']*p['w_rnn_mask']
    t.alpha = torch.full((1,p['hidden_size']),p['alpha_neuron'])
    t.alpha[:,p['e_size']:] = p['time_step']/p['inhibitory_tau_ms']
    return t


def inputs(t, side, ids):
    drive, _ = t.task.encode(t.trials[side], ids)
    return drive.to(t.model.init_hidden.device)


def initial(t, n):
    return tuple(x.expand(n,-1).contiguous() for x in (t.w['init_hidden'],t.p['init_syn_x'],t.p['init_syn_u']))
