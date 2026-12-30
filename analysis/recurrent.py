"""Replay the C6 network with short-term synaptic plasticity and fixed stimulus timing."""
import torch
import numpy as np
import torch.nn as nn
from torch.nn import functional as F


class InputLayer(nn.Module):
    def __init__(self, **params):
        super().__init__()
        self.bias = nn.Parameter(params["init_input_b"])
        self.weight = nn.Parameter(params["init_input_weight"])

    def forward(self, input):
        return F.linear(input, self.weight.t().type(torch.float32), self.bias)


class RnnLayer(nn.Module):
    def __init__(self, **params):
        super().__init__()
        assert params["dale_mode"] == "projection"
        self.register_buffer("ei_matrix", params["EI_MATRIX"].detach().clone(), persistent=False)
        self.register_buffer("weight_mask", params["w_rnn_mask"].detach().clone(), persistent=False)
        self.bias = nn.Parameter(params["init_rnn_b"])
        self.weight = nn.Parameter(params["init_rnn_weight"])
        self.apply_dale_projection()

    def effective_weight(self):
        return self.weight * self.weight_mask

    def apply_dale_projection(self):
        with torch.no_grad():
            projected = self.ei_matrix * torch.relu(self.ei_matrix * self.weight)
            self.weight.copy_(projected * self.weight_mask)


class OutputLayer(nn.Module):
    def __init__(self, **params):
        super().__init__()
        self.bias = nn.Parameter(params["init_output_b"])
        self.weight = nn.Parameter(params["init_output_weight"])

    def forward(self, input):
        return F.linear(input, self.weight.t().type(torch.float32), self.bias)


class EITauSTSP(nn.Module):
    """Use separate excitatory and inhibitory membrane time constants."""

    def __init__(self, **p):
        super().__init__()
        self.params = p
        self.device = p["device"]
        self.is_noise = False
        self.masse_update = p["neuron_update_version"] == "masse_outer_relu"
        assert self.masse_update and p["use_stsp"] and p["synapse_config"] == "full"
        self.input2h = InputLayer(**p)
        self.h2h = RnnLayer(**p)
        self.h2output = OutputLayer(**p)
        self.init_hidden = nn.Parameter(torch.empty(1, p["hidden_size"]).uniform_(-0.2, 0.2).abs())
        alpha = torch.full((1, p["hidden_size"]), p["alpha_neuron"], device=self.device)
        alpha[:, p["e_size"] :] = p["time_step"] / p["inhibitory_tau_ms"]
        self.register_buffer("unit_alpha", alpha, persistent=False)

    def init_syn_x_state(self, batch_size):
        return self.params["init_syn_x"].expand(batch_size, -1).contiguous().to(self.device)

    def init_syn_u_state(self, batch_size):
        return self.params["init_syn_u"].expand(batch_size, -1).contiguous().to(self.device)


@torch.jit.script
def integrate(
    drive: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor,
    h: torch.Tensor,
    x: torch.Tensor,
    u: torch.Tensor,
    ad: torch.Tensor,
    af: torch.Tensor,
    U: torch.Tensor,
    alpha: torch.Tensor,
    dt: float,
):
    # Keep the three state trajectories together for consistent CUDA rounding.
    hs = torch.jit.annotate(list[torch.Tensor], [])
    xs = torch.jit.annotate(list[torch.Tensor], [])
    us = torch.jit.annotate(list[torch.Tensor], [])
    for d in drive:
        x = torch.clamp(x + ad * (1 - x) - dt * u * x * h, 0.0, 1.0)
        u = torch.clamp(u + af * (U - u) + dt * U * (1 - u) * h, 0.0, 1.0)
        current = d + torch.nn.functional.linear(u * x * h, w.t(), bias)
        # Keep the current sum separate from the CUDA state update to preserve float32 rounding.
        h = torch.relu(h * (1 - alpha) + current.contiguous() * alpha)
        hs.append(h)
        xs.append(x)
        us.append(u)
    return torch.stack(hs), torch.stack(xs), torch.stack(us)


def scripted_forward(m, inputs):
    """Project inputs in parallel, then compute activity, synaptic states and logits."""
    p = m.params
    size = inputs.shape[1]
    assert not m.is_noise and not p.get("delay_tonic_current", 0.0)
    h, x, u = integrate(
        m.input2h(inputs),
        m.h2h.effective_weight(),
        m.h2h.bias,
        m.init_hidden.expand(size, -1).contiguous(),
        m.init_syn_x_state(size),
        m.init_syn_u_state(size),
        p["alpha_std"],
        p["alpha_stf"],
        p["U"],
        m.unit_alpha,
        float(p["dt_sec"]),
    )
    return h, x, u, m.h2output(h)


class TimelineCreator:
    """Calculate the fixed epoch boundaries in time steps and direction tuning."""

    def __init__(self, **p):
        self.p = p
        dt = p["time_step"]
        self.items = p["stimulus_num"]
        self.stim = p["stimulus_duration"] // dt
        span = (self.items - 1) * (p["inter_onset_interval"] // dt) + self.stim
        self.fix = p["fixation_duration"] // dt
        self.ds = self.fix + span
        self.de = self.ds + p["delay_duration"] // dt
        self.res = self.de + span
        self.response = self.res + int(p["grace_steps"])
        self.full = self.res + p["response_duration"] // dt

        direction = np.linspace(0, 2 * np.pi, p["direction_num"], endpoint=False)
        preferred = np.linspace(0, 2 * np.pi, p["tuning_neuron_num"], endpoint=False)
        kappa = p["tuning_kappa"]
        curves = p["tuning_height"] * np.exp(kappa * np.cos(direction[:, None] - preferred)) / np.exp(kappa)
        self.tuning = curves[np.asarray(p["channel_to_direction_mapping"])]


class Checkpoint(TimelineCreator):
    def inputs(self, ids, onsets):
        x = np.zeros((self.full, len(ids), self.p["input_size"]), dtype=np.float32)
        x[: self.res, :, -1] = 4
        offset = np.arange(self.stim)[:, None]
        trial = np.arange(len(ids))
        for k in range(self.items):
            x[self.fix + onsets[:, k] + offset, trial, :-1] = self.tuning[self.seq[ids, k]]
            x[self.de + int(self.source["test_onsets"][k]) + offset, trial, :-1] = self.tuning[
                self.test[ids, k]
            ]
        return x


def fixed_context(cp, device):
    p = {k: v.to(device) if torch.is_tensor(v) else v for k, v in cp["params"].items()}
    p["device"] = device
    context = Checkpoint(**p)
    context.net = EITauSTSP(**p).to(device).eval()
    context.net.load_state_dict(cp["model_state_dict"], strict=True)
    return context
