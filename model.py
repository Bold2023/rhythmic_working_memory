"""The C6 excitatory/inhibitory network with short-term synaptic plasticity."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn.functional import linear


class Projection(nn.Module):
    """Store weights as weight[source, destination] to match the checkpoints."""
    def __init__(self, mask):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(mask.shape[1]))
        self.weight = nn.Parameter(torch.zeros_like(mask))
        self.register_buffer('mask', mask, persistent=False)

    def forward(self, x):
        return linear(x, self.weight.T, self.bias)


class C6(nn.Module):
    def __init__(self):
        super().__init__()
        # Only the 80 excitatory units receive direct input and drive the readout.
        input_mask = torch.ones(33, 100)
        input_mask[:, 80:] = 0
        output_mask = torch.ones(100, 3)
        output_mask[80:] = 0
        self.input2h = Projection(input_mask)
        self.h2h = Projection(1 - torch.eye(100))
        self.h2output = Projection(output_mask)
        self.init_hidden = nn.Parameter(torch.zeros(1, 100))

        # Even indices use facilitating synapses and odd indices use depressing synapses.
        self.register_buffer('U', torch.tensor([[.15, .45] * 50]), persistent=False)
        self.register_buffer('alpha_stf', torch.tensor([[10 / 1500, 10 / 200] * 50]), persistent=False)
        self.register_buffer('alpha_std', torch.tensor([[10 / 200, 10 / 1500] * 50]), persistent=False)

    @torch.no_grad()
    def initialize(self, seed):
        """Initialize weights for training from scratch."""
        rng = np.random.RandomState(seed)

        def gamma(shape, rows, cols):
            weights = rng.gamma(shape, 1., size=(rows, cols))
            rng.rand(rows, cols)  # Preserve the random sequence even at full connectivity.
            return torch.tensor(weights, dtype=torch.float32)

        self.input2h.weight.copy_(.3 * gamma(.2, 33, 100) * self.input2h.mask)
        recurrent = gamma(.1, 100, 100)
        recurrent[:, 80:] = gamma(.2, 100, 20)
        recurrent[80:] = -gamma(.2, 20, 100)
        self.h2h.weight.copy_(2 * recurrent * self.h2h.mask)
        self.h2output.weight.copy_(gamma(.1, 100, 3) * self.h2output.mask)
        self.init_hidden.uniform_(-.2, .2).abs_()

    @torch.no_grad()
    def project_dale(self):
        """After Adam, constrain outgoing weights by presynaptic cell type."""
        self.h2h.weight[:80].clamp_(min=0)
        self.h2h.weight[80:].clamp_(max=0)
        self.h2h.weight.mul_(self.h2h.mask)

    def forward(self, inputs, *, noisy, generator=None, return_state=False):
        """Return logits and training activity, or just the last (h, x, u) for Fig. 2D/E."""
        h = self.init_hidden.expand(inputs.shape[1], -1).contiguous()
        x = torch.ones_like(h)
        u = self.U.expand_as(h).contiguous()
        dt, alpha = .01, .1  # time step in seconds, time step / membrane time constant
        input_scale = math.sqrt(2 / alpha) * .004
        recurrent_scale = math.sqrt(2 * alpha) * .02
        activity, logits = [], []
        for step in inputs:
            if noisy:
                # Keep the paired CPU noise stream even when replaying the sample on CUDA.
                step = step + torch.randn(step.shape, generator=generator).to(step.device) * input_scale
                noise = torch.randn(h.shape, generator=generator).to(h.device) * recurrent_scale
            else:
                noise = 0.

            # Update available resources x and utilization u before recurrent transmission.
            x = (x + self.alpha_std * (1 - x) - dt * u * x * h).clamp(0, 1)
            u = (u + self.alpha_stf * (self.U - u) + dt * self.U * (1 - u) * h).clamp(0, 1)
            current = self.input2h(step) + self.h2h(u * x * h)
            h = torch.relu(h * (1 - alpha) + alpha * current + noise)
            if not return_state:
                logits.append(self.h2output(h))
                if self.training:
                    activity.append(h)
        if return_state:
            return h, x, u
        return torch.stack(logits), torch.stack(activity) if self.training else None
