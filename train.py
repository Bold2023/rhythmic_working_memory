"""Train one C6 model from scratch and select a checkpoint on noise-free validation."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader

from evaluate import evaluate
from model import C6
from task import IOIS, Task


SCHEDULE = {1: .003, 2001: .001, 5001: .0003, 8001: .0001, 10001: .00003, 12501: .00001}


def objective(model, task, logits, target, activity):
    # Average over all time steps and trials, including the zero-weight grace step.
    weights = torch.full((task.end, 1), .1)
    weights[task.response_start] = 0
    weights[task.scored_response] = 5
    ce = cross_entropy(logits.flatten(0, 1), target.flatten(), reduction='none')
    performance = (ce.reshape_as(target) * weights).mean()
    return 10 * performance + 1e-4 * activity.square().mean() + 1e-3 * model.h2h.weight.square().mean()


def train_epoch(model, task, optimizer, shuffle):
    model.train()
    trials = task.draw(512)
    batches = DataLoader(range(len(trials.sample)), batch_size=128, shuffle=True, generator=shuffle)
    losses = []
    for ids in batches:
        inputs, target = task.encode(trials, ids.numpy())
        optimizer.zero_grad()
        logits, activity = model(inputs, noisy=True)
        loss = objective(model, task, logits, target, activity)
        loss.backward()
        for layer in (model.input2h, model.h2h, model.h2output):
            layer.weight.grad.mul_(layer.mask)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        model.project_dale()
        losses.append(loss.item())
    return np.mean(losses)


def selection_key(scores, validation, epoch):
    """Rank eligible checkpoints first.

    Break ties by higher whole-trial accuracy, higher response accuracy,
    lower response loss and then earlier epoch.
    """
    whole = scores.whole
    match = validation.changes == 0
    gap = abs(whole[match].mean() - whole[~match].mean())
    eligible = whole.mean() >= .8 and gap <= .1 + 1e-12
    return (not eligible, -whole.mean(), -scores.response.mean(),
            scores.response_ce.mean(dtype=np.float64), epoch)


def train(ioi, seed, epochs):
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed + 913)
    task = Task(ioi, seed)
    validation = Task(ioi, seed=263030).draw(256)
    model = C6()
    model.initialize(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=SCHEDULE[1])

    folder = Path(__file__).resolve().parent / 'runs'
    folder.mkdir(exist_ok=True)
    checkpoint = folder / f'IOI{ioi}_seed{seed}.pth'
    best = None
    with checkpoint.with_suffix('.csv').open('w', newline='', encoding='utf-8') as stream:
        log = csv.writer(stream)
        log.writerow(['epoch', 'lr', 'loss', 'validation_waiting', 'validation_response', 'validation_whole'])
        for epoch in range(1, epochs + 1):
            if epoch in SCHEDULE:
                optimizer.param_groups[0]['lr'] = SCHEDULE[epoch]
            lr = optimizer.param_groups[0]['lr']
            loss = train_epoch(model, task, optimizer, shuffle)

            if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
                scores = evaluate(model, task, validation)
                key = selection_key(scores, validation, epoch)
                if best is None or key < best:
                    best = key
                    torch.save(dict(ioi_ms=ioi, epoch=epoch, model_state_dict=model.state_dict()), checkpoint)
                log.writerow([epoch, lr, loss, scores.waiting.mean(), scores.response.mean(), scores.whole.mean()])
                print(f'Epoch {epoch}   loss {loss:.5f}   validation whole {scores.whole.mean():.2%}')
            else:
                log.writerow([epoch, lr, loss, '', '', ''])
    print(f'Selected epoch {best[-1]}   {checkpoint}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ioi', type=int, choices=IOIS, default=400, help='Sample IOI in ms')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=2, help='Short demonstration by default')
    args = parser.parse_args()
    if not 1 <= args.epochs <= 15000:
        parser.error('Choose 1 to 15000 epochs')
    if not 0 <= args.seed < 2**32 or args.seed == 263030:
        parser.error('Use an unsigned 32-bit seed distinct from the validation seed')
    torch.set_num_threads(2)
    train(args.ioi, args.seed, args.epochs)
