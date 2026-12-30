"""Score a saved C6 model on the six paired Figure 2 schedules."""
import argparse
import csv
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from model import C6
from task import Task, Trials


ROOT = Path(__file__).resolve().parent
PAIRED_NOISE_SEED = 263202


class Scores(NamedTuple):
    waiting: np.ndarray
    response: np.ndarray
    response_ce: np.ndarray

    @property
    def whole(self):
        return self.waiting & self.response


def load_checkpoint(path):
    """Load either a bundled C6 model or one trained with this example."""
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    return model_from_checkpoint(checkpoint)


def model_from_checkpoint(checkpoint):
    if 'params' in checkpoint:  # Inference weights from the figure package.
        p = checkpoint['params']
        ioi = p['inter_onset_interval']
        if (p['stimulus_num'] != 6 or p['delay_duration'] != 5 * ioi - 100
                or p['change_position_policy'] != 'random' or not p['allow_repeat']):
            raise ValueError('Expected a fixed-delay C6 random-change checkpoint')
    else:  # A compact checkpoint written by train.py.
        ioi = checkpoint['ioi_ms']
    model = C6()
    model.load_state_dict(checkpoint['model_state_dict'])
    return model, ioi


@torch.inference_mode()
def evaluate(model, task, trials, *, noise_seed=None, batch_size=128):
    """Score each trial without noise for validation or with seeded noise for testing."""
    model.eval()
    rng = torch.Generator().manual_seed(noise_seed) if noise_seed is not None else None
    waiting, response, ce = [], [], []
    for start in range(0, len(trials.sample), batch_size):
        ids = np.arange(start, min(start + batch_size, len(trials.sample)))
        inputs, target = task.encode(trials, ids)
        logits, _ = model(inputs, noisy=rng is not None, generator=rng)
        correct = logits.argmax(-1) == target
        waiting.append(correct[:task.response_start].all(0))
        window = task.scored_response  # Skip the first 10 ms after cue offset.
        response.append(correct[window].all(0))
        loss = cross_entropy(logits[window].flatten(0, 1), target[window].flatten(), reduction='none')
        ce.append(loss.reshape(-1, len(ids)).mean(0))
    return Scores(*(torch.cat(parts).numpy() for parts in (waiting, response, ce)))


def summary(condition, scores):
    whole = scores.whole
    return dict(condition=condition, n=len(whole), correct=whole.sum(),
                waiting=scores.waiting.mean(), response=scores.response.mean(),
                whole=whole.mean())


def paired_trials(task):
    """Load the six fixed schedules for 400 Match and 400 three-change Nonmatch trials."""
    with np.load(ROOT / 'inputs' / 'fig2.npz') as data:
        if not np.array_equal(data[f'test_onsets_{task.ioi_ms}'], task.test_onsets):
            raise ValueError('Test timing does not match the model IOI')
        sample, test = data['sample_seq'], data['test_seq']
        changes = np.count_nonzero(test != sample, axis=1)
        if (changes == 0).sum() != 400 or (changes == 3).sum() != 400:
            raise ValueError('Expected 400 Match and 400 three-change Nonmatch trials')
        schedules = data[f'sample_onsets_{task.ioi_ms}']
        if schedules.shape != (6, 800, 6) or not (schedules[-1] == task.grid).all():
            raise ValueError('Expected five jittered schedules followed by the rhythmic schedule')
        return [Trials(sample, test, onsets) for onsets in schedules]


def paired_scores(model, task, schedules):
    """Reset the CPU noise stream for each schedule so paired trials receive identical noise."""
    return [evaluate(model, task, trials, noise_seed=PAIRED_NOISE_SEED, batch_size=800)
            for trials in schedules]


def paired_test(model, task):
    scores = paired_scores(model, task, paired_trials(task))
    return [summary(f'bin_{i + 1}' if i < 5 else 'rhythmic', s) for i, s in enumerate(scores)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path, nargs='?', default=ROOT / 'models/C6_IOI400_1.pth')
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, ioi = load_checkpoint(args.checkpoint)
    task = Task(ioi, seed=0)  # Only encode the fixed trials loaded from disk.
    print(f'{args.checkpoint.name}   IOI {ioi} ms')
    rows = paired_test(model, task)
    gain = rows[-1]['whole'] - np.mean([row['whole'] for row in rows[:-1]])
    print(f'Rhythmic gain = {100 * gain:.3f} percentage points')

    print('Condition                 Correct/N   Waiting  Response    Whole')
    for row in rows:
        print('{condition:23} {correct:4}/{n:<5} {waiting:8.2%} {response:9.2%} {whole:8.2%}'.format(**row))
    path = ROOT / 'runs' / f'{args.checkpoint.stem}_paired.csv'
    path.parent.mkdir(exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(path)


if __name__ == '__main__':
    main()
