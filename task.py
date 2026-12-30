"""Six-item delayed sequence matching (C6). All timeline indices are in 10 ms steps."""
from typing import NamedTuple

import numpy as np
import torch


IOIS = (250, 300, 350, 400, 450, 500)


class Trials(NamedTuple):
    sample: np.ndarray        # [trial, position], direction IDs 0..7
    test: np.ndarray
    sample_onsets: np.ndarray

    @property
    def changes(self):
        return np.count_nonzero(self.test != self.sample, axis=1)


class Task:
    def __init__(self, ioi_ms, seed):
        if ioi_ms not in IOIS:
            raise ValueError(f'Expected an IOI in {IOIS} ms')
        self.ioi_ms = ioi_ms
        self.ioi_steps = ioi_ms // 10
        self.grid = np.arange(6) * self.ioi_steps
        self.test_onsets = self.grid + [0, 1, 1, -1, -1, 0]

        # Fixation -> Sample -> blank delay -> Test -> Response.
        self.sample_start = 50
        self.stimulus = 10
        sequence = 5 * self.ioi_steps + self.stimulus
        self.delay_start = self.sample_start + sequence
        self.test_start = self.delay_start + (5 * self.ioi_steps - self.stimulus)
        self.response_start = self.test_start + sequence
        self.end = self.response_start + 10
        self.scored_response = slice(self.response_start + 1, self.end)

        directions = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        preferred = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        self.tuning = 4 * np.exp(2 * np.cos(directions[:, None] - preferred)) / np.exp(2)

        # Reserve the third stream for delays so a fixed delay leaves the shuffle seed unchanged.
        streams = np.random.SeedSequence(seed).spawn(4)
        self.sequence_rng, self.onset_rng, _, self.shuffle_rng = map(np.random.default_rng, streams)

    def draw(self, n):
        """Balance all four timing and match conditions. Both sequences allow adjacent repeats."""
        if n <= 0 or n % 4:
            raise ValueError('The four conditions require a positive multiple of four trials')
        rng = self.sequence_rng
        sample = np.empty((n, 6), dtype=int)
        test = np.empty_like(sample)
        onsets = np.tile(self.grid, (n, 1))
        rhythmic = np.repeat([True, False], n // 2)
        nonmatch = np.repeat([False, True] * 2, n // 4)
        limit = int(self.ioi_steps * .2)
        threshold = int(self.ioi_steps * .1)
        for i in range(n):
            sample[i] = rng.integers(8, size=6)
            test[i] = sample[i]
            if nonmatch[i]:
                count = rng.integers(1, 7)
                positions = rng.choice(6, count, replace=False)
                test[i, positions] = (sample[i, positions] + 1) % 8
            if not rhythmic[i]:
                # Only the four interior onsets vary. Keep both endpoints fixed.
                while True:
                    jitter = self.onset_rng.integers(-limit, limit + 1, size=4)
                    if np.max(np.abs(jitter)) >= threshold:
                        break
                onsets[i, 1:-1] += jitter
        order = self.shuffle_rng.permutation(n)
        return Trials(sample[order], test[order], onsets[order])

    def encode(self, trials, ids):
        """Encode 33 input channels and one class label per time step and trial."""
        drive = np.zeros((self.end, len(ids), 33), dtype=np.float32)
        drive[:self.response_start, :, -1] = 4  # waiting cue
        offset = np.arange(self.stimulus)[:, None]
        batch = np.arange(len(ids))
        for j in range(6):
            sample = self.sample_start + trials.sample_onsets[ids, j] + offset
            test = self.test_start + self.test_onsets[j] + offset
            drive[sample, batch, :-1] = self.tuning[trials.sample[ids, j]]
            drive[test, batch, :-1] = self.tuning[trials.test[ids, j]]

        target = torch.zeros((self.end, len(ids)), dtype=torch.long)  # 0 = wait
        # During Response, 1 = Match and 2 = Nonmatch.
        target[self.response_start:] = torch.from_numpy(1 + (trials.changes[ids] > 0))
        return torch.from_numpy(drive), target
