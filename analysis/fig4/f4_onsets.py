"""Generate stimulus onsets from local random streams seeded once per generator."""

import numpy as np


class OnsetGenerator:
    def __init__(self, rng, test_variations, **params):
        if not params["freeze_test_rhythmicity"]:
            raise ValueError("Replay requires fixed Test timing.")
        self.rng = rng
        self.stimulus_num = params["stimulus_num"]
        dt = params["time_step"]
        self.stimulus_duration_steps = params["stimulus_duration"] // dt
        self.inter_onset_interval_steps = params["inter_onset_interval"] // dt
        self.arrhythmic_max_deviation_steps = int(self.inter_onset_interval_steps * params["arrhythmic_ratio"] / 2)
        self.semirhythmic_max_deviation_steps = int(self.inter_onset_interval_steps * params["semirhythmic_ratio"] / 2)
        self.test_variations = np.asarray(test_variations, dtype=np.int64)
        self.verify()

    def verify(self):
        a = self.arrhythmic_max_deviation_steps
        s = self.semirhythmic_max_deviation_steps
        # The rejection sampler must be able to reach the semirhythmic boundary.
        if self.stimulus_num != 6 or not 1 <= s <= a:
            raise ValueError("Expected six items with a valid jitter hierarchy.")
        if self.inter_onset_interval_steps - 2 * a < self.stimulus_duration_steps:
            raise ValueError("Onset jitter would allow overlapping stimuli.")
        if self.test_variations.shape != (4,) or not 0 < np.max(np.abs(self.test_variations)) <= s:
            raise ValueError("Expected four interior Test offsets with nonzero semirhythmic jitter.")

    def generate_onsets(self, sample_rhythmicity):
        sample_onsets = np.arange(self.stimulus_num) * self.inter_onset_interval_steps
        test_onsets = sample_onsets.copy()
        test_onsets[1:-1] += self.test_variations
        if sample_rhythmicity == "arrhythmic":
            while True:
                values = self.rng.integers(
                    -self.arrhythmic_max_deviation_steps,
                    self.arrhythmic_max_deviation_steps + 1,
                    size=self.stimulus_num - 2,
                )
                # Include the semirhythmic boundary.
                if np.any(np.abs(values) >= self.semirhythmic_max_deviation_steps):
                    break
            sample_onsets[1:-1] += values
        elif sample_rhythmicity != "rhythmic":
            raise ValueError(f"Unsupported Sample timing: {sample_rhythmicity}")
        return sample_onsets, test_onsets
