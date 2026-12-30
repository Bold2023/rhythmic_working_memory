"""Rebuild Figure 6 inputs from the anonymous weights and fixed stimulus banks."""
import os
import subprocess
import sys

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import torch

from common import HOME
from tables import main as summarize


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Replaying Figure 6 requires PyTorch with CUDA support.")
    # Separate workers isolate the initial compilation of the recurrent kernel.
    for script in ("accuracy.py", "decoding.py", "perturb.py", "shuffle.py"):
        subprocess.run([sys.executable, "-B", str(HOME / script)], check=True)
    summarize()
    print("Figure 6 tables ready.", flush=True)


if __name__ == "__main__":
    main()
