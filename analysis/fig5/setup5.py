"""Shared environment and experimental settings for the delay analysis."""
import json
import os
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = '1'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent/'fig4'))
OUTPUT = ROOT/'rebuilt/data/fig5'
WORK = ROOT/'work/fig5'
STREAMS = json.loads((HERE/'streams.json').read_text(encoding='utf8'))
assert set(STREAMS) == {p.stem for p in (ROOT/'models').glob('*.pth')}
