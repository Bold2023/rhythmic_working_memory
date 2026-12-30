"""Recompute, redraw and compare Figures 2–6 and the supplements to Figures 2, 4 and 5."""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'rebuilt'


def launch(script):
    print(f'\nRunning {script.relative_to(ROOT)}', flush=True)
    subprocess.run([sys.executable, '-B', str(script)], cwd=ROOT, check=True)


def draw(number, *, plot_only=False):
    # Both paths use the same figure script. Its location selects data/ and figs/.
    scripts = [ROOT/f'fig{number}.py']
    if number==5:
        scripts.append(ROOT/'fig5_supp.py')
    for script in scripts:
        if not plot_only:
            script = shutil.copyfile(script, OUT/script.name)
        launch(script)
    folder=(ROOT if plot_only else OUT)/'figs'
    extras={2:['fig2-sup1'],4:['fig4-sup1'],5:['fig5-sup1']}
    for stem in [f'fig{number}',*extras.get(number,[])]:
        for ext in ['pdf','png']:
            path=folder/f'{stem}.{ext}'
            if not path.is_file() or not path.stat().st_size:
                raise RuntimeError(f'No figure output: {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure', choices=['all','2','3','4','5','6'], default='all',
                        help='Figures 2, 4 and 5 include their respective supplements.')
    parser.add_argument('--strict', action='store_true', help='Return a nonzero exit status for any numerical review flag.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--plot-only', action='store_true', help='Draw the supplied data. No checkpoints required.')
    mode.add_argument('--verify-only', action='store_true', help='Redraw and compare an existing rebuilt/data directory.')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O so that all numerical checks are active.')
    for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        os.environ[name]='1'
    os.environ['MPLBACKEND']='Agg'
    numbers = list(range(2,7)) if args.figure=='all' else [int(args.figure)]
    if args.plot_only:
        for number in numbers:
            draw(number, plot_only=True)
        return
    from analysis.compare import compare
    failures=[]
    OUT.mkdir(exist_ok=True)
    for number in numbers:
        started = time.monotonic()
        if not args.verify_only:
            launch(ROOT/'analysis'/f'fig{number}'/'run.py')
        if not (OUT/'data'/f'fig{number}').is_dir():
            raise FileNotFoundError(f'No rebuilt data for Figure {number}. Run the model analysis first.')
        draw(number)
        ok=compare(ROOT, number)
        print(f'Figure {number} elapsed {time.monotonic()-started:.1f} s', flush=True)
        if not ok:
            failures.append(number)
    if failures:
        message=f'Differences outside tolerance for {failures}. See rebuilt/comparison/ for details.'
        if args.strict:
            sys.exit(message)
        print('REVIEW:',message,flush=True)


if __name__ == '__main__':
    main()
