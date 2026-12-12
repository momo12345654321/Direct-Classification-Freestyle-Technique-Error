"""Average the validation results of several seeds per run.

Each work_dir is one seed. Its best epoch is the one with the highest val
mean_class_accuracy (the epoch save_best keeps); that epoch's metrics are taken.

Example:
    python tools/summarize_seeds.py \
        --run P0-mirror work_dirs/mirror_s0 work_dirs/mirror_s1 work_dirs/mirror_s2 \
        --run P1 work_dirs/parts_s0 work_dirs/parts_s1 work_dirs/parts_s2
"""
import argparse
import glob
import json
import os.path as osp

import numpy as np

METRICS = ('mean_class_accuracy', 'f1_macro', 'top1_acc')


def best_val(work_dir):
    """Metrics of the best val epoch in a work_dir's *.log.json files."""
    entries = []
    for path in sorted(glob.glob(osp.join(work_dir, '*.log.json'))):
        with open(path) as f:
            for line in f:
                e = json.loads(line)
                if e.get('mode') == 'val' and 'mean_class_accuracy' in e:
                    entries.append(e)
    if not entries:
        raise FileNotFoundError(f'no val results in {work_dir}/*.log.json (was --validate used?)')
    return max(entries, key=lambda e: e['mean_class_accuracy'])


def main():
    parser = argparse.ArgumentParser(description='Average best val metrics over seeds')
    parser.add_argument('--run', nargs='+', action='append', required=True, metavar=('NAME', 'WORK_DIR'),
                        help='a run name followed by one work_dir per seed; repeat for each run')
    args = parser.parse_args()

    print(f"{'run':12s} {'seed dir':40s} {'epoch':>5s} " + ' '.join(f'{m:>20s}' for m in METRICS))
    for name, *dirs in args.run:
        best = [best_val(d) for d in dirs]
        for d, e in zip(dirs, best):
            print(f'{name:12s} {d:40s} {e["epoch"]:5d} ' +
                  ' '.join(f'{e.get(m, float("nan")):20.4f}' for m in METRICS))
        cells = []
        for m in METRICS:
            v = np.array([e.get(m, np.nan) for e in best], dtype=float)
            std = v.std(ddof=1) if len(v) > 1 else 0.0
            cells.append(f'{v.mean():.4f} +/- {std:.4f}'.rjust(20))
        print(f'{name:12s} {"mean +/- std over " + str(len(dirs)) + " seeds":40s} {"":5s} ' + ' '.join(cells))
        print()


if __name__ == '__main__':
    main()
