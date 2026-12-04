"""Per-class expert attention of a trained B-MoE model (the B-MoE Fig. 5 analogue).

For every sample of a split, reads the cross-attention weight each body-region expert
gets (averaged over heads, query tokens and test clips), then prints the mean per true
class, and per predicted class. The last column is the null token: attention that went
to no region.

    python tools/report_bmoe_attention.py configs_stgcn/stgcn_swimming_errors_bmoe_s2.py \
        -C work_dirs/stgcn_swimming_errors_bmoe_s2/best_mean_class_accuracy_epoch_N.pth --split val
"""
import argparse
import csv

import numpy as np
import torch
from mmcv import Config

from pyskl.datasets import build_dataloader, build_dataset
from pyskl.models import build_model
from pyskl.models.recognizers.recognizer_gcn_bmoe import load_prefixed

CLASS_NAMES = ['correct', 'dropped_elbow', 'straight_arm_pull', 'shortened_pull']


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('config')
    parser.add_argument('-C', '--checkpoint', required=True)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--out-csv', default=None, help='also write one row per sample')
    return parser.parse_args()


def print_table(title, groups, names):
    print(f'\n{title}')
    print(f'{"class":<20}{"n":>5}' + ''.join(f'{n:>11}' for n in names))
    for c, rows in groups.items():
        if rows:
            mean = np.mean(rows, axis=0)
            print(f'{CLASS_NAMES[c]:<20}{len(rows):>5}' + ''.join(f'{v:>11.3f}' for v in mean))


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    ds_cfg = cfg.data[args.split]
    ds_cfg.test_mode = True
    dataset = build_dataset(ds_cfg, dict(test_mode=True))
    loader = build_dataloader(dataset, videos_per_gpu=1, workers_per_gpu=cfg.data.get('workers_per_gpu', 1),
                              shuffle=False)

    model = build_model(cfg.model)
    load_prefixed(model, args.checkpoint, '')   # strict; also reads mmcv checkpoints on torch >= 2.6
    model = model.to(args.device).eval()
    names = model.fusion.expert_names + ['null']

    by_true = {c: [] for c in range(len(CLASS_NAMES))}
    by_pred = {c: [] for c in range(len(CLASS_NAMES))}
    rows = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            inputs = {k: batch[k].to(args.device) for k in ('keypoint', 'region_feat', 'region_valid')}
            attn = model.forward_attention(**inputs)[0]
            score = model(**inputs, return_loss=False)[0]
            label, pred = int(batch['label'][0]), int(np.argmax(score))
            by_true[label].append(attn)
            by_pred[pred].append(attn)
            rows.append([dataset.video_infos[i]['frame_dir'], label, pred] + attn.tolist())

    print_table(f'Mean expert attention by TRUE class ({args.split})', by_true, names)
    print_table(f'Mean expert attention by PREDICTED class ({args.split})', by_pred, names)
    if args.out_csv:
        with open(args.out_csv, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['sample', 'label', 'pred'] + names)
            writer.writerows(rows)
        print(f'\nwrote {args.out_csv}')


if __name__ == '__main__':
    main()
