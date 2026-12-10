"""Stage 2 (B-MoE semantic branch): frozen video-encoder features of masked body regions.

For every usable cycle in the CSV, and for each of `--variants` window placements:
  1. place `--num-windows` windows of `--window-len` frames evenly across the cycle
     (variant 0 exactly evenly; the others jittered, plan B5/B6);
  2. for each stream (the whole swimmer + each region of --regions), take the union box
     of that region's Sapiens mask over the window (plan B4), crop the head-up frames to
     a square around it, and blank every pixel outside the region (B-MoE masking);
  3. run the frozen encoder once per window -> one feature vector.

Writes <output-dir>/c{id:04d}.npz with
    feat    (variants, streams, num_windows, D) float16
    valid   (variants, streams, num_windows)    region present in >= --min-region-frac of the window
    streams (streams,)                          stream names, 'whole' first
    side    ()                                  the video's CSV side (lside/rside)

The CSV 'side' column says which arm the labels describe (lside: left, rside: right).
With --regions 5reg the arm streams are 'labelled_arm' (that arm) and 'other_arm'.

The encoder is not bundled. Pass either
    --encoder torchscript:/path/encoder.pt  a TorchScript module mapping (B, 3, T, H, W) float clips
                                            normalised with --mean/--std to (B, D) or (B, N, D)
    --encoder module:/path/my_encoder.py    a file defining load_encoder(device) that returns such a
                                            callable; it may also define INPUT_SIZE, NUM_FRAMES, MEAN, STD
B-MoE uses VideoMAE-V2 pretrained on Kinetics (1408-d features).

Example:
    python tools/extract_region_features.py --cycles-csv data/swimming/metadata/cycles.csv \
        --video-dir data/swimming/videos --seg-dir data/swimming/seg \
        --output-dir data/swimming/region_feats_5reg --encoder module:tools/my_videomae.py \
        --single-variant-swimmers S07 S11 S03 S09
"""
import argparse
import csv
import glob
import importlib.util
import os
import os.path as osp
from collections import defaultdict

import cv2
import numpy as np
import torch

from seg_utils import REGION_SETS, class_lut, cycle_frame_range, region_classes, rotate_frame


def parse_args():
    parser = argparse.ArgumentParser(description='Frozen video-encoder features of masked Sapiens regions')
    parser.add_argument('--cycles-csv', required=True)
    parser.add_argument('--video-dir', required=True, help='folder with <video>.<ext> files')
    parser.add_argument('--seg-dir', required=True, help='folder with extract_swimming_seg.py npz files')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--encoder', required=True, help='torchscript:<file> or module:<file.py>')
    parser.add_argument('--regions', choices=sorted(REGION_SETS), default='5reg',
                        help='5reg = head, torso, labelled arm, other arm, legs; 4reg = B-MoE grouping')
    parser.add_argument('--id-column', default='cycle_num', help='cycle_num (direct) or phase_num (phase)')
    parser.add_argument('--variants', type=int, default=5, help='window placements per training cycle')
    parser.add_argument('--single-variant-swimmers', nargs='*', default=[],
                        help='val/test swimmers: only variant 0 is computed for them')
    parser.add_argument('--num-windows', type=int, default=8)
    parser.add_argument('--window-len', type=int, default=None, help='frames per window; default: encoder\'s')
    parser.add_argument('--input-size', type=int, default=None, help='square crop side; default: encoder\'s')
    parser.add_argument('--mean', type=float, nargs=3, default=None, help='RGB mean on 0-1 pixels')
    parser.add_argument('--std', type=float, nargs=3, default=None, help='RGB std on 0-1 pixels')
    parser.add_argument('--appearance', choices=['rgb', 'silhouette'], default='rgb',
                        help='silhouette = mask only, no RGB (identity-shortcut ablation)')
    parser.add_argument('--fps', type=float, default=30.0)
    parser.add_argument('--min-area', type=int, default=50, help='min region pixels in a label map')
    parser.add_argument('--min-region-frac', type=float, default=0.3,
                        help='a window is valid if the region is found in at least this share of its frames')
    parser.add_argument('--box-pad', type=float, default=0.1, help='pad the square crop by this fraction')
    parser.add_argument('--batch-size', type=int, default=16, help='clips per encoder call')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--overwrite', action='store_true')
    return parser.parse_args()


def load_encoder(spec, device):
    """Returns (callable, defaults dict)."""
    kind, _, path = spec.partition(':')
    defaults = dict(INPUT_SIZE=224, NUM_FRAMES=16, MEAN=(0.485, 0.456, 0.406), STD=(0.229, 0.224, 0.225))
    if kind == 'torchscript':
        model = torch.jit.load(path, map_location=device).eval()
        return model, defaults
    if kind == 'module':
        mod_spec = importlib.util.spec_from_file_location('user_encoder', path)
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        for key in defaults:
            defaults[key] = getattr(mod, key, defaults[key])
        return mod.load_encoder(device), defaults
    raise ValueError(f'--encoder must start with torchscript: or module:, got {spec}')


class Encoder:
    def __init__(self, args):
        self.model, defaults = load_encoder(args.encoder, args.device)
        self.device = args.device
        self.size = args.input_size or defaults['INPUT_SIZE']
        self.num_frames = args.window_len or defaults['NUM_FRAMES']
        mean = args.mean or defaults['MEAN']
        std = args.std or defaults['STD']
        self.mean = torch.tensor(mean, device=self.device).view(1, 3, 1, 1, 1)
        self.std = torch.tensor(std, device=self.device).view(1, 3, 1, 1, 1)
        # Feature size, so cycles without any valid region still get zeros of the right shape.
        self.dim = self([np.zeros((self.num_frames, self.size, self.size, 3), np.uint8)]).shape[1]

    @torch.no_grad()
    def __call__(self, clips):
        """clips: list of (T, S, S, 3) uint8 BGR -> (B, D) float32 numpy."""
        x = torch.from_numpy(np.stack(clips)).to(self.device)[..., [2, 1, 0]]
        x = x.permute(0, 4, 1, 2, 3).float().div(255)
        out = self.model((x - self.mean) / self.std)
        if isinstance(out, (tuple, list)):
            out = out[0]
        if out.dim() == 3:   # token sequence -> mean over tokens
            out = out.mean(dim=1)
        return out.float().cpu().numpy()


def window_frames(start, end, num_windows, window_len, rng=None):
    """num_windows lists of window_len frame indices, clipped to [start, end)."""
    length = end - start
    centres = start + (np.arange(num_windows) + 0.5) * length / num_windows
    if rng is not None:
        spacing = length / num_windows
        centres = centres + rng.uniform(-spacing / 2, spacing / 2, num_windows)
    offsets = np.arange(window_len) - window_len // 2
    return [np.clip(np.round(c + offsets).astype(int), start, end - 1) for c in centres]


def region_box(frames, seg, map_index, lut, min_area, min_frac, pad):
    """Square union box (x1, y1, side) of a region over a window, in rotated full-res pixels."""
    boxes, found = [], 0
    mh, mw = seg['map_hw']
    for f in frames:
        k = map_index.get(int(f))
        if k is None:
            continue
        vs, us = np.nonzero(lut[seg['label_map'][k]])
        if len(us) < min_area:
            continue
        found += 1
        x1, y1, x2, y2 = seg['crop_box'][f]
        sx, sy = (x2 - x1) / mw, (y2 - y1) / mh
        boxes.append((x1 + us.min() * sx, y1 + vs.min() * sy, x1 + (us.max() + 1) * sx, y1 + (vs.max() + 1) * sy))
    if found < min_frac * len(frames):
        return None
    b = np.array(boxes)
    x1, y1, x2, y2 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    side = max(x2 - x1, y2 - y1) * (1 + pad)
    return (x1 + x2) / 2 - side / 2, (y1 + y2) / 2 - side / 2, side


def masked_clip(frames, rotated, seg, map_index, lut, box, size, appearance):
    """Crop every frame of the window to `box`, keep only the region's pixels."""
    bx, by, side = box
    k = size / side
    to_crop = np.array([[k, 0, -k * bx], [0, k, -k * by]], dtype=np.float32)
    mh, mw = seg['map_hw']
    clip = np.zeros((len(frames), size, size, 3), np.uint8)
    for t, f in enumerate(frames):
        m = map_index.get(int(f))
        if m is None:
            continue   # no swimmer tracked in this frame: stays blank
        x1, y1, x2, y2 = seg['crop_box'][f]
        # label-map pixel -> rotated full-res -> square crop
        map_to_crop = np.array([[k * (x2 - x1) / mw, 0, k * (x1 - bx)],
                                [0, k * (y2 - y1) / mh, k * (y1 - by)]], dtype=np.float32)
        labels = cv2.warpAffine(seg['label_map'][m], map_to_crop, (size, size),
                                flags=cv2.INTER_NEAREST, borderValue=0)
        mask = lut[labels]
        if appearance == 'silhouette':
            clip[t][mask] = 255
        else:
            img = cv2.warpAffine(rotated[int(f)], to_crop, (size, size), flags=cv2.INTER_LINEAR, borderValue=0)
            clip[t][mask] = img[mask]
    return clip


def load_seg(path):
    with np.load(path) as z:
        if 'label_map' not in z:
            raise ValueError(f'{path} has no label maps; re-run extract_swimming_seg.py without --no-maps')
        seg = {k: z[k] for k in ('label_map', 'crop_box', 'map_frames', 'map_hw', 'rotation')}
    seg['map_hw'] = tuple(int(v) for v in seg['map_hw'])
    seg['rotation'] = str(seg['rotation'])
    return seg


def read_cycles(csv_path, id_column):
    by_video = defaultdict(list)
    with open(csv_path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row.get('usable', '1').strip() != '1':
                continue
            by_video[row['video'].strip()].append(row)
    for rows in by_video.values():
        rows.sort(key=lambda r: float(r['start']))
    return by_video


def find_video(video_dir, video_id):
    matches = sorted(glob.glob(osp.join(video_dir, video_id + '.*')))
    if not matches:
        raise FileNotFoundError(f'no video for {video_id} in {video_dir}')
    return matches[0]


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    streams = list(REGION_SETS[args.regions])
    single_variant = set(args.single_variant_swimmers)
    encoder = Encoder(args)

    for video_id, rows in read_cycles(args.cycles_csv, args.id_column).items():
        todo = []
        for row in rows:
            out_path = osp.join(args.output_dir, f'c{int(row[args.id_column]):04d}.npz')
            if args.overwrite or not osp.exists(out_path):
                todo.append((row, out_path))
        if not todo:
            continue
        sides = {row.get('side', '').strip() for row in rows}
        if len(sides) != 1:
            raise ValueError(f'{video_id}: cycles disagree on the side column: {sorted(sides)}')
        side = sides.pop()
        regions = region_classes(args.regions, side)   # raises unless lside / rside
        luts = [class_lut(regions[s]) for s in streams]
        seg = load_seg(osp.join(args.seg_dir, f'{video_id}.npz'))
        map_index = {int(f): i for i, f in enumerate(seg['map_frames'])}
        total = len(seg['crop_box'])
        ranges = [cycle_frame_range(row, args.fps, total) for row, _ in todo]
        print(f'{video_id} ({side}): {len(todo)} cycles')

        cap = cv2.VideoCapture(find_video(args.video_dir, video_id))
        rotated, pending, idx = {}, list(range(len(todo))), 0
        while pending:
            flag, frame = cap.read()
            if not flag:
                raise ValueError(f'{video_id} ended at frame {idx} before its last cycle')
            if any(ranges[i][0] <= idx < ranges[i][1] for i in pending):
                rotated[idx] = rotate_frame(frame, seg['rotation'])
            idx += 1
            done = [i for i in pending if ranges[i][1] <= idx]
            for i in done:
                row, out_path = todo[i]
                start, end = ranges[i]
                n_var = 1 if row['swimmer'].strip() in single_variant else args.variants
                feat = np.zeros((n_var, len(streams), args.num_windows, encoder.dim), np.float16)
                valid = np.zeros((n_var, len(streams), args.num_windows), dtype=bool)
                clips, slots = [], []

                def encode():   # in batches, so a cycle's clips are never all in memory
                    for (v, s, w), vec in zip(slots, encoder(clips)):
                        feat[v, s, w] = vec
                    clips.clear()
                    slots.clear()

                for v in range(n_var):
                    rng = None if v == 0 else np.random.default_rng(
                        [args.seed, int(row[args.id_column]), v])
                    for w, frames in enumerate(window_frames(start, end, args.num_windows,
                                                             encoder.num_frames, rng)):
                        for s, lut in enumerate(luts):
                            box = region_box(frames, seg, map_index, lut, args.min_area,
                                             args.min_region_frac, args.box_pad)
                            if box is None:
                                continue
                            valid[v, s, w] = True
                            clips.append(masked_clip(frames, rotated, seg, map_index, lut, box,
                                                     encoder.size, args.appearance))
                            slots.append((v, s, w))
                            if len(clips) == args.batch_size:
                                encode()
                if clips:
                    encode()
                np.savez(out_path, feat=feat, valid=valid, streams=np.array(streams),
                         video=np.array(video_id), side=np.array(side), start_frame=start,
                         end_frame=end)
                print(f'  {osp.basename(out_path)}: frames {start}-{end}, valid windows per stream '
                      + ', '.join(f'{s}={valid[0, i].sum()}' for i, s in enumerate(streams)))
                pending.remove(i)
            keep_from = min((ranges[i][0] for i in pending), default=idx)
            for f in [f for f in rotated if f < keep_from]:
                del rotated[f]
        cap.release()


if __name__ == '__main__':
    main()
