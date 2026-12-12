"""Sapiens body-part segmentation of the tracked swimmer's arms, one video at a time.

Runs after extract_swimming_pose_impr.py. Each frame is turned head-up (same
rotation as the pose script), cropped around the tracked swimmer, segmented by
Sapiens, and summarised into 8 numbers for each of the 4 arm parts. Writes:

    <output>.npz
        part_feat (T, 4, 8)  seg_utils.ARM_PART_NAMES x seg_utils.PART_FEAT_NAMES
                             (cx, cy in pose-grid pixels)
        processed (T,)       frame was inside a usable cycle (+/- --cycle-margin)
        has_box   (T,)       a swimmer was tracked there, so the frame was segmented
        crop_box  (T, 4)     head-up crop box in rotated full-res pixels

With --pilot it also writes, into --pilot-dir:
    <video>_overlay.mp4    arm masks + HRNet skeleton + each part's mask axis
    <video>_frames.csv     one row per segmented frame x arm part
    <video>_summary.json   per-part statistics (no pass/fail)

Example:
    python tools/extract_swimming_seg.py data/swimming/videos/v01.mp4 \
        --pose-pkl data/swimming/full_video_poses/v01.pkl --rotation cw \
        --checkpoint checkpoints/sapiens_1b_goliath_best_goliath_mIoU_7994_epoch_151_torchscript.pt2 \
        --cycles-csv data/swimming/metadata/cycles.csv \
        --output data/swimming/seg/v01.npz --pilot
"""
import argparse
import csv
import json
import os
import os.path as osp
import pickle
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from seg_utils import (ARM_PART_NAMES, ARM_PARTS, NUM_GOLIATH_CLASSES, OPPOSITE, PART_FEAT_NAMES,
                       PART_JOINTS, axis_diff_deg, crop_box_from_keypoints, cycle_frame_range,
                       part_descriptors, pose_grid_to_map, rotate_frame, segment_two_theta)

COCO_BONES = ((15, 13), (13, 11), (16, 14), (14, 12), (11, 5), (12, 6), (9, 7), (7, 5),
              (10, 8), (8, 6), (5, 0), (6, 0), (1, 0), (3, 1), (2, 0), (4, 2), (5, 6), (11, 12))
# BGR overlay colours: labelled arm in warm colours, other arm in cool colours.
# Skeleton is drawn in white with green joints; each part's mask axis in black.
ROLE_COLOURS = {('labelled', 'upper'): (0, 200, 255), ('labelled', 'fore'): (0, 0, 255),
                ('other', 'upper'): (255, 200, 0), ('other', 'fore'): (255, 0, 0)}


def parse_args():
    parser = argparse.ArgumentParser(description='Sapiens arm-part segmentation of the tracked swimmer')
    parser.add_argument('video', help='video file')
    parser.add_argument('--pose-pkl', required=True, help='output of extract_swimming_pose_impr.py for this video')
    parser.add_argument('--rotation', choices=['cw', 'ccw'], required=True,
                        help='same value used for extract_swimming_pose_impr.py')
    parser.add_argument('--checkpoint', required=True,
                        help='Sapiens seg checkpoint (lite TorchScript "_torchscript" or exported .pt2)')
    parser.add_argument('--output', required=True, help='npz to write')
    parser.add_argument('--cycles-csv', help='only segment frames inside this video\'s usable cycles '
                        '(columns video, start, end, usable, side); default: every frame')
    parser.add_argument('--fps', type=float, default=30.0, help='same fps the dataset builder uses')
    parser.add_argument('--cycle-margin', type=int, default=10, help='extra frames around each cycle')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--crop-margin', type=float, default=0.25,
                        help='grow the keypoint box by this fraction on every side')
    parser.add_argument('--input-shape', type=int, nargs=2, default=[1024, 768], help='Sapiens input H W')
    parser.add_argument('--map-shape', type=int, nargs=2, default=[512, 384],
                        help='H W the Sapiens output is resized to before measuring the parts')
    parser.add_argument('--channel-order', choices=['rgb', 'bgr'], default='rgb',
                        help='channel order fed to Sapiens. Check against lite/demo/vis_seg.py on a few '
                             'frames before a full run')
    parser.add_argument('--mean', type=float, nargs=3, default=[123.5, 116.5, 103.5],
                        help='normalisation mean from Sapiens lite/demo/vis_seg.py')
    parser.add_argument('--std', type=float, nargs=3, default=[58.5, 57.0, 57.5],
                        help='normalisation std from Sapiens lite/demo/vis_seg.py')
    parser.add_argument('--dtype', choices=['float32', 'bfloat16', 'float16'], default='float32',
                        help='only used for exported (non-TorchScript) checkpoints')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--min-area', type=int, default=50, help='min part pixels in the resized map')
    parser.add_argument('--min-conf', type=float, default=0.5, help='min mean confidence of a valid part')
    parser.add_argument('--pilot', action='store_true', help='also write the overlay video, CSV and summary')
    parser.add_argument('--pilot-dir', help='default: <output dir>/pilot')
    parser.add_argument('--kp-thr', type=float, default=0.3,
                        help='pilot: min HRNet score of both joints for the mask-vs-keypoint angle')
    parser.add_argument('--worst-n', type=int, default=20, help='pilot: frames listed per part in the summary')
    return parser.parse_args()


def read_cycles(csv_path, video_id, fps, margin, total):
    """Frames inside this video's usable cycles (+/- margin), and the video's side."""
    need = np.zeros(total, dtype=bool)
    sides = set()
    with open(csv_path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['video'].strip() != video_id or row['usable'].strip() != '1':
                continue   # the builder skips unusable cycles too
            start, end = cycle_frame_range(row, fps, total)
            need[max(0, start - margin):min(total, end + margin)] = True
            sides.add(row['side'].strip())
    if len(sides) > 1:
        raise ValueError(f'{video_id} has cycles with different side values: {sorted(sides)}')
    return need, (sides.pop() if sides else None)


def load_model(checkpoint, device, dtype):
    """Load the same way as Sapiens lite/demo/vis_seg.py."""
    if '_torchscript' in osp.basename(checkpoint):
        return torch.jit.load(checkpoint, map_location=device).eval(), torch.float32
    model = torch.export.load(checkpoint).module().to(device)
    dtype = dict(float32=torch.float32, bfloat16=torch.bfloat16, float16=torch.float16)[dtype]
    return model.to(dtype).eval(), dtype


class Segmenter:
    def __init__(self, args):
        self.model, self.dtype = load_model(args.checkpoint, args.device, args.dtype)
        self.device = args.device
        self.map_hw = tuple(args.map_shape)
        self.rgb = args.channel_order == 'rgb'
        self.mean = torch.tensor(args.mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(args.std, device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, crops):
        """crops: list of (H, W, 3) uint8 BGR -> (labels uint8, conf float32), each (B, mh, mw)."""
        x = torch.from_numpy(np.stack(crops)).to(self.device)
        if self.rgb:
            x = x[..., [2, 1, 0]]
        x = (x.permute(0, 3, 1, 2).float() - self.mean) / self.std
        logits = self.model(x.to(self.dtype))
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        assert logits.shape[1] == NUM_GOLIATH_CLASSES, \
            f'expected {NUM_GOLIATH_CLASSES} Goliath classes, model gave {logits.shape[1]}'
        logits = F.interpolate(logits.float(), size=self.map_hw, mode='bilinear', align_corners=False)
        conf, labels = logits.softmax(dim=1).max(dim=1)
        return labels.to(torch.uint8).cpu().numpy(), conf.cpu().numpy()


def part_roles(side):
    """{part name: (role, segment)}; roles follow the CSV side, else the anatomical side."""
    if side not in (None, 'lside', 'rside'):
        raise ValueError(f"side must be 'lside' or 'rside', got {side!r}")
    labelled = 'r' if side == 'rside' else 'l'
    return {name: ('labelled' if name[0] == labelled else 'other', 'upper' if 'upper' in name else 'fore')
            for name in ARM_PART_NAMES}


class Pilot:
    """Overlay video, per-frame CSV and summary JSON for one video."""

    def __init__(self, out_dir, video_id, fps, map_hw, side, kp_thr, worst_n):
        os.makedirs(out_dir, exist_ok=True)
        self.base = osp.join(out_dir, video_id)
        self.map_hw, self.kp_thr, self.worst_n, self.side = map_hw, kp_thr, worst_n, side
        self.roles = part_roles(side)
        self.writer = cv2.VideoWriter(self.base + '_overlay.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps,
                                      (map_hw[1], map_hw[0]))
        self.rows = []
        self.prev = {}   # part -> (frame, cx, cy, 2θ) of its last valid frame

    def add(self, idx, crop, labels, part_feat, kp, score, box, rotation, pose_hw, full_hw):
        mh, mw = self.map_hw
        img = cv2.resize(crop, (mw, mh))
        colour = np.zeros_like(img)
        for name, cls in ARM_PARTS.items():
            colour[labels == cls] = ROLE_COLOURS[self.roles[name]]
        body = labels > 0
        img[body] = (0.5 * img[body] + 0.5 * np.where(colour[body].any(-1, keepdims=True),
                                                      colour[body], 128)).astype(np.uint8)

        uv = pose_grid_to_map(kp.astype(np.float64), box, self.map_hw, rotation, pose_hw, full_hw)
        for a, b in COCO_BONES:
            if score[a] > self.kp_thr and score[b] > self.kp_thr:
                cv2.line(img, tuple(int(round(c)) for c in uv[a]), tuple(int(round(c)) for c in uv[b]),
                         (255, 255, 255), 1, cv2.LINE_AA)
        for j in range(17):
            if score[j] > self.kp_thr:
                cv2.circle(img, tuple(int(round(c)) for c in uv[j]), 3, (0, 255, 0), -1)

        flip_lean = rotation == 'cw'
        for i, name in enumerate(ARM_PART_NAMES):
            valid, area, cx, cy, cos2t, sin2t, elong, conf = part_feat[i].tolist()
            row = dict(frame=idx, part=name, role=self.roles[name][0],
                       **{k: round(v, 5) for k, v in zip(PART_FEAT_NAMES, part_feat[i].tolist())},
                       angle_diff_deg='', nearer_other_side='', centroid_jump_px='', angle_jump_deg='')
            if valid:
                vs, us = np.nonzero(labels == ARM_PARTS[name])
                # Mask axis in map coordinates, drawn through the mask centre.
                du, dv = us - us.mean(), vs - vs.mean()
                ang = 0.5 * np.arctan2(2 * np.mean(du * dv), np.mean(du * du) - np.mean(dv * dv))
                half = np.sqrt(len(us)) * 0.75
                p = np.array([us.mean(), vs.mean()])
                d = half * np.array([np.cos(ang), np.sin(ang)])
                cv2.line(img, tuple((p - d).astype(int)), tuple((p + d).astype(int)), (0, 0, 0), 2,
                         cv2.LINE_AA)

                two_theta = np.arctan2(sin2t, cos2t)
                ja, jb = PART_JOINTS[name]
                if score[ja] > self.kp_thr and score[jb] > self.kp_thr:
                    kp_2t = segment_two_theta(kp[ja], kp[jb], flip_lean)
                    row['angle_diff_deg'] = round(float(axis_diff_deg(two_theta, kp_2t)), 2)
                oa, ob = PART_JOINTS[OPPOSITE[name]]
                if min(score[ja], score[jb], score[oa], score[ob]) > self.kp_thr:
                    own = np.linalg.norm([cx, cy] - (kp[ja] + kp[jb]) / 2)
                    opp = np.linalg.norm([cx, cy] - (kp[oa] + kp[ob]) / 2)
                    row['nearer_other_side'] = int(opp < own)
                if name in self.prev:
                    _, pcx, pcy, p2t = self.prev[name]
                    row['centroid_jump_px'] = round(float(np.hypot(cx - pcx, cy - pcy)), 2)
                    row['angle_jump_deg'] = round(float(axis_diff_deg(two_theta, p2t)), 2)
                self.prev[name] = (idx, cx, cy, two_theta)
            self.rows.append(row)

        cv2.putText(img, f'frame {idx}', (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        self.writer.write(img)

    def close(self):
        self.writer.release()
        fields = list(self.rows[0]) if self.rows else []
        with open(self.base + '_frames.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(self.rows)

        def stats(values):
            v = np.array([x for x in values if x != ''], dtype=float)
            return dict(n=int(len(v)), median=float(np.median(v)) if len(v) else None,
                        p90=float(np.percentile(v, 90)) if len(v) else None)

        summary = dict(side=self.side, frames_segmented=len({r['frame'] for r in self.rows}),
                       kp_thr=self.kp_thr, parts={})
        for name in ARM_PART_NAMES:
            rows = [r for r in self.rows if r['part'] == name]
            swaps = [r['nearer_other_side'] for r in rows if r['nearer_other_side'] != '']
            ranked = sorted((r for r in rows if r['angle_diff_deg'] != ''),
                            key=lambda r: -r['angle_diff_deg'])[:self.worst_n]
            summary['parts'][name] = dict(
                role=self.roles[name][0],
                present_frac=float(np.mean([r['valid'] for r in rows])) if rows else None,
                mean_conf_when_present=stats([r['conf'] for r in rows if r['valid']])['median'],
                angle_diff_deg=stats(r['angle_diff_deg'] for r in rows),
                nearer_other_side_frac=float(np.mean(swaps)) if swaps else None,
                centroid_jump_px=stats(r['centroid_jump_px'] for r in rows),
                angle_jump_deg=stats(r['angle_jump_deg'] for r in rows),
                worst_angle_frames=[dict(frame=r['frame'], angle_diff_deg=r['angle_diff_deg']) for r in ranked])
        with open(self.base + '_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        return summary


def main():
    args = parse_args()
    with open(args.pose_pkl, 'rb') as f:
        pose = pickle.load(f)
    kp_all = pose['keypoint'][0].astype(np.float32)          # (T, 17, 2), pose grid
    score_all = pose['keypoint_score'][0].astype(np.float32)  # (T, 17)
    pose_hw = tuple(pose['img_shape'])
    total = kp_all.shape[0]
    video_id = osp.splitext(osp.basename(args.video))[0]

    need, side = (read_cycles(args.cycles_csv, video_id, args.fps, args.cycle_margin, total)
                  if args.cycles_csv else (np.ones(total, dtype=bool), None))
    in_h, in_w = args.input_shape
    map_hw = tuple(args.map_shape)

    part_feat = np.zeros((total, len(ARM_PART_NAMES), len(PART_FEAT_NAMES)), np.float32)
    crop_box = np.zeros((total, 4), np.float32)
    has_box = np.zeros(total, dtype=bool)

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or args.fps
    pilot = Pilot(args.pilot_dir or osp.join(osp.dirname(args.output) or '.', 'pilot'), video_id, fps,
                  map_hw, side, args.kp_thr, args.worst_n) if args.pilot else None
    segmenter = Segmenter(args)
    full_hw = None
    queue = []

    def flush():
        labels, conf = segmenter([c for _, c in queue])
        for (idx, crop), lab, cf in zip(queue, labels, conf):
            part_feat[idx], _ = part_descriptors(lab, cf, crop_box[idx], args.rotation, pose_hw, full_hw,
                                                 args.min_area, args.min_conf)
            if pilot:
                pilot.add(idx, crop, lab, part_feat[idx], kp_all[idx], score_all[idx], crop_box[idx],
                          args.rotation, pose_hw, full_hw)
        queue.clear()

    tic = time.time()
    idx = 0
    while True:
        flag, frame = cap.read()
        if not flag:
            break
        if idx >= total:
            raise ValueError(f'{args.video} has more frames than {args.pose_pkl} ({total})')
        if full_hw is None:
            full_hw = frame.shape[:2]
        if need[idx]:
            box = crop_box_from_keypoints(kp_all[idx], score_all[idx], args.rotation, pose_hw, full_hw,
                                          args.crop_margin, in_h / in_w)
            if box is not None:
                x1, y1, x2, y2 = box
                s = in_w / (x2 - x1)
                M = np.array([[s, 0, -s * x1], [0, s, -s * y1]], dtype=np.float32)
                crop = cv2.warpAffine(rotate_frame(frame, args.rotation), M, (in_w, in_h),
                                      flags=cv2.INTER_LINEAR, borderValue=0)
                crop_box[idx], has_box[idx] = box, True
                queue.append((idx, crop))
                if len(queue) == args.batch_size:
                    flush()
        idx += 1
    cap.release()
    if queue:
        flush()
    if idx != total:
        raise ValueError(f'{args.video} has {idx} frames but {args.pose_pkl} has {total}; '
                         'they must come from the same video')

    os.makedirs(osp.dirname(args.output) or '.', exist_ok=True)
    np.savez_compressed(
        args.output, part_feat=part_feat, processed=need, has_box=has_box, crop_box=crop_box,
        rotation=np.array(args.rotation), pose_hw=np.array(pose_hw), full_hw=np.array(full_hw),
        map_hw=np.array(map_hw), part_names=np.array(ARM_PART_NAMES),
        part_feat_names=np.array(PART_FEAT_NAMES), checkpoint=np.array(osp.basename(args.checkpoint)),
        channel_order=np.array(args.channel_order))

    n = int(has_box.sum())
    elapsed = time.time() - tic
    print(f'Saved {args.output}: {total} frames, {int(need.sum())} in cycles, {n} segmented '
          f'({n / max(elapsed, 1e-9):.1f} frames/s incl. decoding)')
    if n:
        print('Valid fraction over segmented frames: ' + ', '.join(
            f'{name}={part_feat[has_box, i, 0].mean():.2f}' for i, name in enumerate(ARM_PART_NAMES)))
    else:
        print('No frame had a tracked swimmer inside the requested cycles.')
    if pilot:
        summary = pilot.close()
        print(f'Pilot written to {pilot.base}_overlay.mp4 / _frames.csv / _summary.json')
        for name, s in summary['parts'].items():
            print(f"  {name:12s} ({s['role']}): present {s['present_frac']}, "
                  f"angle diff median {s['angle_diff_deg']['median']} deg, "
                  f"nearer other side {s['nearer_other_side_frac']}")


if __name__ == '__main__':
    main()
