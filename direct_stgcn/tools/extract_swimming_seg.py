"""Sapiens body-part segmentation of the tracked swimmer, one video at a time.

Runs after extract_swimming_pose_impr.py and writes one npz per video:

    joint_seg   (T, 17, 6)  per-joint numbers for Stage 1 (seg_utils.JOINT_FEAT_NAMES)
    part_feat   (T, 14, 8)  per-part descriptors (seg_utils.PART_FEAT_NAMES)
    part_valid  (T, 14)     part found with enough area and confidence
    crop_box    (T, 4)      head-up crop box in rotated full-res pixels
    processed   (T,)        frame was inside a labelled cycle (+/- --cycle-margin)
    has_box     (T,)        a swimmer was tracked in that frame, so it was segmented
    map_frames  (N,)        frame index of each stored label map
    label_map   (N, mh, mw) uint8 Goliath labels in crop coordinates (Stage 2 needs these)
    conf_map    (N, mh, mw) uint8 Sapiens confidence x 255

Example:
    python tools/extract_swimming_seg.py data/swimming/videos/v01.mp4 \
        --pose-pkl data/swimming/full_video_poses/v01.pkl --rotation cw \
        --checkpoint $SAPIENS/seg/checkpoints/sapiens_1b/sapiens_1b_goliath_best_goliath_mIoU_7994_epoch_151_torchscript.pt2 \
        --cycles-csv data/swimming/metadata/cycles.csv \
        --output data/swimming/seg/v01.npz --save-qc 20
"""
import argparse
import csv
import os
import os.path as osp
import pickle
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from seg_utils import (JOINT_FEAT_NAMES, NUM_GOLIATH_CLASSES, PART_FEAT_NAMES, PART_NAMES,
                       crop_box_from_keypoints, cycle_frame_range, frame_descriptors,
                       rotate_frame)


def parse_args():
    parser = argparse.ArgumentParser(description='Sapiens body-part segmentation of the tracked swimmer')
    parser.add_argument('video', help='video file')
    parser.add_argument('--pose-pkl', required=True, help='output of extract_swimming_pose_impr.py for this video')
    parser.add_argument('--rotation', choices=['cw', 'ccw'], required=True,
                        help='same value used for extract_swimming_pose_impr.py')
    parser.add_argument('--checkpoint', required=True,
                        help='Sapiens seg checkpoint (lite TorchScript "_torchscript" or exported .pt2)')
    parser.add_argument('--output', required=True, help='npz to write')
    parser.add_argument('--cycles-csv', help='only segment frames inside this video\'s cycles '
                        '(columns video, start, end); default: every frame')
    parser.add_argument('--fps', type=float, default=30.0, help='same fps the dataset builders use')
    parser.add_argument('--cycle-margin', type=int, default=10, help='extra frames around each cycle')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--crop-margin', type=float, default=0.25,
                        help='grow the keypoint box by this fraction on every side')
    parser.add_argument('--input-shape', type=int, nargs=2, default=[1024, 768], help='Sapiens input H W')
    parser.add_argument('--map-shape', type=int, nargs=2, default=[512, 384],
                        help='H W of the stored label/confidence maps (crop coordinates)')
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
    parser.add_argument('--min-area', type=int, default=50, help='min part pixels in the label map')
    parser.add_argument('--min-conf', type=float, default=0.5, help='min mean confidence of a valid part')
    parser.add_argument('--window-frac', type=float, default=0.02,
                        help='half-size of the window around each joint, as a fraction of map height')
    parser.add_argument('--no-maps', action='store_true',
                        help='do not store label/confidence maps (Stage 2 then cannot run)')
    parser.add_argument('--save-qc', type=int, default=0, help='write this many overlay images')
    parser.add_argument('--qc-dir', help='default: <output dir>/qc')
    return parser.parse_args()


def needed_frames(csv_path, video_id, fps, margin, total):
    """Frames inside this video's cycles, +/- margin (plan S5)."""
    need = np.zeros(total, dtype=bool)
    with open(csv_path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['video'].strip() != video_id or row.get('usable', '1').strip() != '1':
                continue   # the builder skips unusable cycles too
            start, end = cycle_frame_range(row, fps, total)
            need[max(0, start - margin):min(total, end + margin)] = True
    return need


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


def overlay(crop, labels, map_hw):
    palette = np.random.default_rng(0).integers(0, 255, (256, 3), dtype=np.uint8)
    palette[0] = 0
    img = cv2.resize(crop, (map_hw[1], map_hw[0]))
    color = palette[labels]
    return np.where(labels[..., None] > 0, (0.5 * img + 0.5 * color).astype(np.uint8), img)


def main():
    args = parse_args()
    with open(args.pose_pkl, 'rb') as f:
        pose = pickle.load(f)
    kp_all = pose['keypoint'][0].astype(np.float32)          # (T, 17, 2), pose grid
    score_all = pose['keypoint_score'][0].astype(np.float32)  # (T, 17)
    pose_hw = tuple(pose['img_shape'])
    total = kp_all.shape[0]
    video_id = osp.splitext(osp.basename(args.video))[0]

    need = (needed_frames(args.cycles_csv, video_id, args.fps, args.cycle_margin, total)
            if args.cycles_csv else np.ones(total, dtype=bool))
    in_h, in_w = args.input_shape
    map_hw = tuple(args.map_shape)

    joint_seg = np.zeros((total, 17, len(JOINT_FEAT_NAMES)), np.float16)
    part_feat = np.zeros((total, len(PART_NAMES), len(PART_FEAT_NAMES)), np.float16)
    crop_box = np.zeros((total, 4), np.float32)
    has_box = np.zeros(total, dtype=bool)
    map_frames, label_maps, conf_maps = [], [], []

    candidates = np.nonzero(need)[0]
    qc_frames = set(candidates[np.linspace(0, len(candidates) - 1, args.save_qc).astype(int)].tolist()) \
        if args.save_qc and len(candidates) else set()
    qc_dir = args.qc_dir or osp.join(osp.dirname(args.output) or '.', 'qc')
    if qc_frames:
        os.makedirs(qc_dir, exist_ok=True)

    segmenter = Segmenter(args)
    full_hw = None
    queue = []

    def flush():
        labels, conf = segmenter([c for _, c in queue])
        for (idx, crop), lab, cf in zip(queue, labels, conf):
            pf, jf = frame_descriptors(lab, cf, crop_box[idx], kp_all[idx], score_all[idx], args.rotation,
                                       pose_hw, full_hw, args.min_area, args.min_conf, args.window_frac)
            part_feat[idx], joint_seg[idx] = pf, jf
            if not args.no_maps:
                map_frames.append(idx)
                label_maps.append(lab)
                conf_maps.append(np.round(cf * 255).astype(np.uint8))
            if idx in qc_frames:
                cv2.imwrite(osp.join(qc_dir, f'{video_id}_{idx:06d}.jpg'), overlay(crop, lab, map_hw))
        queue.clear()

    tic = time.time()
    cap = cv2.VideoCapture(args.video)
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
    out = dict(
        joint_seg=joint_seg, part_feat=part_feat, part_valid=part_feat[..., 0] > 0.5,
        crop_box=crop_box, processed=need, has_box=has_box,
        map_frames=np.array(map_frames, dtype=np.int64),
        rotation=np.array(args.rotation), pose_hw=np.array(pose_hw), full_hw=np.array(full_hw),
        map_hw=np.array(map_hw), part_names=np.array(PART_NAMES),
        part_feat_names=np.array(PART_FEAT_NAMES), joint_feat_names=np.array(JOINT_FEAT_NAMES),
        checkpoint=np.array(osp.basename(args.checkpoint)), channel_order=np.array(args.channel_order))
    if not args.no_maps:
        empty = np.zeros((0,) + map_hw, np.uint8)
        out['label_map'] = np.stack(label_maps) if label_maps else empty
        out['conf_map'] = np.stack(conf_maps) if conf_maps else empty
    np.savez_compressed(args.output, **out)

    n = int(has_box.sum())
    elapsed = time.time() - tic
    print(f'Saved {args.output}: {total} frames, {int(need.sum())} in cycles, {n} segmented '
          f'({n / max(elapsed, 1e-9):.1f} frames/s incl. decoding)')
    arms = [PART_NAMES.index(p) for p in ('l_forearm', 'r_forearm', 'l_hand', 'r_hand')]
    print('Valid fraction over segmented frames: ' + ', '.join(
        f'{PART_NAMES[i]}={out["part_valid"][has_box, i].mean():.2f}' for i in arms) if n else
        'No frame had a tracked swimmer inside the requested cycles.')


if __name__ == '__main__':
    main()
