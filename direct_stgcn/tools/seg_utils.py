"""Helpers for the Sapiens arm-part features (numpy only, so the dataset builder
can import this without torch).

Three coordinate systems appear here:
    pose grid - the unrotated frame shrunk to --short-side (keypoints, img_shape)
    full-res  - the unrotated original video frame (H0 x W0)
    rotated   - the full-res frame turned head-up with np.rot90, as Sapiens sees it
"""
import numpy as np

NUM_GOLIATH_CLASSES = 28   # Sapiens "Goliath" body-part classes (docs/SEG_README.md)

# The 4 arm parts, in the order stored in part_feat: name -> Goliath class index.
ARM_PARTS = {
    'l_upper_arm': 10,
    'l_forearm': 6,
    'r_upper_arm': 19,
    'r_forearm': 15,
}
ARM_PART_NAMES = tuple(ARM_PARTS)
# Per-part numbers in part_feat. cx, cy are pose-grid pixels; the pipeline
# normalises them with the sample's img_shape, exactly like the keypoints.
PART_FEAT_NAMES = ('valid', 'area', 'cx', 'cy', 'cos2t', 'sin2t', 'elong', 'conf')

# COCO joints each part runs between, for the pilot's mask-vs-keypoint angle.
PART_JOINTS = {
    'l_upper_arm': (5, 7),   # left shoulder -> left elbow
    'l_forearm': (7, 9),     # left elbow -> left wrist
    'r_upper_arm': (6, 8),
    'r_forearm': (8, 10),
}
# The same-named part on the other side (for the pilot's left/right swap check).
OPPOSITE = {'l_upper_arm': 'r_upper_arm', 'l_forearm': 'r_forearm',
            'r_upper_arm': 'l_upper_arm', 'r_forearm': 'l_forearm'}


def rotate_frame(frame, rotation):
    """Same rotation the pose script uses (np.rot90 -1 for cw, +1 for ccw)."""
    return np.ascontiguousarray(np.rot90(frame, -1 if rotation == 'cw' else 1))


def rotate(xy, rotation, h, w):
    """Map (..., 2) points from an unrotated h x w frame into the rotated frame."""
    x, y = xy[..., 0], xy[..., 1]
    if rotation == 'cw':
        return np.stack([h - 1 - y, x], axis=-1)
    return np.stack([y, w - 1 - x], axis=-1)


def unrotate(xy, rotation, h, w):
    """Map (..., 2) points from the rotated frame back to the original h x w frame."""
    x, y = xy[..., 0], xy[..., 1]
    if rotation == 'cw':
        return np.stack([y, h - 1 - x], axis=-1)
    return np.stack([w - 1 - y, x], axis=-1)


def crop_box_from_keypoints(kp, rating, rotation, pose_hw, full_hw, margin=0.25,
                            aspect=1024 / 768, thr=0.01):
    """Head-up crop box (x1, y1, x2, y2) in rotated full-res pixels, or None.

    kp (17, 2) are one frame's keypoint (x, y) in the pose grid, and rating (17,)
    their HRNet confidences. The box around the confident keypoints is grown by
    `margin` of its size on every side, then widened along one axis to the Sapiens
    input aspect (H/W)."""
    ok = rating > thr
    if ok.sum() < 2:
        return None
    h, w = pose_hw
    H0, W0 = full_hw
    pts = rotate(kp[ok] * np.array([W0 / w, H0 / h]), rotation, H0, W0)
    x1, y1 = pts.min(0)
    x2, y2 = pts.max(0)
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    x1, x2 = x1 - margin * bw, x2 + margin * bw
    y1, y2 = y1 - margin * bh, y2 + margin * bh
    bw, bh = x2 - x1, y2 - y1
    if bh / bw < aspect:  # too wide: grow height
        y1, y2 = y1 - ((bw * aspect - bh) / 2), y2 + ((bw * aspect - bh) / 2)
    else:                 # too tall: grow width
        x1, x2 = x1 - ((bh / aspect - bw) / 2), x2 + ((bh / aspect - bw) / 2)
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def map_to_pose_grid(u, v, box, map_hw, rotation, pose_hw, full_hw):
    """Label-map pixel centres (u, v) -> pose-grid (x, y) in the unrotated frame."""
    x1, y1, x2, y2 = box
    mh, mw = map_hw
    xr = x1 + (u + 0.5) * (x2 - x1) / mw
    yr = y1 + (v + 0.5) * (y2 - y1) / mh
    H0, W0 = full_hw
    h, w = pose_hw
    return unrotate(np.stack([xr, yr], -1), rotation, H0, W0) * np.array([w / W0, h / H0])


def pose_grid_to_map(xy, box, map_hw, rotation, pose_hw, full_hw):
    """Pose-grid (x, y) -> label-map (u, v); the inverse of map_to_pose_grid."""
    h, w = pose_hw
    H0, W0 = full_hw
    xr = rotate(xy * np.array([W0 / w, H0 / h]), rotation, H0, W0)
    x1, y1, x2, y2 = box
    mh, mw = map_hw
    return np.stack([(xr[..., 0] - x1) * mw / (x2 - x1) - 0.5,
                     (xr[..., 1] - y1) * mh / (y2 - y1) - 0.5], -1)


def mask_moments(xs, ys, flip_lean=False):
    """Direction of a pixel cloud in the pose grid (image y points down).

    Returns (cos 2θ, sin 2θ, elongation). θ is measured from the horizontal with
    y pointing up; doubling it removes the 180° ambiguity of an axis. `flip_lean`
    mirrors x, so the lean (sin 2θ) means the same for both swim directions."""
    dx = xs - xs.mean()
    dy = -(ys - ys.mean())
    if flip_lean:
        dx = -dx
    a, c, b = np.mean(dx * dx), np.mean(dy * dy), np.mean(dx * dy)
    two_theta = np.arctan2(2 * b, a - c)
    root = np.sqrt(((a - c) / 2) ** 2 + b ** 2)
    lam1, lam2 = (a + c) / 2 + root, (a + c) / 2 - root
    elong = 1.0 - lam2 / lam1 if lam1 > 1e-9 else 0.0
    return np.cos(two_theta), np.sin(two_theta), float(np.clip(elong, 0.0, 1.0))


def segment_two_theta(p, q, flip_lean=False):
    """2θ of the line p -> q (pose grid), in the same convention as mask_moments."""
    dx, dy = q[0] - p[0], -(q[1] - p[1])
    if flip_lean:
        dx = -dx
    return 2 * np.arctan2(dy, dx)


def axis_diff_deg(two_theta_a, two_theta_b):
    """Angle between two axes given as 2θ, in degrees (0-90)."""
    d = np.angle(np.exp(1j * (two_theta_a - two_theta_b)))
    return np.degrees(np.abs(d)) / 2


def part_descriptors(label_map, conf_map, box, rotation, pose_hw, full_hw,
                     min_area=50, min_conf=0.5):
    """part_feat (4, 8) for one segmented frame, plus each part's pose-grid pixels.

    label_map (mh, mw) uint8 Goliath labels and conf_map (mh, mw) float in [0, 1]
    are in the coordinates of the crop `box`. A part is valid when it has at least
    `min_area` label-map pixels and mean confidence >= min_conf; an invalid part
    keeps its area, centre and confidence but gets zero direction."""
    mh, mw = label_map.shape
    flip_lean = rotation == 'cw'   # cw = swimmer moves right-to-left
    part_feat = np.zeros((len(ARM_PARTS), len(PART_FEAT_NAMES)), np.float32)
    pixels = {}
    for i, (name, cls) in enumerate(ARM_PARTS.items()):
        vs, us = np.nonzero(label_map == cls)
        if len(us) == 0:
            continue
        conf = float(conf_map[vs, us].mean())
        xy = map_to_pose_grid(us.astype(np.float64), vs.astype(np.float64), box, (mh, mw),
                              rotation, pose_hw, full_hw)
        pixels[name] = xy
        cos2t, sin2t, elong = mask_moments(xy[:, 0], xy[:, 1], flip_lean)
        valid = len(us) >= min_area and conf >= min_conf
        if not valid:
            cos2t = sin2t = elong = 0.0
        cx, cy = xy.mean(0)
        part_feat[i] = (float(valid), len(us) / (mh * mw), cx, cy, cos2t, sin2t, elong, conf)
    return part_feat, pixels


def cycle_frame_range(row, fps, total_frames):
    """[start_frame, end_frame) of a CSV row, rounded exactly as the builder does."""
    start = max(0, int(round(float(row['start']) * fps)))
    end = min(total_frames, int(round(float(row['end']) * fps)))
    return start, end
