"""Shared helpers for the Sapiens body-part segmentation inputs.

Used by extract_swimming_seg.py (Sapiens, per video), extract_region_features.py
(frozen video encoder, per cycle) and build_dataset_direct.py (slicing per cycle).
Only numpy is needed here, so the dataset builders can import it without torch.
"""
import numpy as np

# Sapiens "Goliath" segmentation classes, index -> name (Sapiens docs/SEG_README.md).
GOLIATH_CLASSES = (
    'Background', 'Apparel', 'Face_Neck', 'Hair', 'Left_Foot', 'Left_Hand',
    'Left_Lower_Arm', 'Left_Lower_Leg', 'Left_Shoe', 'Left_Sock', 'Left_Upper_Arm',
    'Left_Upper_Leg', 'Lower_Clothing', 'Right_Foot', 'Right_Hand', 'Right_Lower_Arm',
    'Right_Lower_Leg', 'Right_Shoe', 'Right_Sock', 'Right_Upper_Arm', 'Right_Upper_Leg',
    'Torso', 'Upper_Clothing', 'Lower_Lip', 'Upper_Lip', 'Lower_Teeth', 'Upper_Teeth',
    'Tongue')
NUM_GOLIATH_CLASSES = len(GOLIATH_CLASSES)

# Body parts used for the per-part descriptors (part_feat). Swimsuits fall into the
# clothing/apparel classes, so they are counted as torso; shoes/socks as feet.
PARTS = {
    'head': (2, 3, 23, 24, 25, 26, 27),
    'torso': (21, 22, 12, 1),
    'l_upper_arm': (10,),
    'l_forearm': (6,),
    'l_hand': (5,),
    'r_upper_arm': (19,),
    'r_forearm': (15,),
    'r_hand': (14,),
    'l_thigh': (11,),
    'l_shank': (7,),
    'l_foot': (4, 8, 9),
    'r_thigh': (20,),
    'r_shank': (16,),
    'r_foot': (13, 17, 18),
}
PART_NAMES = tuple(PARTS)
PART_FEAT_NAMES = ('valid', 'area', 'cx', 'cy', 'cos2t', 'sin2t', 'elong', 'conf')


def _union(*parts):
    return tuple(sorted({c for p in parts for c in PARTS[p]}))


ALL_BODY = tuple(range(1, NUM_GOLIATH_CLASSES))
LEFT_ARM = _union('l_upper_arm', 'l_forearm', 'l_hand')
RIGHT_ARM = _union('r_upper_arm', 'r_forearm', 'r_hand')

# The CSV 'side' column names the arm the error labels describe:
# lside -> left arm, rside -> right arm. Value: (labelled arm, other arm).
SIDES = {'lside': (LEFT_ARM, RIGHT_ARM), 'rside': (RIGHT_ARM, LEFT_ARM)}

# Streams for the B-MoE semantic branch: one global "whole swimmer" stream (the
# cross-attention query) plus one stream per expert region.
REGION_SETS = {
    # Swimming adaptation (plan B2): the two arms are separate experts, named by
    # role. Their classes depend on the video's side and are filled in by
    # region_classes().
    '5reg': {
        'whole': ALL_BODY,
        'head': _union('head'),
        'torso': _union('torso'),
        'labelled_arm': None,
        'other_arm': None,
        'legs': _union('l_thigh', 'l_shank', 'l_foot', 'r_thigh', 'r_shank', 'r_foot'),
    },
    # B-MoE's original grouping: head, body, upper limbs, lower limbs (ablation B-4reg).
    '4reg': {
        'whole': ALL_BODY,
        'head': _union('head'),
        'body': _union('torso'),
        'upper_limbs': LEFT_ARM + RIGHT_ARM,
        'lower_limbs': _union('l_thigh', 'l_shank', 'l_foot', 'r_thigh', 'r_shank', 'r_foot'),
    },
}


def region_classes(region_set, side):
    """{stream: Goliath classes} of a region set for a video recorded from `side`."""
    if side not in SIDES:
        raise ValueError(f"side must be one of {sorted(SIDES)}, got {side!r}")
    labelled, other = SIDES[side]
    fill = {'labelled_arm': labelled, 'other_arm': other}
    return {name: fill[name] if classes is None else classes
            for name, classes in REGION_SETS[region_set].items()}

# COCO-17 joint -> (own Goliath classes, opposite-side classes, limb part ending here).
JOINT_PARTS = [
    (PARTS['head'], (), None),               # 0 nose
    (PARTS['head'], (), None),               # 1 left eye
    (PARTS['head'], (), None),               # 2 right eye
    (PARTS['head'], (), None),               # 3 left ear
    (PARTS['head'], (), None),               # 4 right ear
    ((10, 21, 22, 1), (19,), None),          # 5 left shoulder
    ((19, 21, 22, 1), (10,), None),          # 6 right shoulder
    ((10, 6), (19, 15), 'l_upper_arm'),      # 7 left elbow
    ((19, 15), (10, 6), 'r_upper_arm'),      # 8 right elbow
    ((6, 5), (15, 14), 'l_forearm'),         # 9 left wrist
    ((15, 14), (6, 5), 'r_forearm'),         # 10 right wrist
    ((11, 21, 12, 1), (20,), None),          # 11 left hip
    ((20, 21, 12, 1), (11,), None),          # 12 right hip
    ((11, 7), (20, 16), 'l_thigh'),          # 13 left knee
    ((20, 16), (11, 7), 'r_thigh'),          # 14 right knee
    ((7, 4, 8, 9), (16, 13, 17, 18), 'l_shank'),   # 15 left ankle
    ((16, 13, 17, 18), (7, 4, 8, 9), 'r_shank'),   # 16 right ankle
]
JOINT_FEAT_NAMES = ('own_agree', 'opp_agree', 'seg_conf', 'cos2t', 'sin2t', 'elong')


def class_lut(classes):
    """Boolean lookup table over Goliath labels: lut[label_map] is the mask."""
    lut = np.zeros(256, dtype=bool)
    lut[list(classes)] = True
    return lut


# --------------------------------------------------------------------------- #
# Geometry between the three coordinate systems used here:
#   pose grid   - the unrotated frame shrunk to --short-side (keypoints, img_shape)
#   full-res    - the unrotated original video frame (H0 x W0)
#   rotated     - the full-res frame turned head-up with np.rot90, as Sapiens sees it
# --------------------------------------------------------------------------- #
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
    if rotation == 'cw':  # original (x, y) -> rotated (h-1-y, x)
        return np.stack([y, h - 1 - x], axis=-1)
    return np.stack([w - 1 - y, x], axis=-1)  # ccw: original (x, y) -> rotated (y, w-1-x)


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
    pts = kp[ok] * np.array([W0 / w, H0 / h])          # pose grid -> full-res
    pts = rotate(pts, rotation, H0, W0)                 # full-res -> rotated
    x1, y1 = pts.min(0)
    x2, y2 = pts.max(0)
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    x1, x2 = x1 - margin * bw, x2 + margin * bw
    y1, y2 = y1 - margin * bh, y2 + margin * bh
    bw, bh = x2 - x1, y2 - y1
    if bh / bw < aspect:  # too wide: grow height
        y1, y2 = y1 - ((bw * aspect - bh) / 2), y2 + ((bw * aspect - bh) / 2)
    else:                 # too tall: grow width
        grow = (bh / aspect - bw) / 2
        x1, x2 = x1 - grow, x2 + grow
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def map_to_pose_grid(u, v, box, map_hw, rotation, pose_hw, full_hw):
    """Label-map pixel centres (u, v) -> pose-grid (x, y) in the unrotated frame."""
    x1, y1, x2, y2 = box
    mh, mw = map_hw
    xr = x1 + (u + 0.5) * (x2 - x1) / mw
    yr = y1 + (v + 0.5) * (y2 - y1) / mh
    H0, W0 = full_hw
    xy = unrotate(np.stack([xr, yr], -1), rotation, H0, W0)
    h, w = pose_hw
    return xy * np.array([w / W0, h / H0])


def pose_grid_to_map(xy, box, map_hw, rotation, pose_hw, full_hw):
    """Pose-grid (x, y) -> label-map (u, v) (inverse of map_to_pose_grid)."""
    h, w = pose_hw
    H0, W0 = full_hw
    xr = rotate(xy * np.array([W0 / w, H0 / h]), rotation, H0, W0)
    x1, y1, x2, y2 = box
    mh, mw = map_hw
    u = (xr[..., 0] - x1) * mw / (x2 - x1) - 0.5
    v = (xr[..., 1] - y1) * mh / (y2 - y1) - 0.5
    return np.stack([u, v], -1)


# --------------------------------------------------------------------------- #
# Descriptors
# --------------------------------------------------------------------------- #
def mask_moments(xs, ys, flip_lean=False):
    """Direction of a pixel cloud in the pose grid (y pointing down in the image).

    Returns (cos 2θ, sin 2θ, elongation). θ is measured from the horizontal with
    y pointing up. Doubling the angle removes the 180° ambiguity of an axis.
    `flip_lean` mirrors x, so the lean (sin 2θ) has the same meaning for both swim
    directions."""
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


def frame_descriptors(label_map, conf_map, box, kp, score, rotation, pose_hw, full_hw,
                      min_area=50, min_conf=0.5, window_frac=0.02, kp_thr=0.01):
    """Per-part and per-joint descriptors for one segmented frame.

    label_map (mh, mw) uint8 Goliath labels and conf_map (mh, mw) float in [0, 1]
    are in the coordinates of the crop `box`. kp (17, 2) / score (17,) are the
    tracked keypoints in the pose grid.

    Returns part_feat (14, 8) with PART_FEAT_NAMES and joint_feat (17, 6) with
    JOINT_FEAT_NAMES. Centroids are normalised like PreNormalize2D 'fix' mode.
    """
    mh, mw = label_map.shape
    h, w = pose_hw
    flip_lean = rotation == 'cw'   # cw = swimmer moves right-to-left
    crop_area = mh * mw
    part_feat = np.zeros((len(PART_NAMES), len(PART_FEAT_NAMES)), np.float32)
    for i, name in enumerate(PART_NAMES):
        sel = class_lut(PARTS[name])[label_map]
        vs, us = np.nonzero(sel)
        if len(us) == 0:
            continue
        conf = float(conf_map[vs, us].mean())
        xy = map_to_pose_grid(us.astype(np.float64), vs.astype(np.float64), box, (mh, mw),
                              rotation, pose_hw, full_hw)
        cos2t, sin2t, elong = mask_moments(xy[:, 0], xy[:, 1], flip_lean)
        valid = len(us) >= min_area and conf >= min_conf
        cx = (xy[:, 0].mean() - w / 2) / (w / 2)
        cy = (xy[:, 1].mean() - h / 2) / (h / 2)
        if not valid:   # keep area/centre/conf, zero the unreliable direction
            cos2t = sin2t = elong = 0.0
        part_feat[i] = (float(valid), len(us) / crop_area, cx, cy, cos2t, sin2t, elong, conf)

    joint_feat = np.zeros((17, len(JOINT_FEAT_NAMES)), np.float32)
    uv = pose_grid_to_map(kp.astype(np.float64), box, (mh, mw), rotation, pose_hw, full_hw)
    r = max(1, int(round(window_frac * mh)))
    part_index = {n: i for i, n in enumerate(PART_NAMES)}
    for j, (own, opp, limb) in enumerate(JOINT_PARTS):
        if score[j] <= kp_thr:
            continue
        u, v = int(round(uv[j, 0])), int(round(uv[j, 1]))
        if not (0 <= u < mw and 0 <= v < mh):
            continue
        win = label_map[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1]
        cwin = conf_map[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1]
        own_agree = class_lut(own)[win].mean()
        opp_agree = class_lut(opp)[win].mean() if opp else 0.0
        limb_feat = (0.0, 0.0, 0.0)
        if limb is not None:
            pf = part_feat[part_index[limb]]
            limb_feat = (pf[4], pf[5], pf[6])   # already zero when the part is invalid
        joint_feat[j] = (own_agree, opp_agree, cwin.mean(), *limb_feat)
    return part_feat, joint_feat


def slice_seg(seg, start, end):
    """Cut one cycle out of a per-video extract_swimming_seg.py npz.

    Returns dict(seg_joint_feat (1, T, 17, 6), part_feat (T, 14, 8),
    part_valid (T, 14)) or raises if any frame in [start, end) was not segmented."""
    processed = seg['processed'][start:end]
    if not processed.all():
        missing = np.nonzero(~processed)[0][:5] + start
        raise ValueError(f'frames {missing.tolist()}... in [{start}, {end}) were not segmented; '
                         're-run extract_swimming_seg.py with this cycle in --cycles-csv')
    return dict(
        seg_joint_feat=seg['joint_seg'][None, start:end].astype(np.float16),
        part_feat=seg['part_feat'][start:end].astype(np.float16),
        part_valid=seg['part_valid'][start:end].copy(),
    )


def cycle_frame_range(row, fps, total_frames):
    """[start_frame, end_frame) for a CSV row, rounded exactly as the builders do."""
    start = max(0, int(round(float(row['start']) * fps)))
    end = min(total_frames, int(round(float(row['end']) * fps)))
    return start, end
