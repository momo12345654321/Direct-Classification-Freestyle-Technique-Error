"""Pipeline steps for the labelled-side mirroring and the Sapiens arm-part nodes."""
import numpy as np

from ..builder import PIPELINES

# COCO-17 left/right joint pairs: eyes, ears, shoulders, elbows, wrists, hips, knees, ankles.
COCO_LR_PAIRS = ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16))
# part_feat order written by tools/extract_swimming_seg.py (seg_utils.ARM_PART_NAMES):
# l_upper_arm, l_forearm, r_upper_arm, r_forearm.
# Per side: the parts in node order labelled upper, labelled fore, other upper, other fore.
PART_ORDER = {'lside': (0, 1, 2, 3), 'rside': (2, 3, 0, 1)}


def _check_view(view):
    if view not in PART_ORDER:
        raise ValueError(f"view must be 'lside' or 'rside', got {view!r}")


@PIPELINES.register_module()
class MirrorToLabelledSide:
    """Put the labelled arm in the left-joint slots.

    The CSV labels describe the arm on the recorded side (lside: left arm, rside:
    right arm). For rside cycles the left and right joints are swapped, so the
    network always finds the labelled arm at joints 5/7/9. Only the joint order
    changes: positions are not flipped. Goes first in the pipeline, before
    PreNormalize2D (it needs keypoint_score as its own key).
    """

    def __init__(self, view_key='view'):
        self.view_key = view_key

    def __call__(self, results):
        view = results[self.view_key]
        _check_view(view)
        if view == 'rside':
            order = np.arange(17)
            for a, b in COCO_LR_PAIRS:
                order[a], order[b] = b, a
            for key in ('keypoint', 'keypoint_score'):
                results[key] = results[key][:, :, order]
        return results


@PIPELINES.register_module()
class MergePartNodes:
    """Append the 4 arm parts as graph nodes 17-20, with 8 channels per node.

    Goes after GenSkeFeat (keypoint (M, T, 17, 3): x, y, score, already
    normalised by PreNormalize2D) and before UniformSample, so the part nodes are
    sampled on the same frames as the joints. Output keypoint is (M, T, 21, 8):

        joints 0-16: [x, y, score, 0, 0, 0, 0, 0]
        parts 17-20: [cx, cy, conf, valid, area, cos2t, sin2t, elong]
                     (17 labelled upper arm, 18 labelled forearm,
                      19 other upper arm, 20 other forearm)

    Position and confidence share channels 0-2 for both kinds of node. cx, cy are
    normalised exactly as PreNormalize2D 'fix' mode does for the keypoints; a part
    with no pixels in a frame gets all zeros.
    """

    def __init__(self, view_key='view', img_shape=(1080, 1920)):
        self.view_key = view_key
        self.img_shape = img_shape   # same fallback as PreNormalize2D

    def __call__(self, results):
        view = results[self.view_key]
        _check_view(view)
        joints = results['keypoint']
        assert joints.shape[2:] == (17, 3), f'expected (M, T, 17, 3) joints, got {joints.shape}'
        pf = results.pop('part_feat')[:, PART_ORDER[view]].astype(np.float32)   # (T, 4, 8)
        valid, area, cx, cy, cos2t, sin2t, elong, conf = np.moveaxis(pf, -1, 0)
        h, w = results.get('img_shape', self.img_shape)
        parts = np.stack([(cx - w / 2) / (w / 2), (cy - h / 2) / (h / 2), conf, valid, area,
                          cos2t, sin2t, elong], axis=-1)
        parts[area <= 0] = 0
        M, T = joints.shape[:2]
        assert pf.shape[0] == T, f'part_feat has {pf.shape[0]} frames, keypoints {T}'
        out = np.zeros((M, T, 21, 8), np.float32)
        out[:, :, :17, :3] = joints
        out[:, :, 17:] = parts[None]
        results['keypoint'] = out
        return results
