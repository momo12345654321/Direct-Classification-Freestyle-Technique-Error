"""Pipeline transforms for the Sapiens segmentation inputs.

MergeSegJointFeat - Stage 1: append the 6 per-joint segmentation numbers to the
                    keypoint channels (C = 3 -> 9).
LoadRegionFeat    - Stage 2: load the precomputed B-MoE region features of a sample.
"""
import os.path as osp

import numpy as np

from ..builder import PIPELINES


@PIPELINES.register_module()
class MergeSegJointFeat:
    """Concatenate ``seg_joint_feat`` (M, T, V, K) onto ``keypoint`` (M, T, V, C).

    Put it right after ``GenSkeFeat``, while the keypoints still hold every frame of
    the cycle: ``UniformSample``/``PoseDecode``/``FormatGCNInput`` then sample and
    format the extra channels together with x, y and score.

    Args:
        zero (bool): Append zeros instead of the real numbers. This is the capacity
            control (A1-zero): same network size, no segmentation information.
    """

    def __init__(self, key='seg_joint_feat', zero=False):
        self.key = key
        self.zero = zero

    def __call__(self, results):
        seg = results.pop(self.key).astype(np.float32)
        keypoint = results['keypoint']
        if seg.shape[:3] != keypoint.shape[:3]:
            raise ValueError(f'{self.key} {seg.shape} does not match keypoint {keypoint.shape}; '
                             'rebuild the dataset with build_dataset_direct.py --seg-dir')
        if self.zero:
            seg = np.zeros_like(seg)
        results['keypoint'] = np.concatenate([keypoint.astype(np.float32), seg], axis=-1)
        return results

    def __repr__(self):
        return f'{self.__class__.__name__}(key={self.key}, zero={self.zero})'


@PIPELINES.register_module()
class LoadRegionFeat:
    """Load the frozen-encoder region features written by extract_region_features.py.

    Outputs ``region_feat`` (S, W, D) float32 and ``region_valid`` (S, W) float32 for
    the streams listed in ``streams`` (in that order). Training picks one of the
    precomputed window placements at random; testing always uses placement 0. The
    features are the same for every test clip of a sample, so the recognizer repeats
    them over clips (as cycle_r is in the CPP model).

    Args:
        streams (list[str]): Stream names to load, e.g. ['whole', 'head', 'torso',
            'left_arm', 'right_arm', 'legs']. Leaving one out drops that expert.
        path_key (str): Annotation key holding the npz path.
        feat_dir (str | None): Read the npz of the same name from this directory
            instead, e.g. features extracted with --regions 4reg or --appearance
            silhouette, without rebuilding the dataset pkl.
    """

    def __init__(self, streams, path_key='region_feat_path', feat_dir=None):
        self.streams = list(streams)
        self.path_key = path_key
        self.feat_dir = feat_dir

    def __call__(self, results):
        path = results.pop(self.path_key, None)
        if path is None:
            raise KeyError(f'{self.path_key} missing; rebuild the dataset with '
                           'build_dataset_direct.py --region-feat-dir')
        if self.feat_dir is not None:
            path = osp.join(self.feat_dir, osp.basename(path))
        with np.load(path) as z:
            names = [str(n) for n in z['streams']]
            missing = [s for s in self.streams if s not in names]
            if missing:
                raise KeyError(f'{path} has streams {names}, not {missing}')
            order = [names.index(s) for s in self.streams]
            num_variants = z['feat'].shape[0]
            v = 0 if results.get('test_mode', False) else np.random.randint(num_variants)
            results['region_feat'] = z['feat'][v][order].astype(np.float32)
            results['region_valid'] = z['valid'][v][order].astype(np.float32)
        return results

    def __repr__(self):
        return f'{self.__class__.__name__}(streams={self.streams}, feat_dir={self.feat_dir})'
