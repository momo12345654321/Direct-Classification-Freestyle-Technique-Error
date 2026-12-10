# A1-mirror: Stage 1 with rside cycles mirrored (left and right joints swapped, together
# with their 6 segmentation numbers), so the labelled arm is always in the left-joint slots.
# Compare with A1 (stgcn_swimming_errors_seg_s1.py).
_base_ = ['./stgcn_swimming_errors_seg_s1.py']

seg_zero = False

train_pipeline = [
    dict(type='MirrorToLabelledSide'),
    dict(type='PreNormalize2D'),
    dict(type='GenSkeFeat', dataset='coco', feats=['j']),
    dict(type='MergeSegJointFeat', zero=seg_zero),
    dict(type='UniformSample', clip_len=64),
    dict(type='PoseDecode'),
    dict(type='FormatGCNInput', num_person=1),
    dict(type='Collect', keys=['keypoint', 'label'], meta_keys=[]),
    dict(type='ToTensor', keys=['keypoint'])
]
val_pipeline = [
    dict(type='MirrorToLabelledSide'),
    dict(type='PreNormalize2D'),
    dict(type='GenSkeFeat', dataset='coco', feats=['j']),
    dict(type='MergeSegJointFeat', zero=seg_zero),
    dict(type='UniformSample', clip_len=64, num_clips=1),
    dict(type='PoseDecode'),
    dict(type='FormatGCNInput', num_person=1),
    dict(type='Collect', keys=['keypoint', 'label'], meta_keys=[]),
    dict(type='ToTensor', keys=['keypoint'])
]
test_pipeline = [
    dict(type='MirrorToLabelledSide'),
    dict(type='PreNormalize2D'),
    dict(type='GenSkeFeat', dataset='coco', feats=['j']),
    dict(type='MergeSegJointFeat', zero=seg_zero),
    dict(type='UniformSample', clip_len=64, num_clips=10),
    dict(type='PoseDecode'),
    dict(type='FormatGCNInput', num_person=1),
    dict(type='Collect', keys=['keypoint', 'label'], meta_keys=[]),
    dict(type='ToTensor', keys=['keypoint'])
]

data = dict(
    train=dict(dataset=dict(pipeline=train_pipeline)),
    val=dict(pipeline=val_pipeline),
    test=dict(pipeline=test_pipeline))

work_dir = './work_dirs/stgcn_swimming_errors_seg_s1_mirror'
