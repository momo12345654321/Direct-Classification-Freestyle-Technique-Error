# B-4reg: Stage 2 with B-MoE's original 4 regions (head, body, upper limbs, lower limbs).
# Needs features extracted with extract_region_features.py --regions 4reg; region_feat_dir points
# the pipeline at them, so the same dataset pkl is reused.
# No expert is pretrained here. For a like-for-like comparison, either run B-full with
# expert_ckpts = dict() too, or pretrain an 'upper_limbs' expert (copy
# bmoe_expert_pretrain_labelled_arm.py with these streams and stream='upper_limbs') and add it below.
_base_ = ['./stgcn_swimming_errors_bmoe_s2.py']

mirror = False   # keep equal to `mirror` in stgcn_swimming_errors_bmoe_s2.py

streams = ['whole', 'head', 'body', 'upper_limbs', 'lower_limbs']
region_feat_dir = 'data/swimming/region_feat_4reg'

# _delete_ replaces the base config's expert_ckpts instead of merging into them.
model = dict(expert_pretrained=dict(_delete_=True), fusion=dict(streams=streams))

train_pipeline = [
    dict(type='MirrorToLabelledSide', enabled=mirror),
    dict(type='PreNormalize2D'),
    dict(type='GenSkeFeat', dataset='coco', feats=['j']),
    dict(type='LoadRegionFeat', streams=streams, feat_dir=region_feat_dir),
    dict(type='UniformSample', clip_len=64),
    dict(type='PoseDecode'),
    dict(type='FormatGCNInput', num_person=1),
    dict(type='Collect', keys=['keypoint', 'region_feat', 'region_valid', 'label'], meta_keys=[]),
    dict(type='ToTensor', keys=['keypoint', 'region_feat', 'region_valid'])
]
val_pipeline = [
    dict(type='MirrorToLabelledSide', enabled=mirror),
    dict(type='PreNormalize2D'),
    dict(type='GenSkeFeat', dataset='coco', feats=['j']),
    dict(type='LoadRegionFeat', streams=streams, feat_dir=region_feat_dir),
    dict(type='UniformSample', clip_len=64, num_clips=1),
    dict(type='PoseDecode'),
    dict(type='FormatGCNInput', num_person=1),
    dict(type='Collect', keys=['keypoint', 'region_feat', 'region_valid', 'label'], meta_keys=[]),
    dict(type='ToTensor', keys=['keypoint', 'region_feat', 'region_valid'])
]
test_pipeline = [
    dict(type='MirrorToLabelledSide', enabled=mirror),
    dict(type='PreNormalize2D'),
    dict(type='GenSkeFeat', dataset='coco', feats=['j']),
    dict(type='LoadRegionFeat', streams=streams, feat_dir=region_feat_dir),
    dict(type='UniformSample', clip_len=64, num_clips=10),
    dict(type='PoseDecode'),
    dict(type='FormatGCNInput', num_person=1),
    dict(type='Collect', keys=['keypoint', 'region_feat', 'region_valid', 'label'], meta_keys=[]),
    dict(type='ToTensor', keys=['keypoint', 'region_feat', 'region_valid'])
]
data = dict(
    train=dict(pipeline=train_pipeline),
    val=dict(pipeline=val_pipeline),
    test=dict(pipeline=test_pipeline))

work_dir = './work_dirs/stgcn_swimming_errors_bmoe_s2_4reg'
