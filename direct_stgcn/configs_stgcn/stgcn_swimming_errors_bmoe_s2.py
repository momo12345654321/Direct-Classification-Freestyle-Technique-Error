# Stage 2 (B-full): B-MoE body-part experts + the frozen A0 ST-GCN as the motion stream.
#
# Before training:
#   1. Train A0 (stgcn_swimming_errors.py) and set a0_checkpoint to its best checkpoint.
#   2. extract_region_features.py --regions 5reg --output-dir data/swimming/region_feat_5reg ...
#   3. build_dataset_direct.py --region-feat-dir data/swimming/region_feat_5reg
#        --output data/swimming/datasets/swimming_errors_all_bmoe.pkl ...
#   4. Pretrain the labelled-arm expert (bmoe_expert_pretrain_labelled_arm.py) and set
#      expert_ckpts. Set expert_ckpts = dict() to train every expert from scratch instead.

# EDIT: the A0 run's best checkpoint (mmcv names it best_mean_class_accuracy_epoch_<n>.pth).
a0_checkpoint = './work_dirs/stgcn_swimming_errors/best_mean_class_accuracy_epoch_N.pth'
# True if a0_checkpoint was trained with mirroring (stgcn_swimming_errors_mirror.py): the
# ST-GCN must see the joint layout it was trained on.
mirror = False
# EDIT: the expert-pretraining run's best checkpoint.
expert_ckpts = dict(
    labelled_arm='./work_dirs/bmoe_expert_pretrain_labelled_arm/best_mean_class_accuracy_epoch_N.pth')

# Stream order of region_feat. 'whole' (the whole-swimmer crop) is the cross-attention query;
# every other stream gets an M3E expert (plan B2, B3). 'labelled_arm' is the arm the CSV side
# names (lside: left, rside: right); 'other_arm' is the other one.
streams = ['whole', 'head', 'torso', 'labelled_arm', 'other_arm', 'legs']
# M3E settings; must match bmoe_expert_pretrain_*.py so the pretrained experts load.
expert_cfg = dict(in_dim=1408, dim=256, num_heads=4, num_tokens=8, kernel_size=3, kernel_scale=3, dropout=0.1)

model = dict(
    type='RecognizerGCNBMoE',
    backbone=dict(
        type='STGCN',
        graph_cfg=dict(layout='coco', mode='stgcn_spatial')),
    backbone_pretrained=a0_checkpoint,
    freeze_backbone=True,          # False = B-finetune
    expert_pretrained=expert_ckpts,
    fusion=dict(
        streams=streams,
        global_stream='whole',
        motion_dim=256,
        te_layers=1,
        mlp_hidden=256,
        min_valid_windows=2,
        use_motion=True,           # False = B-sem (semantic stream only)
        query='global',            # 'motion' = B-stgcn-query
        **expert_cfg),
    cls_head=dict(type='GCNHead', num_classes=4, in_channels=256))

dataset_type = 'PoseDataset'
ann_file = 'data/swimming/datasets/swimming_errors_all_bmoe.pkl'
region_feat_dir = None   # e.g. 'data/swimming/region_feat_silhouette' to swap feature sets without a rebuild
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
    videos_per_gpu=10,             # B-MoE batch size
    workers_per_gpu=2,
    test_dataloader=dict(videos_per_gpu=1, workers_per_gpu=2),
    val_dataloader=dict(videos_per_gpu=1, workers_per_gpu=2),
    train=dict(type=dataset_type, ann_file=ann_file, pipeline=train_pipeline, split='train'),
    val=dict(type=dataset_type, ann_file=ann_file, pipeline=val_pipeline, split='val'),
    test=dict(type=dataset_type, ann_file=ann_file, pipeline=test_pipeline, split='test'))

# optimizer: B-MoE's settings (Sec. 4.2), but 100 epochs instead of 500 (plan B12).
optimizer = dict(type='SGD', lr=0.00125, momentum=0.9, weight_decay=1e-4)
optimizer_config = dict(grad_clip=None)
lr_config = dict(policy='step', step=[30, 60])
total_epochs = 100
checkpoint_config = dict(interval=10)
evaluation = dict(interval=1, metrics=['top_k_accuracy', 'mean_class_accuracy', 'f1_macro'],
                  save_best='mean_class_accuracy', rule='greater')
log_config = dict(interval=10, hooks=[dict(type='TextLoggerHook')])

# runtime settings
log_level = 'INFO'
work_dir = './work_dirs/stgcn_swimming_errors_bmoe_s2'

load_from = None
resume_from = None
workflow = [('train', 1)]
