# P1: 21-node ST-GCN with the 4 Sapiens arm-part nodes (17 labelled upper arm,
# 18 labelled forearm, 19 other upper arm, 20 other forearm). Parts have no edges
# to the joints; joints and parts are averaged separately and meet in the head.
# Starts from the NTU120 checkpoint with the middle blocks frozen.
pretrained = 'checkpoints/stgcn_ntu120_xsub_hrnet_j.pth'   # set to the file's path on RunPod
frozen_blocks = (1, 2, 3, 4, 5, 6, 7, 8)                  # trainable: data_bn, gcn[0], gcn[9], head

model = dict(
    type='RecognizerGCN',
    backbone=dict(
        type='STGCN',
        in_channels=8,
        graph_cfg=dict(layout='coco_parts', mode='stgcn_spatial'),
        pretrained=pretrained,
        frozen_blocks=frozen_blocks),
    cls_head=dict(type='GCNHeadSplit', num_classes=4, in_channels=512, split=17))

dataset_type = 'PoseDataset'
# Built by tools/build_dataset_direct.py with --seg-dir (has part_feat per cycle).
ann_file = 'data/swimming/datasets/swimming_errors_parts.pkl'
common = [
    dict(type='MirrorToLabelledSide'),
    dict(type='PreNormalize2D'),
    dict(type='GenSkeFeat', dataset='coco', feats=['j']),
    dict(type='MergePartNodes'),
]
tail = [
    dict(type='PoseDecode'),
    dict(type='FormatGCNInput', num_person=1),
    dict(type='Collect', keys=['keypoint', 'label'], meta_keys=[]),
    dict(type='ToTensor', keys=['keypoint'])
]
train_pipeline = common + [dict(type='UniformSample', clip_len=64)] + tail
val_pipeline = common + [dict(type='UniformSample', clip_len=64, num_clips=1)] + tail
test_pipeline = common + [dict(type='UniformSample', clip_len=64, num_clips=10)] + tail
data = dict(
    videos_per_gpu=16,
    workers_per_gpu=2,
    test_dataloader=dict(videos_per_gpu=1, workers_per_gpu=2),
    val_dataloader=dict(videos_per_gpu=1, workers_per_gpu=2),
    train=dict(
        type='RepeatDataset',
        times=5,
        dataset=dict(type=dataset_type, ann_file=ann_file, pipeline=train_pipeline, split='train')),
    val=dict(type=dataset_type, ann_file=ann_file, pipeline=val_pipeline, split='val'),
    test=dict(type=dataset_type, ann_file=ann_file, pipeline=test_pipeline, split='test'))

# optimizer: same as stgcn_swimming_errors.py. Change both configs together if your
# P0 run used different settings, so P1 and P0-mirror stay comparable.
optimizer = dict(type='SGD', lr=0.1, momentum=0.9, weight_decay=0.0005, nesterov=True)
optimizer_config = dict(grad_clip=None)
lr_config = dict(policy='CosineAnnealing', min_lr=0, by_epoch=False)
total_epochs = 16
checkpoint_config = dict(interval=1)
evaluation = dict(interval=1, metrics=['top_k_accuracy', 'mean_class_accuracy', 'f1_macro'],
                  save_best='mean_class_accuracy', rule='greater')
log_config = dict(interval=10, hooks=[dict(type='TextLoggerHook')])

log_level = 'INFO'
work_dir = './work_dirs/stgcn_swimming_errors_parts'   # use --work-dir for one folder per seed
load_from = None
resume_from = None
workflow = [('train', 1)]
