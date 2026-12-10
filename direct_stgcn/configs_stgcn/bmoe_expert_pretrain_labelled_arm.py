# B-MoE expert pretraining (plan B9): one M3E expert on the labelled-arm region features alone,
# trained on the 4 technique labels. Its 'expert.*' weights initialise the labelled-arm expert of
# stgcn_swimming_errors_bmoe_s2.py (set expert_ckpts there).
# The labels describe only the arm on the recorded side (lside: left, rside: right), which the
# 'labelled_arm' stream always shows, so this one expert learns from every cycle. 'other_arm' is
# not pretrained: its label is not recorded. Head, torso and legs have no region-specific
# classes. The GloVe alignment loss is not used (plan B10).
stream = 'labelled_arm'

streams = ['whole', 'head', 'torso', 'labelled_arm', 'other_arm', 'legs']
expert_cfg = dict(in_dim=1408, dim=256, num_heads=4, num_tokens=8, kernel_size=3, kernel_scale=3, dropout=0.1)

model = dict(
    type='RecognizerExpertPretrain',
    expert=expert_cfg,
    streams=streams,
    stream=stream,
    cls_head=dict(type='GCNHead', num_classes=4, in_channels=256))

dataset_type = 'PoseDataset'
ann_file = 'data/swimming/datasets/swimming_errors_all_bmoe.pkl'
region_feat_dir = None
pipeline = [
    dict(type='LoadRegionFeat', streams=streams, feat_dir=region_feat_dir),
    dict(type='Collect', keys=['region_feat', 'region_valid', 'label'], meta_keys=[]),
    dict(type='ToTensor', keys=['region_feat', 'region_valid'])
]
data = dict(
    videos_per_gpu=10,
    workers_per_gpu=2,
    test_dataloader=dict(videos_per_gpu=1, workers_per_gpu=2),
    val_dataloader=dict(videos_per_gpu=1, workers_per_gpu=2),
    train=dict(type=dataset_type, ann_file=ann_file, pipeline=pipeline, split='train'),
    val=dict(type=dataset_type, ann_file=ann_file, pipeline=pipeline, split='val'),
    test=dict(type=dataset_type, ann_file=ann_file, pipeline=pipeline, split='test'))

# optimizer: B-MoE's settings; the paper gives no pretraining length.
optimizer = dict(type='SGD', lr=0.00125, momentum=0.9, weight_decay=1e-4)
optimizer_config = dict(grad_clip=None)
lr_config = dict(policy='step', step=[30])
total_epochs = 50
checkpoint_config = dict(interval=10)
evaluation = dict(interval=1, metrics=['top_k_accuracy', 'mean_class_accuracy', 'f1_macro'],
                  save_best='mean_class_accuracy', rule='greater')
log_config = dict(interval=10, hooks=[dict(type='TextLoggerHook')])

# runtime settings
log_level = 'INFO'
work_dir = f'./work_dirs/bmoe_expert_pretrain_{stream}'

load_from = None
resume_from = None
workflow = [('train', 1)]
