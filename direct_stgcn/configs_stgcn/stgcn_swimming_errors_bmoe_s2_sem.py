# B-sem: Stage 2 without the ST-GCN motion stream (the B-MoE Table 3 "semantic only" analogue).
# The region experts and the whole-swimmer query alone; the ST-GCN is built but never run.
_base_ = ['./stgcn_swimming_errors_bmoe_s2.py']

model = dict(backbone_pretrained=None, fusion=dict(use_motion=False))
work_dir = './work_dirs/stgcn_swimming_errors_bmoe_s2_sem'
