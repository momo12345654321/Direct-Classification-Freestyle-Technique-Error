# B-MoE expert pretraining (plan B9) for the right-arm expert; see bmoe_expert_pretrain_left_arm.py.
_base_ = ['./bmoe_expert_pretrain_left_arm.py']

model = dict(stream='right_arm')
work_dir = './work_dirs/bmoe_expert_pretrain_right_arm'
