"""Stage 2: B-MoE body-part experts fused with the ST-GCN motion stream.

RecognizerGCNBMoE        - full model: ST-GCN (motion stream) + BMoEFusion + head.
RecognizerExpertPretrain - one region expert alone, for expert pretraining (plan B9).
"""
import os.path as osp

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import builder
from ..builder import RECOGNIZERS
from ..gcns.bmoe import M3E, BMoEFusion, masked_mean
from .base import BaseRecognizer


def load_prefixed(module, ckpt_path, prefix):
    """Load the `prefix`-ed weights of a pyskl checkpoint into `module` (strict).

    STGCN's own `pretrained` argument would not work for the A0 checkpoint: that
    file holds the whole recognizer, so every key starts with 'backbone.' and a
    non-strict load would silently load nothing."""
    if not osp.isfile(ckpt_path):
        raise FileNotFoundError(f'{ckpt_path} not found (training: set a0_checkpoint / expert_ckpts '
                                'at the top of the config)')
    try:
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    except TypeError:   # torch < 1.13 has no weights_only
        ckpt = torch.load(ckpt_path, map_location='cpu')
    state = ckpt.get('state_dict', ckpt)
    state = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in state.items()}
    sub = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    if not sub:
        raise KeyError(f'no "{prefix}*" weights in {ckpt_path}')
    module.load_state_dict(sub, strict=True)


@RECOGNIZERS.register_module()
class RecognizerGCNBMoE(BaseRecognizer):
    """ST-GCN motion stream + B-MoE region experts (semantic stream).

    Args:
        backbone (dict): ST-GCN config, as in the baseline (in_channels=3).
        fusion (dict): BMoEFusion arguments.
        cls_head (dict): Head on the fused feature; in_channels = fusion mlp_hidden.
        backbone_pretrained (str): Baseline (A0) checkpoint whose 'backbone.*'
            weights initialise the ST-GCN.
        freeze_backbone (bool): Keep the ST-GCN fixed, as B-MoE keeps its motion
            encoder fixed. False = fine-tuning ablation.
        expert_pretrained (dict): {region: checkpoint of RecognizerExpertPretrain}.
    """

    def __init__(self, backbone, fusion, cls_head, backbone_pretrained=None, freeze_backbone=True,
                 expert_pretrained=None, train_cfg=dict(), test_cfg=dict()):
        super().__init__(backbone, cls_head=cls_head, train_cfg=train_cfg, test_cfg=test_cfg)
        self.fusion = BMoEFusion(**fusion)
        if self.cls_head.in_c != self.fusion.out_channels:
            raise ValueError(f'cls_head in_channels must be fusion mlp_hidden ({self.fusion.out_channels})')
        self.needs_motion = self.fusion.use_motion or self.fusion.query == 'motion'
        self.freeze_backbone = freeze_backbone
        if backbone_pretrained:
            load_prefixed(self.backbone, backbone_pretrained, 'backbone.')
        elif freeze_backbone and self.needs_motion:
            raise ValueError('freeze_backbone=True needs backbone_pretrained: train the baseline '
                             '(configs_stgcn/stgcn_swimming_errors.py) first and point to its best checkpoint')
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
        for region, path in (expert_pretrained or {}).items():
            load_prefixed(self.fusion.experts[region], path, 'expert.')

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()   # keep the frozen BatchNorm statistics
        return self

    def motion_tokens(self, keypoint):
        """ST-GCN output (N, M, C, T', V) -> (N, num_tokens, C), averaged over people and joints."""
        if not self.needs_motion:
            return None
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_backbone):
            x = self.backbone(keypoint)
        x = x.mean(dim=(1, 4))
        return F.adaptive_avg_pool1d(x, self.fusion.num_tokens).transpose(1, 2)

    def forward_train(self, keypoint, label, region_feat=None, region_valid=None, **kwargs):
        assert keypoint.shape[1] == 1
        feat, attn = self.fusion(region_feat, region_valid, self.motion_tokens(keypoint[:, 0]))
        cls_score = self.cls_head(feat)
        losses = self.cls_head.loss(cls_score, label.squeeze(-1))
        for k, name in enumerate(self.fusion.expert_names + ['null']):
            losses[f'attn_{name}'] = attn[:, k].mean().detach()
        return losses

    def _test_feat(self, keypoint, region_feat, region_valid):
        bs, nc = keypoint.shape[:2]
        keypoint = keypoint.reshape((bs * nc, ) + keypoint.shape[2:])
        # One set of region features per sample, shared by its nc test clips.
        region_feat = region_feat.repeat_interleave(nc, dim=0)
        region_valid = region_valid.repeat_interleave(nc, dim=0)
        feat, attn = self.fusion(region_feat, region_valid, self.motion_tokens(keypoint))
        return feat, attn, bs, nc

    def forward_test(self, keypoint, region_feat=None, region_valid=None, **kwargs):
        feat, _, bs, nc = self._test_feat(keypoint, region_feat, region_valid)
        cls_score = self.cls_head(feat).reshape(bs, nc, -1)
        if 'average_clips' not in self.test_cfg:
            self.test_cfg['average_clips'] = 'prob'
        return self.average_clip(cls_score).data.cpu().numpy()

    @torch.no_grad()
    def forward_attention(self, keypoint, region_feat, region_valid):
        """Per-expert attention (bs, K + 1), averaged over test clips; null token last."""
        _, attn, bs, nc = self._test_feat(keypoint, region_feat, region_valid)
        return attn.reshape(bs, nc, -1).mean(dim=1).cpu().numpy()

    def forward(self, keypoint, label=None, region_feat=None, region_valid=None, return_loss=True, **kwargs):
        if region_feat is None or region_valid is None:
            raise ValueError("region_feat/region_valid missing: add LoadRegionFeat to the pipeline and "
                             "both keys to Collect and ToTensor")
        if return_loss:
            if label is None:
                raise ValueError('Label should not be None.')
            return self.forward_train(keypoint, label, region_feat, region_valid, **kwargs)
        return self.forward_test(keypoint, region_feat, region_valid, **kwargs)


@RECOGNIZERS.register_module()
class RecognizerExpertPretrain(BaseRecognizer):
    """One M3E expert on one region's features + a linear head (plan B9).

    B-MoE pretrains every expert on the classes of its own region. Here every label
    is an arm error about the arm on the recorded side, so only the 'labelled_arm'
    expert is pretrained, on all 4 classes.
    Its checkpoint's 'expert.*' weights are loaded by RecognizerGCNBMoE through
    `expert_pretrained`, so `expert` must match the fusion's M3E settings.

    Args:
        expert (dict): M3E arguments (in_dim, dim, num_heads, num_tokens, kernel_size,
            kernel_scale, dropout).
        streams (list[str]): Stream order produced by LoadRegionFeat.
        stream (str): The region this expert sees.
    """

    def __init__(self, expert, cls_head, streams, stream, train_cfg=dict(), test_cfg=dict()):
        nn.Module.__init__(self)   # no backbone: BaseRecognizer.__init__ would build one
        self.backbone = None
        self.expert = M3E(**expert)
        self.cls_head = builder.build_head(cls_head)
        self.cls_head.init_weights()
        self.stream_index = list(streams).index(stream)
        self.train_cfg = train_cfg or dict()
        self.test_cfg = test_cfg or dict()

    def init_weights(self):
        self.cls_head.init_weights()

    def _feat(self, region_feat, region_valid):
        valid = region_valid[:, self.stream_index] > 0.5
        return masked_mean(self.expert(region_feat[:, self.stream_index], valid), valid)

    def forward_train(self, region_feat, region_valid, label, **kwargs):
        cls_score = self.cls_head(self._feat(region_feat, region_valid))
        return self.cls_head.loss(cls_score, label.squeeze(-1))

    def forward_test(self, region_feat, region_valid, **kwargs):
        cls_score = self.cls_head(self._feat(region_feat, region_valid))
        return F.softmax(cls_score, dim=1).data.cpu().numpy()

    def forward(self, region_feat, region_valid, label=None, return_loss=True, **kwargs):
        if return_loss:
            if label is None:
                raise ValueError('Label should not be None.')
            return self.forward_train(region_feat, region_valid, label, **kwargs)
        return self.forward_test(region_feat, region_valid, **kwargs)
