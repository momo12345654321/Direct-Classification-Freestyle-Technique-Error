import copy as cp
import torch
import torch.nn as nn
from ...utils import Graph, cache_checkpoint
from ..builder import BACKBONES
from .utils import mstcn, unit_gcn, unit_tcn

EPS = 1e-4


def load_expanded(backbone, path):
    """Load an STGCN checkpoint into `backbone`, growing it to more nodes/channels.

    Accepts a whole-recognizer checkpoint (keys 'backbone.*'; everything else,
    e.g. the classifier 'cls_head.*', is dropped) or a backbone-only one. Tensors
    whose shape already matches are copied as they are. Three kinds may be larger
    in `backbone` than in the checkpoint, when nodes or input channels were added:

        data_bn.*              old (node, channel) entries copied; new entries
                               start as a pass-through (weight 1, bias 0, mean 0, var 1)
        gcn.0.gcn.conv.weight  old input channels copied; new input channels start at 0
        *.PA                   old node block copied; new entries start at 1 (the
                               'importance' default)

    The fixed graph buffers (*.A) are rebuilt from the config, not loaded; their
    old-node block must equal the checkpoint's, which checks the joint layout.
    Any other missing, unexpected or mismatched tensor raises an error.
    """
    ckpt = torch.load(cache_checkpoint(path), map_location='cpu', weights_only=False)
    sd = ckpt.get('state_dict', ckpt)
    if any(k.startswith('backbone.') for k in sd):
        sd = {k[len('backbone.'):]: v for k, v in sd.items() if k.startswith('backbone.')}
    own = backbone.state_dict()
    missing, unexpected = sorted(set(own) - set(sd)), sorted(set(sd) - set(own))
    if missing or unexpected:
        raise KeyError(f'{path} does not fit this STGCN. Missing: {missing[:5]}, unexpected: {unexpected[:5]}')

    c_old = sd['gcn.0.gcn.conv.weight'].shape[1]
    v_old = sd['data_bn.weight'].numel() // c_old
    c_new, v_new = backbone.in_channels, own['data_bn.weight'].numel() // backbone.in_channels
    new, expanded = {}, []
    for k, old in sd.items():
        cur = own[k]
        if k.endswith('.A'):
            if not torch.allclose(cur[:, :v_old, :v_old], old.to(cur.dtype)):
                raise ValueError(f'{k}: the graph of the first {v_old} nodes differs from the checkpoint')
            new[k] = cur
            continue
        if old.shape == cur.shape:
            new[k] = old
            continue
        if k.startswith('data_bn.') and old.dim() == 1:
            t = torch.ones_like(cur) if k.endswith(('weight', 'running_var')) else torch.zeros_like(cur)
            t.view(v_new, c_new)[:v_old, :c_old] = old.view(v_old, c_old)
        elif k == 'gcn.0.gcn.conv.weight':
            t = torch.zeros_like(cur)
            t[:, :c_old] = old
        elif k.endswith('.PA'):
            t = torch.ones_like(cur)
            t[:, :v_old, :v_old] = old
        else:
            raise ValueError(f'{k}: checkpoint shape {tuple(old.shape)} cannot grow to {tuple(cur.shape)}')
        new[k] = t
        expanded.append(k)
    backbone.load_state_dict(new, strict=True)
    print(f'Loaded {path}: {len(new)} tensors, {len(expanded)} expanded '
          f'({v_old}x{c_old} -> {v_new}x{c_new} nodes x channels)')


class STGCNBlock(nn.Module):

    def __init__(self,
                 in_channels,
                 out_channels,
                 A,
                 stride=1,
                 residual=True,
                 **kwargs):
        super().__init__()

        gcn_kwargs = {k[4:]: v for k, v in kwargs.items() if k[:4] == 'gcn_'}
        tcn_kwargs = {k[4:]: v for k, v in kwargs.items() if k[:4] == 'tcn_'}
        kwargs = {k: v for k, v in kwargs.items() if k[:4] not in ['gcn_', 'tcn_']}
        assert len(kwargs) == 0, f'Invalid arguments: {kwargs}'

        tcn_type = tcn_kwargs.pop('type', 'unit_tcn')
        assert tcn_type in ['unit_tcn', 'mstcn']
        gcn_type = gcn_kwargs.pop('type', 'unit_gcn')
        assert gcn_type in ['unit_gcn']

        self.gcn = unit_gcn(in_channels, out_channels, A, **gcn_kwargs)

        if tcn_type == 'unit_tcn':
            self.tcn = unit_tcn(out_channels, out_channels, 9, stride=stride, **tcn_kwargs)
        elif tcn_type == 'mstcn':
            self.tcn = mstcn(out_channels, out_channels, stride=stride, **tcn_kwargs)
        self.relu = nn.ReLU()

        if not residual:
            self.residual = lambda x: 0
        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x
        else:
            self.residual = unit_tcn(in_channels, out_channels, kernel_size=1, stride=stride)

    def forward(self, x, A=None):
        """Defines the computation performed at every call."""
        res = self.residual(x)
        x = self.tcn(self.gcn(x, A)) + res
        return self.relu(x)


@BACKBONES.register_module()
class STGCN(nn.Module):

    def __init__(self,
                 graph_cfg,
                 in_channels=3,
                 base_channels=64,
                 data_bn_type='VC',
                 ch_ratio=2,
                 num_person=2,  # * Only used when data_bn_type == 'MVC'
                 num_stages=10,
                 inflate_stages=[5, 8],
                 down_stages=[5, 8],
                 pretrained=None,
                 frozen_blocks=(),
                 **kwargs):
        super().__init__()

        self.graph = Graph(**graph_cfg)
        A = torch.tensor(self.graph.A, dtype=torch.float32, requires_grad=False)
        self.data_bn_type = data_bn_type
        self.kwargs = kwargs

        if data_bn_type == 'MVC':
            self.data_bn = nn.BatchNorm1d(num_person * in_channels * A.size(1))
        elif data_bn_type == 'VC':
            self.data_bn = nn.BatchNorm1d(in_channels * A.size(1))
        else:
            self.data_bn = nn.Identity()

        lw_kwargs = [cp.deepcopy(kwargs) for i in range(num_stages)]
        for k, v in kwargs.items():
            if isinstance(v, tuple) and len(v) == num_stages:
                for i in range(num_stages):
                    lw_kwargs[i][k] = v[i]
        lw_kwargs[0].pop('tcn_dropout', None)

        self.in_channels = in_channels
        self.base_channels = base_channels
        self.ch_ratio = ch_ratio
        self.inflate_stages = inflate_stages
        self.down_stages = down_stages

        modules = []
        if self.in_channels != self.base_channels:
            modules = [STGCNBlock(in_channels, base_channels, A.clone(), 1, residual=False, **lw_kwargs[0])]

        inflate_times = 0
        for i in range(2, num_stages + 1):
            stride = 1 + (i in down_stages)
            in_channels = base_channels
            if i in inflate_stages:
                inflate_times += 1
            out_channels = int(self.base_channels * self.ch_ratio ** inflate_times + EPS)
            base_channels = out_channels
            modules.append(STGCNBlock(in_channels, out_channels, A.clone(), stride, **lw_kwargs[i - 1]))

        if self.in_channels == self.base_channels:
            num_stages -= 1

        self.num_stages = num_stages
        self.gcn = nn.ModuleList(modules)
        self.pretrained = pretrained

        # Blocks listed here get no gradient and keep their BatchNorm statistics fixed.
        self.frozen_blocks = tuple(frozen_blocks)
        for i in self.frozen_blocks:
            for p in self.gcn[i].parameters():
                p.requires_grad = False

    def init_weights(self):
        if isinstance(self.pretrained, str):
            load_expanded(self, self.pretrained)

    def train(self, mode=True):
        super().train(mode)
        for i in self.frozen_blocks:
            self.gcn[i].eval()
        return self

    def forward(self, x):
        N, M, T, V, C = x.size()
        x = x.permute(0, 1, 3, 4, 2).contiguous()
        if self.data_bn_type == 'MVC':
            x = self.data_bn(x.view(N, M * V * C, T))
        else:
            x = self.data_bn(x.view(N * M, V * C, T))
        x = x.view(N, M, V, C, T).permute(0, 1, 3, 4, 2).contiguous().view(N * M, C, T, V)

        for i in range(self.num_stages):
            x = self.gcn[i](x)

        x = x.reshape((N, M) + x.shape[1:])
        return x
