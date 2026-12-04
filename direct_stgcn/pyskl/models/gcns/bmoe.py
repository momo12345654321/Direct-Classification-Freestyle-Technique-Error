"""B-MoE fusion, adapted to the swimming ST-GCNs.

B-MoE: A Body-Part-Aware Mixture-of-Experts "All Parts Matter" Approach to
Micro-Action Recognition (Poddar et al., CVPR 2026 Findings).

What follows the paper:
  * one Macro-Micro Motion Encoder (M3E) expert per body region: multi-head
    self-attention over the whole sequence, then an SGP layer (TriDet) for
    frame-level and short-window refinement (Sec. 3.2.1, Fig. 4);
  * cross-attention with the global embedding as query and the expert outputs as
    keys/values (Eq. 1), dense over all experts;
  * the motion embedding projected by W_m and added to the fused representation,
    then a lightweight transformer encoder and an MLP (Eq. 2).

Choices the paper leaves open, or adaptations (see the plan, B7, B8, B11):
  * the 1408-d frozen features are projected to `dim` (256) before each expert;
  * learned position embeddings over the window tokens (self-attention alone does
    not know their order);
  * each expert's tokens are averaged over valid windows into one key, plus a
    learned region embedding;
  * experts with fewer than `min_valid_windows` valid windows are hidden from the
    cross-attention, and a learned null token is always available;
  * the motion embedding is the ST-GCN, not MANet.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_mean(x, valid):
    """Mean of x (B, T, D) over time steps where valid (B, T) is True; 0 if none."""
    v = valid.float()
    return (x * v[..., None]).sum(1) / v.sum(1, keepdim=True).clamp(min=1)


class SGP(nn.Module):
    """Scalable-Granularity Perception layer as drawn in B-MoE Fig. 4 (from TriDet).

    instant (frame-level) branch:  FC(x) * ReLU(FC(AvgPool_t(x)))
    window (short-window) branch:  Conv_w(x) * (Conv_w(x) + Conv_kw(x))
    out = x + instant + window

    The convolutions are depthwise over time. kernel_size (w) and kernel_scale (k)
    are not given in the paper.
    """

    def __init__(self, dim, kernel_size=3, kernel_scale=3, dropout=0.0):
        super().__init__()
        long_kernel = kernel_size * kernel_scale
        long_kernel += 1 - long_kernel % 2   # keep it odd so the length is unchanged
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, dim)
        self.gate_fc = nn.Linear(dim, dim)
        self.psi = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.conv_w = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.conv_kw = nn.Conv1d(dim, dim, long_kernel, padding=long_kernel // 2, groups=dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, valid):
        """x (B, T, D), valid (B, T) bool."""
        y = self.norm(x) * valid[..., None].float()
        phi = F.relu(self.gate_fc(masked_mean(y, valid)))[:, None]   # (B, 1, D)
        instant = self.fc(y) * phi
        yt = y.transpose(1, 2)
        window = (self.psi(yt) * (self.conv_w(yt) + self.conv_kw(yt))).transpose(1, 2)
        return x + self.drop(instant + window)


class M3E(nn.Module):
    """Macro-Micro Motion Encoder: MHSA over the whole sequence, then SGP.

    Args:
        in_dim (int): Size of the frozen input features (1408 in B-MoE).
        dim (int): Width after the input projection.
        num_tokens (int): Sequence length (windows per sample).
    Input x (B, T, in_dim) and valid (B, T) bool; output (B, T, dim).
    """

    def __init__(self, in_dim=1408, dim=256, num_heads=4, num_tokens=8,
                 kernel_size=3, kernel_scale=3, dropout=0.1):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, dim), nn.LayerNorm(dim))
        self.pos = nn.Parameter(torch.zeros(1, num_tokens, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.sgp = SGP(dim, kernel_size, kernel_scale, dropout)

    def forward(self, x, valid):
        h = (self.proj(x) + self.pos) * valid[..., None].float()
        # Ignore invalid windows. A sample with no valid window attends to its
        # (zero) tokens instead, so the softmax never sees an all-masked row.
        ignore = ~valid & valid.any(dim=1, keepdim=True)
        q = self.norm(h)
        a, _ = self.attn(q, q, q, key_padding_mask=ignore, need_weights=False)
        return self.sgp(h + a, valid)


class BMoEFusion(nn.Module):
    """Region experts + cross-attention routing + motion fusion (B-MoE Fig. 3).

    Args:
        streams (list[str]): Stream order of ``region_feat``, as loaded by
            LoadRegionFeat. Every stream except ``global_stream`` gets an expert.
        global_stream (str): Stream used as the cross-attention query (z_g).
        query (str): 'global' (B-MoE) or 'motion' (ablation: ST-GCN tokens as query).
        use_motion (bool): Add the projected ST-GCN tokens (Eq. 2). False = B-sem.
        min_valid_windows (int): Experts with fewer valid windows are hidden.
        mlp_hidden (int): Output size; the classification head takes this.
    """

    def __init__(self, streams, global_stream='whole', in_dim=1408, dim=256, motion_dim=256,
                 num_heads=4, num_tokens=8, kernel_size=3, kernel_scale=3, dropout=0.1,
                 te_layers=1, mlp_hidden=256, min_valid_windows=2, use_motion=True, query='global'):
        super().__init__()
        assert query in ('global', 'motion')
        if query == 'motion' and not use_motion:
            raise ValueError("query='motion' needs the motion stream (use_motion=True)")
        self.streams = list(streams)
        self.global_index = self.streams.index(global_stream) if query == 'global' else None
        self.expert_names = [s for s in self.streams if s != global_stream]
        self.expert_index = [self.streams.index(s) for s in self.expert_names]
        self.num_tokens = num_tokens
        self.min_valid_windows = min_valid_windows
        self.use_motion = use_motion
        self.query = query
        self.out_channels = mlp_hidden

        self.experts = nn.ModuleDict({
            name: M3E(in_dim, dim, num_heads, num_tokens, kernel_size, kernel_scale, dropout)
            for name in self.expert_names})
        self.region_embed = nn.Parameter(torch.zeros(len(self.expert_names), dim))
        self.null_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.query_pos = nn.Parameter(torch.zeros(1, num_tokens, dim))
        for p in (self.region_embed, self.null_token, self.query_pos):
            nn.init.trunc_normal_(p, std=0.02)
        q_dim = in_dim if query == 'global' else motion_dim
        self.query_proj = nn.Sequential(nn.Linear(q_dim, dim), nn.LayerNorm(dim))
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.motion_proj = nn.Linear(motion_dim, dim) if use_motion else None   # W_m
        self.te = nn.ModuleList([
            nn.TransformerEncoderLayer(dim, num_heads, 2 * dim, dropout, batch_first=True, norm_first=True)
            for _ in range(te_layers)])
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, mlp_hidden), nn.GELU(), nn.Dropout(dropout))

    def forward(self, region_feat, region_valid, motion_tokens=None):
        """region_feat (B, S, W, in_dim), region_valid (B, S, W), motion_tokens (B, W, motion_dim).

        Returns the fused feature (B, mlp_hidden) and the cross-attention weight of
        each expert, plus the null token last (B, K + 1), averaged over heads and queries.
        """
        valid = region_valid > 0.5
        keys, key_ok = [], []
        for k, (name, s) in enumerate(zip(self.expert_names, self.expert_index)):
            h = self.experts[name](region_feat[:, s], valid[:, s])
            keys.append(masked_mean(h, valid[:, s]) + self.region_embed[k])
            key_ok.append(valid[:, s].sum(dim=1) >= self.min_valid_windows)
        b = region_feat.shape[0]
        keys = torch.cat([torch.stack(keys, dim=1), self.null_token.expand(b, -1, -1)], dim=1)
        ignore = torch.cat([~torch.stack(key_ok, dim=1),
                            torch.zeros(b, 1, dtype=torch.bool, device=keys.device)], dim=1)

        if self.query == 'global':
            q = self.query_proj(region_feat[:, self.global_index])
        else:
            q = self.query_proj(motion_tokens)
        z, attn = self.cross_attn(q + self.query_pos, keys, keys, key_padding_mask=ignore, need_weights=True)
        if self.use_motion:
            z = z + self.motion_proj(motion_tokens)
        for layer in self.te:
            z = layer(z)
        return self.mlp(z.mean(dim=1)), attn.mean(dim=1)
