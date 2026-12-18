"""MMGT temporal-periodic feature extraction, Section IV-C."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F
from timm.layers import DropPath, trunc_normal_
from torch import nn

from .embeddings import PeriodicSignalEmbedding, PositionalEncoding
from .inception import MultiScaleInceptionBlock


def select_dominant_periods(x, k=3):
    """Select batch-wide RFFT peaks and retain per-example amplitudes."""
    fourier_coefficients = torch.fft.rfft(x, dim=1)
    spectrum = abs(fourier_coefficients).mean(0).mean(-1)
    spectrum[0] = 0
    _, peak_indices = torch.topk(spectrum, k)
    peak_indices = peak_indices.detach().cpu().numpy()
    period = x.shape[1] // peak_indices
    return period, abs(fourier_coefficients).mean(-1)[:, peak_indices]


class FrequencyBased2DFeatureExtractionModule(nn.Module):
    """Section IV-C-1. Fold by period, apply multi-scale kernels and aggregate.

    The original implementation processes each cycle as a separate batch item.
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.k = configs.top_k
        self.task_name = getattr(configs, "task_name", "classification")
        self.pred_len = configs.pred_len if self.task_name != "classification" else 0

        self.inception = nn.Sequential(
            MultiScaleInceptionBlock(
                configs.d_model, configs.d_ff, num_kernels=configs.num_kernels
            ),
            nn.GELU(),
            MultiScaleInceptionBlock(
                configs.d_ff, configs.d_model, num_kernels=configs.num_kernels
            ),
        )
        self.layer_norm = nn.LayerNorm(configs.d_model)
        self.dropout = nn.Dropout(configs.dropout)

    def forward(self, x):
        B, T, N = x.size()
        period_list, period_weight = select_dominant_periods(x, self.k)
        periodic_outputs = []

        # The folded shape [B, cycles, period, D] is flattened to [B * cycles, period, D].
        for i in range(self.k):
            period = period_list[i]
            total_len = self.seq_len + self.pred_len if self.pred_len > 0 else self.seq_len

            if total_len % period != 0:
                length = ((total_len // period) + 1) * period
                padding = torch.zeros([B, length - total_len, N], device=x.device)
                out = torch.cat([x, padding], dim=1)
            else:
                length = total_len
                out = x

            out = out.reshape(B, length // period, period, N)

            out = out.reshape(B * (length // period), period, N)

            out = self.inception(out)

            out = out.reshape(B, -1, N)[:, :T, :]

            periodic_outputs.append(out)

        periodic_outputs = torch.stack(periodic_outputs, dim=-1)
        period_weight = F.softmax(period_weight, dim=1)
        period_weight = period_weight.unsqueeze(1).unsqueeze(1).repeat(1, T, N, 1)
        periodic_outputs = torch.sum(periodic_outputs * period_weight, -1)

        return self.dropout(self.layer_norm(x + periodic_outputs))


def build_iq_patch_embedding(in_chs, out_chs):
    return nn.Sequential(
        nn.Conv1d(in_chs, out_chs, kernel_size=5, stride=1, padding=2, groups=in_chs),
        nn.BatchNorm1d(out_chs),
    )


class TemporalStageEmbedding(nn.Module):
    def __init__(
        self,
        patch_size=3,
        stride=1,
        padding=1,
        in_chans=3,
        embed_dim=768,
        norm_layer=nn.BatchNorm1d,
    ):
        super().__init__()
        self.proj = nn.Conv1d(
            in_chans, embed_dim, kernel_size=patch_size, stride=stride, padding=padding
        )
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        x = self.proj(x)
        x = self.norm(x)
        return x


class LocalTemporalConvEncoder(nn.Module):
    def __init__(self, dim, hidden_dim=64, kernel_size=3, drop_path=0.0, use_layer_scale=True):
        super().__init__()
        self.dwconv = nn.Conv1d(
            dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim
        )
        self.norm = nn.BatchNorm1d(dim)
        self.pwconv1 = nn.Conv1d(dim, hidden_dim, kernel_size=1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv1d(hidden_dim, dim, kernel_size=1)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.use_layer_scale = use_layer_scale
        if use_layer_scale:
            self.layer_scale = nn.Parameter(torch.ones(dim).unsqueeze(-1), requires_grad=True)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv1d):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.BatchNorm1d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        residual = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.use_layer_scale:
            x = residual + self.drop_path(self.layer_scale * x)
        else:
            x = residual + self.drop_path(x)
        return x


class TemporalFeedForwardNetwork(nn.Module):
    def __init__(
        self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.norm1 = nn.BatchNorm1d(in_features)
        self.fc1 = nn.Conv1d(in_features, hidden_features, 1)
        self.act = act_layer()
        self.fc2 = nn.Conv1d(hidden_features, out_features, 1)
        self.drop = nn.Dropout(drop)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv1d):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.BatchNorm1d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        x = self.norm1(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class MultiHeadTemporalSelfAttention(nn.Module):
    """Multi-head self-attention with positional encoding."""

    def __init__(self, dim, num_heads=8, dropout=0.1, max_len=128):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        assert self.head_dim * num_heads == dim, "dim must be divisible by num_heads"
        self.qkv_proj = nn.Linear(dim, dim * 3)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.position_embedding = PositionalEncoding(dim, max_len=max_len)

    def forward(self, x):
        x = self.position_embedding(x)
        B, N, C = x.shape
        qkv = (
            self.qkv_proj(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * (1.0 / (self.head_dim**0.5))
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        out = self.out_proj(out)
        return out


class GlobalTemporalEncoderBlock(nn.Module):
    """Temporal self-attention, feed-forward network, layer scaling and DropPath."""

    def __init__(
        self,
        dim,
        mlp_ratio=4.0,
        act_layer=nn.GELU,
        drop=0.0,
        drop_path=0.0,
        use_layer_scale=True,
        layer_scale_init_value=1e-5,
        num_heads=8,
        max_len=128,
    ):
        super().__init__()
        self.self_attention = MultiHeadTemporalSelfAttention(
            dim, num_heads=num_heads, dropout=drop, max_len=max_len
        )
        self.feed_forward = TemporalFeedForwardNetwork(
            in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.use_layer_scale = use_layer_scale
        if use_layer_scale:
            self.layer_scale_1 = nn.Parameter(
                layer_scale_init_value * torch.ones(dim).unsqueeze(-1), requires_grad=True
            )
            self.layer_scale_2 = nn.Parameter(
                layer_scale_init_value * torch.ones(dim).unsqueeze(-1), requires_grad=True
            )

    def forward(self, x):
        residual = x
        x = x.permute(0, 2, 1)
        attn_out = self.self_attention(x)
        attn_out = attn_out.permute(0, 2, 1)
        if self.use_layer_scale:
            x = residual + self.drop_path(self.layer_scale_1 * attn_out)
            ffn_output = self.feed_forward(x)
            x = x + self.drop_path(self.layer_scale_2 * ffn_output)
        else:
            x = residual + self.drop_path(attn_out)
            ffn_output = self.feed_forward(x)
            x = x + self.drop_path(ffn_output)
        return x


def build_temporal_stage(
    dim,
    index,
    layers,
    mlp_ratio=4.0,
    act_layer=nn.GELU,
    drop_rate=0.0,
    drop_path_rate=0.0,
    use_layer_scale=True,
    layer_scale_init_value=1e-5,
    attention_blocks=1,
    max_len=128,
):
    num_heads = min(8, dim)
    while num_heads > 0 and dim % num_heads != 0:
        num_heads -= 1
    if num_heads == 0:
        num_heads = 1
    blocks = []
    for block_idx in range(layers[index]):
        drop_path_probability = (
            drop_path_rate * (block_idx + sum(layers[:index])) / (sum(layers) - 1)
        )
        if layers[index] - block_idx <= attention_blocks:
            blocks.append(
                GlobalTemporalEncoderBlock(
                    dim,
                    mlp_ratio=mlp_ratio,
                    act_layer=act_layer,
                    drop_path=drop_path_probability,
                    use_layer_scale=use_layer_scale,
                    layer_scale_init_value=layer_scale_init_value,
                    num_heads=num_heads,
                    max_len=max_len,
                )
            )
        else:
            blocks.append(
                LocalTemporalConvEncoder(dim=dim, hidden_dim=int(mlp_ratio * dim), kernel_size=3)
            )
    blocks = nn.Sequential(*blocks)
    return blocks


class GlobalTemporalSelfAttentionModule(nn.Module):
    """Section IV-C-2. Normalize and embed the I/Q samples, then apply temporal attention."""

    def __init__(self, dim, seq_len):
        super().__init__()
        self.input_norm = nn.BatchNorm1d(2)
        self.patch_embedding = build_iq_patch_embedding(2, dim)
        self.self_attention = MultiHeadTemporalSelfAttention(
            dim=dim, num_heads=4, dropout=0.1, max_len=seq_len
        )

    def forward(self, signals):
        features = self.patch_embedding(self.input_norm(signals))
        return self.self_attention(features.permute(0, 2, 1))


class TemporalPeriodicFeatureExtractionModule(nn.Module):
    """Section IV-C. I/Q queries attend to periodic keys and values.

    Standalone input shape is [B, 2, T]. The full MMGT model takes [B, T, 2].
    """

    def __init__(
        self, layers, embed_dims, mlp_ratios, num_classes, seq_len=128, frequency_layers=2, top_k=3
    ):
        super().__init__()
        self.seq_len = int(seq_len)
        self.frequency_layers = int(frequency_layers)
        self.top_k = int(top_k)

        self.global_temporal_self_attention = GlobalTemporalSelfAttentionModule(
            embed_dims[0] // 4, self.seq_len
        )

        self.frequency_config = SimpleNamespace(
            seq_len=self.seq_len,
            top_k=self.top_k,
            task_name="classification",
            d_model=embed_dims[0] // 4,
            d_ff=embed_dims[0] // 2,
            num_kernels=4,
            dropout=0.1,
            enc_in=2,
            frequency_layers=self.frequency_layers,
            num_class=num_classes,
        )

        self.periodic_embedding = PeriodicSignalEmbedding(
            input_dim=self.frequency_config.enc_in,
            d_model=self.frequency_config.d_model,
            dropout=self.frequency_config.dropout,
            max_len=self.seq_len,
        )

        self.frequency_blocks = nn.ModuleList(
            [
                FrequencyBased2DFeatureExtractionModule(self.frequency_config)
                for _ in range(self.frequency_config.frequency_layers)
            ]
        )

        self.intra_branch_aggregation = IntraBranchFeatureAggregation(
            dim_q=embed_dims[0] // 4, dim_kv=embed_dims[0] // 4, num_heads=4, dropout=0.1
        )

        temporal_stages = []
        for i in range(len(layers)):
            stage = build_temporal_stage(
                embed_dims[i] // 4,
                i,
                layers,
                mlp_ratio=mlp_ratios,
                act_layer=nn.GELU,
                drop_rate=0.1,
                drop_path_rate=0.1,
                use_layer_scale=True,
                layer_scale_init_value=1e-5,
                attention_blocks=1,
                max_len=self.seq_len,
            )
            temporal_stages.append(stage)
            if i >= len(layers) - 1:
                break
            if embed_dims[i] != embed_dims[i + 1]:
                temporal_stages.append(
                    TemporalStageEmbedding(
                        patch_size=5,
                        stride=3,
                        padding=1,
                        in_chans=embed_dims[i],
                        embed_dim=embed_dims[i + 1],
                    )
                )

        self.temporal_stages = nn.ModuleList(temporal_stages)

        self.output_norm = nn.BatchNorm1d(embed_dims[-1] // 4)
        self.auxiliary_classifier = nn.Linear(embed_dims[-1] // 4, num_classes)
        self.temporal_pooling = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten())

    def forward_tokens(self, x):
        """Apply the temporal stages to the aggregated sequence."""
        for block in self.temporal_stages:
            x = block(x)
        return x

    def forward_branch_outputs(self, x):
        """Return the I/Q sequence, periodic sequence, pooled embedding and auxiliary logits."""
        iq_features = self.global_temporal_self_attention(x)

        periodic_features = self.periodic_embedding(x.permute(0, 2, 1))
        for block in self.frequency_blocks:
            periodic_features = block(periodic_features)

        # Keep the original projection and the subsequent temporal stages in that order.
        fused_features = self.intra_branch_aggregation(iq_features, periodic_features)
        x = fused_features.permute(0, 2, 1)
        x = self.forward_tokens(x)
        x = self.output_norm(x)
        features = self.temporal_pooling(x)
        outputs = self.auxiliary_classifier(features)
        return iq_features, periodic_features, features, outputs

    def forward(self, x):
        _, _, features, outputs = self.forward_branch_outputs(x)
        return features, outputs


class IntraBranchFeatureAggregation(nn.Module):
    """Section IV-C-3. Project the I/Q queries and periodic keys and values."""

    def __init__(self, dim_q, dim_kv, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.dim_q = dim_q
        self.dim_kv = dim_kv
        self.head_dim = dim_q // num_heads
        assert self.head_dim * num_heads == dim_q, "dim_q must be divisible by num_heads"
        self.q_proj = nn.Linear(dim_q, dim_q)
        self.k_proj = nn.Linear(dim_kv, dim_q)
        self.v_proj = nn.Linear(dim_kv, dim_q)
        self.out_proj = nn.Linear(dim_q, dim_q)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, kv):
        B, T, _ = q.shape
        Q = self.q_proj(q).reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(kv).reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(kv).reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        attn = (Q @ K.transpose(-2, -1)) / (self.head_dim**0.5)
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        out = (attn @ V).transpose(1, 2).reshape(B, T, self.dim_q)
        out = self.out_proj(out)
        return out
