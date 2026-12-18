"""MMGT cross-embedding fusion and classification, Section IV-D."""

import torch
from torch import nn


class CrossEmbeddingFusionAndClassificationModule(nn.Module):
    """Section IV-D. Shared bidirectional attention, learnable branch weight and classifier."""

    def __init__(self, temporal_dim, spatial_dim, num_classes, attention_dim=64):
        super().__init__()
        self.temporal_projection = nn.Linear(temporal_dim, attention_dim)
        self.spatial_projection = nn.Linear(spatial_dim, attention_dim)
        self.temporal_norm = nn.LayerNorm(attention_dim)
        self.spatial_norm = nn.LayerNorm(attention_dim)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=attention_dim, num_heads=8, batch_first=True
        )
        self.classifier = nn.Sequential(
            nn.Linear(attention_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes),
        )
        self.spatial_weight = nn.Parameter(torch.tensor(0.5))

    def forward(self, temporal_features, spatial_features):
        """Return class logits."""
        if temporal_features.dim() == 3:
            temporal_features = temporal_features.squeeze(-1)
        if spatial_features.dim() == 3:
            spatial_features = spatial_features.squeeze(-1)

        temporal = self.temporal_norm(self.temporal_projection(temporal_features).unsqueeze(1))
        spatial = self.spatial_norm(self.spatial_projection(spatial_features).unsqueeze(1))
        temporal_context, _ = self.cross_attention(temporal, spatial, spatial)
        spatial_context, _ = self.cross_attention(spatial, temporal, temporal)
        temporal_context = temporal_context.squeeze(1)
        spatial_context = spatial_context.squeeze(1)
        # Preserve the supplied unconstrained scalar and concatenation order.
        weighted = (
            self.spatial_weight * spatial_context + (1 - self.spatial_weight) * temporal_context
        )
        combined_features = torch.cat([temporal_context, weighted], dim=1)
        return self.classifier(combined_features)
