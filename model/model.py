"""MMGT: Physics-Driven Spatial-Temporal Fusion Network for Channel-Resilient Modulation Recognition."""

from torch import nn

from .cross_embedding_fusion_and_classification import (
    CrossEmbeddingFusionAndClassificationModule,
)
from .temporal_periodic_feature_extraction import (
    TemporalPeriodicFeatureExtractionModule,
)
from .topological_spatial_feature_extraction import (
    TopologicalSpatialFeatureExtractionModule,
)


class MMGT(nn.Module):
    """Figure 1. Two feature extraction branches followed by cross-embedding fusion.

    The constructor takes the temporal branch first, as in the original implementation.
    In forward(), the graph batch comes first and the [B, T, 2] I/Q tensor second.
    """

    def __init__(self, temporal_branch, spatial_branch, num_classes, attention_dim=64):
        super().__init__()
        self.temporal_branch = temporal_branch
        self.spatial_branch = spatial_branch
        self.fusion = CrossEmbeddingFusionAndClassificationModule(
            temporal_dim=temporal_branch.auxiliary_classifier.in_features,
            spatial_dim=spatial_branch.hidden_channels,
            num_classes=num_classes,
            attention_dim=attention_dim,
        )

    def _encode(self, graph_data, stacked_signals):
        temporal_features, _ = self.temporal_branch(stacked_signals.permute(0, 2, 1))
        spatial_features, _, _, _ = self.spatial_branch(graph_data)
        return temporal_features, spatial_features

    def forward(self, graph_data, stacked_signals):
        """Return [B, num_classes] logits. Use softmax(dim=-1) for probabilities."""
        temporal, spatial = self._encode(graph_data, stacked_signals)
        return self.fusion(temporal, spatial)


def build_mmgt(
    *,
    num_classes=11,
    seq_len=128,
    layers=(2, 3, 2),
    embed_dims=(96, 96, 96),
    mlp_ratios=4.0,
    frequency_layers=2,
    top_k=3,
    model_type="GIN",
    num_features=5,
    hidden_channels=96,
    num_layers=4,
    pooling="sum",
    attention_dim=64,
):
    """Construct the architecture used for evaluation on RML2016.10a."""
    temporal_branch = TemporalPeriodicFeatureExtractionModule(
        layers=layers,
        embed_dims=embed_dims,
        mlp_ratios=mlp_ratios,
        num_classes=num_classes,
        seq_len=seq_len,
        frequency_layers=frequency_layers,
        top_k=top_k,
    )
    spatial_branch = TopologicalSpatialFeatureExtractionModule(
        model_type=model_type,
        hidden_channels=hidden_channels,
        num_features=num_features,
        num_classes=num_classes,
        num_layers=num_layers,
        pooling=pooling,
    )
    return MMGT(temporal_branch, spatial_branch, num_classes, attention_dim)
