"""MMGT, Section IV-B. The input is a batch of preconstructed visibility graphs."""

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import (
    GATConv,
    GCNConv,
    GINConv,
    SAGEConv,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)
from torch_geometric.utils import softmax as graph_softmax


class AttentionGraphPooling(nn.Module):
    """Optional attention readout for pooling ablations."""

    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Linear(channels, 1)

    def forward(self, x, batch):
        weights = graph_softmax(self.gate(x), batch, dim=0)
        return global_add_pool(x * weights, batch)


class GlobalGraphPooling(nn.Module):
    """Section IV-B-3. Read out one embedding per graph."""

    def __init__(self, channels, pooling):
        super().__init__()
        self.mode = pooling.lower()
        operations = {"mean": global_mean_pool, "max": global_max_pool, "sum": global_add_pool}
        if self.mode in ("attention", "attn"):
            self.readout = AttentionGraphPooling(channels)
        elif self.mode in operations:
            self.readout = operations[self.mode]
        else:
            raise ValueError(f"Unknown graph pooling mode: {pooling}")

    def forward(self, x, batch):
        return self.readout(x, batch)


class GraphFeatureExtractionModule(nn.Module):
    """Message-passing stack with intermediate node features for ablations."""

    def __init__(self, num_features, hidden_channels, num_layers, operator):
        super().__init__()
        self.layers = nn.ModuleList(
            operator(num_features if depth == 0 else hidden_channels, hidden_channels)
            for depth in range(num_layers)
        )

    def forward(self, x, edge_index):
        layer_outputs = []
        for index, layer in enumerate(self.layers):
            x = layer(x, edge_index)
            if index != len(self.layers) - 1:
                x = F.relu(x)
            layer_outputs.append(x)
        return layer_outputs


def _gin_layer(in_channels, out_channels):
    mlp = nn.Sequential(
        nn.Linear(in_channels, out_channels),
        nn.BatchNorm1d(out_channels),
        nn.ReLU(),
        nn.Linear(out_channels, out_channels),
        nn.ReLU(),
    )
    return GINConv(mlp)


class GINFeatureExtractionModule(GraphFeatureExtractionModule):
    """Section IV-B-2. GIN neighborhood aggregation and MLP updates."""

    def __init__(self, num_features=4, hidden_channels=64, num_layers=3):
        if min(num_features, hidden_channels, num_layers) < 1:
            raise ValueError("GIN feature dimensions and depth must be positive")
        super().__init__(num_features, hidden_channels, num_layers, _gin_layer)


class TopologicalSpatialFeatureExtractionModule(nn.Module):
    """Spatial branch. Evaluation uses four GIN layers and global sum pooling.

    The low-level constructor retains the supplied graph model's defaults.
    Section IV-B-1 is an external preprocessing step. Pass a PyG batch with
    x, edge_index and batch, aligned with the order of the I/Q examples.
    """

    def __init__(
        self,
        model_type="GCN",
        hidden_channels=64,
        num_features=5,
        num_classes=11,
        num_layers=3,
        pooling=None,
    ):
        super().__init__()
        self.model_type = model_type
        self.num_features = num_features
        self.num_classes = num_classes
        self.hidden_channels = hidden_channels
        self.num_layers = int(num_layers) if num_layers is not None else 3
        self.pooling_type = pooling
        self.dropout_rate = 0.5
        if min(num_features, hidden_channels, self.num_layers) < 1:
            raise ValueError("Feature dimensions and graph depth must be positive")
        alternatives = {"GCN": GCNConv, "GraphSAGE": SAGEConv, "GAT": GATConv}
        if model_type == "GIN":
            self.feature_extraction = GINFeatureExtractionModule(
                num_features, hidden_channels, self.num_layers
            )
        elif model_type in alternatives:
            self.feature_extraction = GraphFeatureExtractionModule(
                num_features, hidden_channels, self.num_layers, alternatives[model_type]
            )
        else:
            raise ValueError(f"Unknown graph operator: {model_type}")
        if pooling is None:
            pooling = "sum" if model_type == "GIN" else "mean"
        self.global_graph_pooling = GlobalGraphPooling(hidden_channels, pooling)
        self.auxiliary_classifier = nn.Linear(hidden_channels, num_classes)

    def forward(self, graph_data):
        x, edge_index, batch = graph_data.x, graph_data.edge_index, graph_data.batch
        if x.dtype != torch.float32:
            x = x.float()
        if x.size(1) != self.num_features:
            raise ValueError(f"Expected {self.num_features} node features, got {x.size(1)}")
        layer_outputs = self.feature_extraction(x, edge_index)
        spatial_features = self.global_graph_pooling(layer_outputs[-1], batch)
        logits = self.auxiliary_classifier(
            F.dropout(spatial_features, p=self.dropout_rate, training=self.training)
        )
        # Preserve the original three readouts, repeating the last for shallow stacks.
        pooled = [self.global_graph_pooling(nodes, batch) for nodes in layer_outputs]
        readouts = (pooled + [pooled[-1]] * 2)[:3]
        if self.model_type == "GIN":
            self.gin_pooled_features_list = readouts
        return spatial_features, logits, F.log_softmax(logits, dim=1), readouts
