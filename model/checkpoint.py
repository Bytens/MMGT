"""Optional migration of model state dictionaries exported before the MMGT rename."""

from collections import OrderedDict
from collections.abc import Mapping

# The old module names appear here only for checkpoint migration.
_TEMPORAL = {
    "BN": "global_temporal_self_attention.input_norm",
    "patch_embedIQ": "global_temporal_self_attention.patch_embedding",
    "iq_self_attn": "global_temporal_self_attention.self_attention",
    "embedding": "periodic_embedding",
    "timesnet": "frequency_blocks",
    "cross_attention": "intra_branch_aggregation",
    "network": "temporal_stages",
    "norm": "output_norm",
    "globalavgpool": "temporal_pooling",
    "head": "auxiliary_classifier",
}
_SPATIAL = {
    "convs": "feature_extraction.layers",
    "pooling": "global_graph_pooling.readout",
    "lin": "auxiliary_classifier",
}
_FUSION = {
    "iq_projection": "temporal_projection",
    "graph_projection": "spatial_projection",
    "norm_iq": "temporal_norm",
    "norm_graph": "spatial_norm",
    "cross_attention": "cross_attention",
    "classifier": "classifier",
    "gin_weight": "spatial_weight",
}


def _convert_key(key, component):
    key = key.removeprefix("module.")
    root, sep, rest = key.partition(".")
    if component == "full":
        if root == "iqtimesnet_model":
            return "temporal_branch." + _convert_key(rest, "temporal")
        if root == "graph_model":
            return "spatial_branch." + _convert_key(rest, "spatial")
        if root in _FUSION:
            return "fusion." + _FUSION[root] + sep + rest
        return key
    if component == "spatial":
        return _SPATIAL.get(root, root) + sep + rest
    if component == "temporal":
        if root not in _TEMPORAL:
            return key
        key = _TEMPORAL[root] + sep + rest
        if root == "timesnet":
            key = key.replace(".conv.", ".inception.")
        if root == "network":
            key = key.replace(".attn.", ".self_attention.").replace(".linear.", ".feed_forward.")
        return key.replace(".pos_encoder.", ".position_embedding.")
    raise ValueError("component must be 'full', 'spatial' or 'temporal'")


def convert_legacy_state_dict(state_dict, *, component="full"):
    """Rename legacy tensor keys without editing or reordering the source mapping.

    Pass a model state_dict, not an optimizer state or a pickled network. Unrecognized
    keys are retained for detection by load_state_dict(..., strict=True).
    """
    if not isinstance(state_dict, Mapping):
        raise TypeError("Expected a state_dict mapping")
    converted = OrderedDict()
    for name, tensor in state_dict.items():
        new_name = _convert_key(name, component)
        if new_name in converted:
            raise ValueError(f"Duplicate destination key: {new_name}")
        converted[new_name] = tensor
    return converted
