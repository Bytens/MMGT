"""RML2016.10a split, feature extraction, visibility graphs and MMGT batch loading."""

import pickle
import tarfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Data

# Index order of the classifier outputs. Do not sort alphabetically.
MOD_NAMES = (
    "QAM16", "QAM64", "8PSK", "WBFM", "BPSK", "CPFSK",
    "AM-DSB", "GFSK", "PAM4", "QPSK", "AM-SSB",
)
DATA_FILE = "RML2016.10a_dict.pkl"
ARCHIVE = "RML2016.10a.tar.bz2"
SPLITS = ("train", "val", "test")
FORMAT = "mmgt-rml2016a-v1"


def default_raw_path(root):
    raw = Path(root) / "data" / DATA_FILE
    return raw if raw.is_file() else raw.with_name(ARCHIVE)


class _RadioMLReader(pickle.Unpickler):
    """Limit the legacy Python 2 pickle to the NumPy objects used by RadioML."""

    def find_class(self, module, name):
        if (module, name) in {
            ("numpy", "ndarray"),
            ("numpy", "dtype"),
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy._core.multiarray", "_reconstruct"),
        }:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Unexpected object in RadioML data: {module}.{name}")


def _read_data(path):
    path = Path(path)
    if path.name.endswith(".tar.bz2"):
        # Read the member in memory. Never unpack archive paths into the repository.
        with tarfile.open(path, "r|bz2") as archive:
            for member in archive:
                if member.isfile() and Path(member.name).name == DATA_FILE:
                    with archive.extractfile(member) as stream:
                        return _RadioMLReader(stream, encoding="bytes").load()
        raise ValueError(f"{path.name} does not contain {DATA_FILE}")
    with path.open("rb") as stream:
        return _RadioMLReader(stream, encoding="bytes").load()


def read_groups(path):
    """Validate all groups without changing the order used by the reference checkpoint."""
    raw = _read_data(path)
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Expected a nonempty RML2016.10a dictionary.")
    groups = []
    for (name, snr), samples in raw.items():
        if isinstance(name, bytes):
            name = name.decode("utf-8")
        if name not in MOD_NAMES:
            raise ValueError(f"Unknown modulation: {name}")
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim != 3 or samples.shape[1:] != (2, 128):
            raise ValueError(f"{name}, {snr} dB: expected [N, 2, 128], got {samples.shape}")
        if not np.isfinite(samples).all():
            raise ValueError(f"Non-finite samples in {name}, {snr} dB")
        groups.append((MOD_NAMES.index(name), int(snr), samples))
    return groups


def split_indices(groups, seed):
    """One permutation per (modulation, SNR), shared by all requested splits."""
    rng = np.random.default_rng(seed)
    parts = {name: [] for name in SPLITS}
    for _, _, samples in groups:
        n = len(samples)
        cut = round(0.6 * n)
        indices = np.split(rng.permutation(n), [cut, cut + round(0.2 * n)])
        for name, selection in zip(SPLITS, indices):
            parts[name].append(selection)
    return parts


def load_test_samples(path, seed=2021):
    """On-demand evaluation for users who supply an unprocessed archive or pickle."""
    groups = read_groups(path)
    indices = split_indices(groups, seed)["test"]
    samples = []
    for (label, snr, signals), selected in zip(groups, indices):
        samples.extend((iq, label, snr) for iq in signals[selected])
    if not samples:
        raise ValueError("The test split is empty.")
    return samples


def node_features(iq):
    """I, Q and forward slopes of I over lags 1, 2 and 3, with zero-padded tails."""
    values = iq[:, 0]
    features = np.zeros((*values.shape, 5), dtype=np.float32)
    features[:, :, :2] = iq.transpose(0, 2, 1)
    for lag in (1, 2, 3):
        features[:, :-lag, lag + 1] = (values[:, lag:] - values[:, :-lag]) / lag
    return features


def forward_edges(series):
    """Natural visibility edges (i < j), ordered by graph, source and destination."""
    y = np.asarray(series, dtype=np.float64)
    length = y.shape[1]
    t = np.arange(length)
    delta = t[None, :] - t[:, None]
    # For fixed i, j is visible iff slope(i, j) strictly exceeds every earlier
    # slope(i, k), i < k < j. A point exactly on the line blocks visibility.
    slopes = y[:, None, :] - y[:, :, None]
    slopes[:, delta <= 0] = -np.inf
    slopes /= np.maximum(delta, 1)
    maxima = np.maximum.accumulate(slopes, axis=2)
    batch, src, dst = np.nonzero(slopes[:, :, 1:] > maxima[:, :, :-1])
    offsets = batch * length
    return np.stack((src + offsets, dst + 1 + offsets))


def bidirectional(forward):
    return np.concatenate((forward, forward[::-1]), axis=1)


def collate_fn(samples):
    """Build graphs as NumPy arrays so workers need no shared tensor storage."""
    iq, labels, snrs = zip(*samples)
    iq = np.stack(iq)
    features = node_features(iq)
    edges = bidirectional(forward_edges(iq[:, 0]))
    return features, edges, labels, snrs


def tensor_batch(batch):
    """Create PyG and I/Q inputs in the main process, in the same sample order."""
    features, edges, labels, snrs = batch
    size, length, _ = features.shape
    x = torch.from_numpy(features)
    graphs = Data(
        x=x.reshape(-1, 5),
        edge_index=torch.from_numpy(edges).long(),
        batch=torch.arange(size).repeat_interleave(length),
    )
    return graphs, torch.tensor(labels), torch.tensor(snrs), x[:, :, :2].contiguous()


class ProcessedDataset(Dataset):
    """Memory-map a split so shuffled access does not require loading it all into RAM."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self._open()

    def _open(self):
        data = torch.load(self.path, weights_only=True, mmap=True, map_location="cpu")
        if (not isinstance(data, dict) or data.get("format") != FORMAT
                or data.get("split") not in SPLITS or data.get("classes") != list(MOD_NAMES)):
            raise ValueError("Unrecognized MMGT dataset. Rebuild with python preprocess_data.py.")
        self.split = data["split"]
        self.seed = data["seed"]
        self.source_id = data["source_id"]
        self.size = len(data["labels"])
        n = self.size
        if (n == 0 or data["x"].shape != (n, 128, 5)
                or data["snrs"].shape != (n,) or data["labels"].shape != (n,)
                or data["edge_ptr"].shape != (n + 1,)
                or data["edge_ptr"][0].item() != 0
                or data["edge_index"].shape != (2, data["edge_ptr"][-1].item())):
            raise ValueError("Invalid split tensors. Rebuild with python preprocess_data.py.")
        self._arrays = tuple(data[k].numpy() for k in ("x", "edge_index", "edge_ptr", "labels", "snrs"))

    def __getstate__(self):
        # Windows worker processes should reopen the file instead of copying all arrays.
        return {**vars(self), "_arrays": None}

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        if self._arrays is None:
            self._open()
        x, edges, ptr, labels, snrs = self._arrays
        return x[index], edges[:, ptr[index]:ptr[index + 1]], int(labels[index]), int(snrs[index])


def collate_processed(samples):
    """Recover both directions and adjust local node indices for this batch."""
    features, edges, labels, snrs = zip(*samples)
    forward = np.concatenate(
        [edge.astype(np.int64) + i * 128 for i, edge in enumerate(edges)], axis=1
    )
    return np.stack(features), bidirectional(forward), labels, snrs


class MMGTDataLoader(DataLoader):
    """Return (PyG graphs, class labels, SNRs, I/Q signals) ready for MMGT."""

    def __iter__(self):
        for batch in super().__iter__():
            yield tensor_batch(batch)


def make_loader(path, batch_size=128, shuffle=False, num_workers=0):
    """Load a preprocessed train, val or test file without redoing graph construction."""
    return MMGTDataLoader(
        ProcessedDataset(path), batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, collate_fn=collate_processed,
    )
