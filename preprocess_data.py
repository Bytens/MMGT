"""Convert raw RML2016.10a I/Q sequences into reusable MMGT graph datasets."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from tqdm import tqdm

from model.evaluation_data import (
    FORMAT, MOD_NAMES, SPLITS, default_raw_path, forward_edges, node_features,
    read_groups, split_indices,
)

ROOT = Path(__file__).resolve().parent


def fingerprint(groups):
    """Same identifier for the same arrays in a .pkl file or its .tar.bz2 archive."""
    digest = hashlib.sha256()
    for label, snr, signals in groups:
        digest.update(np.asarray([label, snr, len(signals)], dtype="<i8").tobytes())
        digest.update(np.ascontiguousarray(signals, dtype="<f4"))
    return digest.hexdigest()


def save_split(path, name, groups, selections, seed, source_id, batch_size):
    """Store I/Q once as features 0 and 1; pack the upper half of the undirected graph."""
    n = sum(map(len, selections))
    if n == 0:
        raise ValueError(f"Empty {name} split. Check the input dataset.")
    features = np.empty((n, 128, 5), dtype=np.float32)
    labels = np.empty(n, dtype=np.int64)
    snrs = np.empty(n, dtype=np.int64)
    source_indices = np.empty(n, dtype=np.int64)
    edge_counts = np.empty(n, dtype=np.int64)
    edge_blocks = []
    offset = source_offset = 0
    with tqdm(total=n, desc=name, unit="sample") as progress:
        for (label, snr, signals), selected in zip(groups, selections):
            for start in range(0, len(selected), batch_size):
                indices = selected[start:start + batch_size]
                iq = signals[indices]
                part = slice(offset, offset + len(iq))
                features[part] = node_features(iq)
                labels[part] = label
                snrs[part] = snr
                source_indices[part] = source_offset + indices
                edges = forward_edges(iq[:, 0])
                edge_counts[part] = np.bincount(edges[0] // 128, minlength=len(iq))
                # Local node IDs are 0..127. Each graph has a slice in the edge array.
                edge_blocks.append((edges % 128).astype(np.uint8))
                offset += len(iq)
                progress.update(len(iq))
            source_offset += len(signals)
    payload = {
        "format": FORMAT, "split": name, "seed": seed, "source_id": source_id,
        "classes": list(MOD_NAMES),
        "x": torch.from_numpy(features),
        "edge_index": torch.from_numpy(np.concatenate(edge_blocks, axis=1)),
        "edge_ptr": torch.from_numpy(np.r_[0, edge_counts.cumsum()]),
        "labels": torch.from_numpy(labels),
        "snrs": torch.from_numpy(snrs),
        "source_indices": torch.from_numpy(source_indices),
    }
    torch.save(payload, path)
    return n


def preprocess(data, output, names, seed, batch_size):
    groups = read_groups(data)
    indices = split_indices(groups, seed)
    source_id = fingerprint(groups)
    output.mkdir(parents=True, exist_ok=True)
    meta = {
        "format": FORMAT, "source_id": source_id, "seed": seed,
        "ratios": {"train": 0.6, "val": 0.2, "test": 0.2},
        "classes": list(MOD_NAMES), "features": ["I", "Q", "slope1", "slope2", "slope3"],
        "signal_length": 128, "graph": "I-channel natural visibility graph",
        "counts": {},
    }
    # Avoid mixing a new subset with existing splits from a different partition.
    for name in SPLITS:
        previous = output / f"{name}_data.pt"
        if name in names or not previous.exists():
            continue
        saved = torch.load(previous, map_location="cpu", mmap=True, weights_only=True)
        keys = ("format", "source_id", "seed", "classes")
        if saved.get("split") != name or any(saved.get(k) != meta[k] for k in keys):
            raise ValueError("Incompatible existing split. Use a new --output_dir or rebuild all splits.")
        meta["counts"][name] = len(saved["labels"])

    # Finish the requested conversions before replacing any existing data files.
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        for name in names:
            meta["counts"][name] = save_split(
                stage / f"{name}_data.pt", name, groups, indices[name], seed, source_id, batch_size
            )
        manifest = "preprocess_meta.json"
        (stage / manifest).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        for name in names:
            filename = f"{name}_data.pt"
            os.replace(stage / filename, output / filename)
            print(f"{filename}  {meta['counts'][name]:,} samples")
        os.replace(stage / manifest, output / manifest)
    print(f"Saved to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=default_raw_path(ROOT),
                        help="Original RML2016.10a .pkl or .tar.bz2 in data/")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "data_process")
    parser.add_argument("--splits", default="train,val,test",
                        help="Comma-separated subset of train,val,test (default: all)")
    parser.add_argument("--seed", type=int, default=2021, help="Partition seed (default: 2021)")
    parser.add_argument("--batch_size", type=int, default=128, help="CPU graph construction batch size")
    args = parser.parse_args()
    names = [s.strip() for s in args.splits.split(",")]
    if not set(names) <= set(SPLITS) or len(names) != len(set(names)):
        parser.error("Use --splits train,val,test or a subset such as --splits test.")
    if args.batch_size < 1 or args.seed < 0:
        parser.error("Use a positive batch size and a nonnegative seed.")
    if not args.data.is_file():
        parser.error("Place the RadioML .pkl or .tar.bz2 in data/ or pass --data. See README.md.")
    try:
        preprocess(args.data, args.output_dir, names, args.seed, args.batch_size)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
