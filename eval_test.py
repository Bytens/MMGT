"""Evaluate an MMGT checkpoint on the held-out RML2016.10a test split."""

import argparse
from collections.abc import Mapping
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from model import build_mmgt
from model.checkpoint import convert_legacy_state_dict
from model.evaluation_data import (
    MMGTDataLoader, MOD_NAMES, collate_fn, default_raw_path, load_test_samples, make_loader,
)

ROOT = Path(__file__).resolve().parent


def load_model(weight_path, device):
    """Load a current or legacy MMGT state dictionary with strict shape checks."""
    model = build_mmgt(num_classes=len(MOD_NAMES))
    checkpoint = torch.load(weight_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Expected an MMGT state dictionary.")
    state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    model.load_state_dict(convert_legacy_state_dict(state), strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def evaluate_model(model, loader, device):
    """Compute sample-weighted loss, overall accuracy and accuracy by SNR."""
    model.eval()
    total_loss = 0.0
    correct, snrs = [], []
    for graphs, labels, snr, signals in tqdm(loader, desc="Evaluating", unit="batch"):
        labels = labels.to(device)
        logits = model(graphs.to(device), signals.to(device))
        total_loss += F.cross_entropy(logits, labels, reduction="sum").item()
        correct.append(logits.argmax(dim=1).eq(labels).cpu())
        snrs.append(snr)

    if not correct:
        raise ValueError("No test samples to evaluate.")
    correct, snrs = torch.cat(correct), torch.cat(snrs)
    by_snr = {}
    for snr in snrs.unique(sorted=True).tolist():
        mask = snrs == snr
        by_snr[snr] = (correct[mask].sum().item(), mask.sum().item())
    return total_loss / len(correct), correct.sum().item() / len(correct), by_snr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        help="Test split (default: data_process/test_data.pt) or raw .pkl/.tar.bz2")
    parser.add_argument("--weight_path", type=Path, default=ROOT / "best_model.pth",
                        help="MMGT checkpoint (default: best_model.pth in the repository root)")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:0")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size (default: 128)")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader workers (default: 0)")
    parser.add_argument("--seed", type=int, help="Check the saved seed, or split raw data (default: 2021)")
    args = parser.parse_args()

    if args.batch_size < 1 or args.num_workers < 0 or (args.seed is not None and args.seed < 0):
        parser.error("Use a positive batch size and nonnegative worker count and seed.")
    if args.data is None:
        args.data = ROOT / "data_process" / "test_data.pt"
        if not args.data.is_file():
            args.data = default_raw_path(ROOT)
    if not args.weight_path.is_file():
        parser.error("Missing MMGT weights. Place best_model.pth in the root or pass --weight_path.")
    if not args.data.is_file():
        parser.error("Missing test data. Run python preprocess_data.py or pass --data FILE.")

    if args.device == "auto":
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    try:
        device = torch.device(args.device)
    except RuntimeError as exc:
        parser.error(str(exc))
    if device.type not in {"cpu", "cuda"}:
        parser.error("Choose cpu, cuda, cuda:N or auto.")
    if device.type == "cuda" and (device.index or 0) >= torch.cuda.device_count():
        parser.error("Requested GPU unavailable. Use --device cpu or select an available GPU.")

    if args.data.suffix.lower() == ".pt":
        loader = make_loader(args.data, batch_size=args.batch_size, num_workers=args.num_workers)
        if loader.dataset.split != "test":
            parser.error("Evaluation requires the test split. Pass --data data_process/test_data.pt.")
        seed = loader.dataset.seed
        if args.seed is not None and args.seed != seed:
            parser.error(f"Saved split uses seed {seed}. Change the seed during preprocessing.")
    else:
        # Support the raw-file commands from previous releases.
        seed = 2021 if args.seed is None else args.seed
        print("Reading raw data and building graphs on demand.", flush=True)
        loader = MMGTDataLoader(
            load_test_samples(args.data, seed), batch_size=args.batch_size,
            shuffle=False, collate_fn=collate_fn, num_workers=args.num_workers,
        )

    model = load_model(args.weight_path, device)
    print(f"Loading {args.data.name} | device={device} | seed={seed}", flush=True)
    print(f"Test samples: {len(loader.dataset):,} | batch size: {args.batch_size}", flush=True)
    loss, accuracy, by_snr = evaluate_model(model, loader, device)
    print(f"Test Loss: {loss:.4f} | Test Accuracy: {accuracy:.2%}")
    print(f"{'SNR (dB)':>9}  {'Samples':>8}  {'Accuracy':>9}")
    for snr, (hits, count) in by_snr.items():
        print(f"{snr:>9}  {count:>8}  {hits / count:>9.2%}")


if __name__ == "__main__":
    main()
