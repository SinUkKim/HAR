"""Reproduce the MSNCVGA paper protocol on UCI-HAR.

Known paper settings:
  * accel xyz+magnitude and gyro xyz+magnitude, interpolated to length 500
  * 5-fold cross-validation, batch size 32, incomplete batches discarded
  * Adam with lr=1e-4, CrossEntropyLoss, 100 epochs, no scheduler reported

The paper does not specify the acceleration representation or exact fold
constructor.  This script defaults to total acceleration and stratified,
shuffled folds, and records both choices in its result file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader, TensorDataset

HAR_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = HAR_ROOT.parent
sys.path.insert(0, str(HAR_ROOT))

from data_loader.uci_har_msncvga import load_msncvga_uci_har
from models.cnn_gru.msncvga import MSNCVGA
from utility.trainer import train_one_epoch
from utility.util import init_seed_gpu_in_torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MSNCVGA UCI-HAR paper-protocol reproduction"
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--max-folds",
        type=int,
        default=None,
        help="Run only the first N folds for a smoke test; omit for the paper protocol.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--acc-source",
        choices=("total", "body"),
        default="total",
        help="Paper ambiguity: choose total_acc (default) or body_acc.",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT
        / "human+activity+recognition+using+smartphones"
        / "UCI HAR Dataset"
        / "UCI HAR Dataset",
    )
    return parser.parse_args()


@torch.no_grad()
def evaluate_fold(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
) -> dict[str, object]:
    model.eval()
    total_loss = 0.0
    total_count = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    y_prob: list[list[float]] = []

    for x, y in loader:
        x = x.to(device=device, dtype=torch.float32)
        y = y.to(device=device)
        logits = model(x)
        loss = criterion(logits, y)
        probabilities = torch.softmax(logits, dim=1)

        total_loss += float(loss.item()) * y.size(0)
        total_count += y.size(0)
        y_true.extend(y.cpu().tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().tolist())
        y_prob.extend(probabilities.cpu().tolist())

    if total_count == 0:
        raise ValueError("evaluation loader has no complete batches")

    true_array = np.asarray(y_true)
    pred_array = np.asarray(y_pred)
    prob_array = np.asarray(y_prob)
    one_hot = label_binarize(true_array, classes=np.arange(prob_array.shape[1]))

    return {
        "loss": total_loss / total_count,
        "accuracy": accuracy_score(true_array, pred_array),
        "precision": precision_score(
            true_array, pred_array, average="weighted", zero_division=0
        ),
        "recall": recall_score(
            true_array, pred_array, average="weighted", zero_division=0
        ),
        "f1": f1_score(
            true_array, pred_array, average="weighted", zero_division=0
        ),
        "mcc": matthews_corrcoef(true_array, pred_array),
        "auc": roc_auc_score(
            one_hot,
            prob_array,
            average="weighted",
            multi_class="ovr",
        ),
        "evaluated_samples": total_count,
    }


def make_loader(
    X: np.ndarray,
    y: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(X[indices]),
        torch.from_numpy(y[indices]).long(),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def summarize_folds(fold_results: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    metric_names = ("loss", "accuracy", "precision", "recall", "f1", "mcc", "auc")
    summary: dict[str, dict[str, float]] = {}
    for metric in metric_names:
        values = np.asarray([float(result[metric]) for result in fold_results])
        summary[metric] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
        }
    return summary


def main() -> None:
    args = parse_args()
    if args.epochs != 100:
        print("[!] Paper protocol uses 100 epochs.")
    if args.batch_size != 32:
        print("[!] Paper protocol uses batch size 32.")
    if args.folds != 5:
        print("[!] Paper protocol uses 5 folds.")
    if args.lr != 1e-4:
        print("[!] Paper protocol uses Adam with initial lr=1e-4.")

    device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = init_seed_gpu_in_torch(args.seed, device_name, verbose=True)

    print("[+] Loading and interpolating paper-protocol UCI-HAR input...")
    raw = load_msncvga_uci_har(
        dataset_root=args.dataset_root,
        acc_source=args.acc_source,
        output_length=500,
    )
    X = raw["X"]
    y = raw["y"]
    print(f"[+] X: {X.shape}; y: {y.shape}; acc source: {args.acc_source}")

    splitter = StratifiedKFold(
        n_splits=args.folds,
        shuffle=True,
        random_state=args.seed,
    )
    splits = list(splitter.split(X, y))
    if args.max_folds is not None:
        if not 1 <= args.max_folds <= args.folds:
            raise ValueError("--max-folds must be between 1 and --folds")
        splits = splits[: args.max_folds]

    exact_paper_run = (
        args.epochs == 100
        and args.batch_size == 32
        and args.lr == 1e-4
        and args.folds == 5
        and args.max_folds is None
    )
    protocol_dir = "paper_protocol"
    if not exact_paper_run:
        protocol_dir = (
            Path("paper_protocol_debug")
            / f"epochs({args.epochs})_folds({len(splits)})_seed({args.seed})"
        )
    result_dir = (
        HAR_ROOT
        / "results"
        / "UCI-HAR"
        / "msncvga"
        / protocol_dir
        / args.acc_source
        / f"batch({args.batch_size})"
    )
    result_dir.mkdir(parents=True, exist_ok=True)

    fold_results: list[dict[str, object]] = []
    criterion = torch.nn.CrossEntropyLoss()

    for fold_index, (train_indices, test_indices) in enumerate(splits, start=1):
        print(f"\n===== Fold {fold_index}/{args.folds} =====")
        init_seed_gpu_in_torch(args.seed + fold_index - 1, device_name, verbose=False)

        train_loader = make_loader(
            X, y, train_indices, args.batch_size, True, args.num_workers
        )
        test_loader = make_loader(
            X, y, test_indices, args.batch_size, False, args.num_workers
        )
        print(
            f"[+] train {len(train_loader) * args.batch_size}/{len(train_indices)}; "
            f"test {len(test_loader) * args.batch_size}/{len(test_indices)}"
        )

        model = MSNCVGA(
            input_channels=8,
            num_classes=6,
            input_length=500,
            batch_size=args.batch_size,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        start = time.perf_counter()
        for epoch in range(1, args.epochs + 1):
            train_logs = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                criterion=criterion,
                device=device,
                dtype=torch.float32,
            )
            print(
                f"Fold {fold_index} | Epoch {epoch:03d}/{args.epochs:03d} | "
                f"loss {train_logs['loss']:.4f} | "
                f"acc {train_logs['accuracy']:.4f}"
            )

        metrics = evaluate_fold(model, test_loader, criterion, device)
        metrics["fold"] = fold_index
        metrics["training_seconds"] = time.perf_counter() - start
        metrics["discarded_train_samples"] = (
            len(train_indices) - len(train_loader) * args.batch_size
        )
        metrics["discarded_test_samples"] = (
            len(test_indices) - len(test_loader) * args.batch_size
        )
        fold_results.append(metrics)

        torch.save(
            {
                "fold": fold_index,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "metrics": metrics,
                "args": vars(args),
            },
            result_dir / f"fold_{fold_index}.tar",
        )
        print(
            f"[+] ACC {metrics['accuracy']:.4f} | "
            f"F1 {metrics['f1']:.4f} | MCC {metrics['mcc']:.4f} | "
            f"AUC {metrics['auc']:.4f}"
        )

    summary = summarize_folds(fold_results)
    report = {
        "protocol": {
            "exact_reported_settings": exact_paper_run,
            "input": "acc xyz+mag, gyro xyz+mag",
            "acc_source": args.acc_source,
            "input_shape": [8, 500],
            "interpolation": "cubic spline, axes first, magnitudes second",
            "splitter": "StratifiedKFold(shuffle=True)",
            "folds_requested": args.folds,
            "folds_run": len(splits),
            "batch_size": args.batch_size,
            "drop_last": True,
            "optimizer": "Adam",
            "learning_rate": args.lr,
            "epochs": args.epochs,
            "scheduler": None,
            "paper_ambiguities": [
                "UCI-HAR acceleration source is not named in the paper.",
                "The exact 5-fold constructor and random seed are not reported.",
                "Additional signal normalization is not reported.",
            ],
        },
        "folds": fold_results,
        "summary": summary,
    }
    with (result_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2, default=str)

    print("\n===== Cross-validation summary =====")
    for metric, values in summary.items():
        print(f"{metric:>10}: {values['mean']:.4f} ± {values['std']:.4f}")
    print(f"[+] Results: {result_dir}")


if __name__ == "__main__":
    main()
