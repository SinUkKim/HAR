"""UCI-HAR에서 CNN-GRU 계열 모델을 실험하는 실행 스크립트입니다. ++

이 파일은 연구용 골격에서 "실험 조립" 역할만 담당합니다. ++
새 데이터셋은 data_loader에, 새 모델은 models에 추가하고 이 파일에서는 조립만 합니다. ++
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

HAR_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = HAR_ROOT.parent

# HAR 내부의 data_loader/models/utility를 연구 골격의 기본 패키지로 우선 사용합니다. ++
sys.path.insert(0, str(HAR_ROOT))

from data_loader.uci_har import UCI_HAR
from models.cnn_gru.mc_cnngru import MC_CNNGRU
from models.cnn_gru.msff_cnngru import MSFF_CNNGRU
from utility.evaluator import evaluator
from utility.trainer import trainer
from utility.util import init_seed_gpu_in_torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="UCI-HAR CNN-GRU experiment")
    parser.add_argument(
        "--model",
        choices=("mc_cnngru", "msff_cnngru"),
        default="mc_cnngru",
        help="실험할 모델 이름입니다. ++",
    )
    parser.add_argument("--epochs", type=int, default=100, help="논문 표 기준 기본 epoch입니다. ++")
    parser.add_argument("--batch-size", type=int, default=128, help="논문 표 기준 기본 batch size입니다. ++")
    parser.add_argument("--lr", type=float, default=0.001, help="논문 표 기준 기본 learning rate입니다. ++")
    parser.add_argument("--optimizer", choices=("adam", "adamw"), default="adam", help="optimizer를 선택합니다. ++")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="AdamW 등에 사용할 weight decay입니다. ++")
    parser.add_argument(
        "--scheduler",
        choices=("plateau", "warmup_cosine", "sgdr", "none"),
        default="plateau",
        help="learning rate scheduler를 선택합니다. ++",
    )
    parser.add_argument("--warmup-epochs", type=int, default=5, help="warm-up cosine의 warm-up epoch 수입니다. ++")
    parser.add_argument("--min-lr", type=float, default=1e-6, help="cosine 계열 scheduler의 최소 learning rate입니다. ++")
    parser.add_argument("--plateau-patience", type=int, default=8, help="ReduceLROnPlateau patience입니다. ++")
    parser.add_argument("--sgdr-t0", type=int, default=10, help="SGDR 첫 번째 restart 주기입니다. ++")
    parser.add_argument("--sgdr-t-mult", type=int, default=2, help="SGDR restart 주기 증가 배율입니다. ++")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--monitor", type=str, default="val_accuracy")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT
        / "human+activity+recognition+using+smartphones"
        / "UCI HAR Dataset"
        / "UCI HAR Dataset",
        help="UCI HAR Dataset 폴더 경로입니다. ++",
    )
    parser.add_argument(
        "--cache-file",
        type=Path,
        default=HAR_ROOT / "datasets" / "uci_har" / "uci_har_raw.pickle",
        help="전처리된 pickle 캐시 경로입니다. 없으면 원본 txt에서 읽습니다. ++",
    )
    return parser.parse_args()


def load_uci_har(args: argparse.Namespace) -> dict[str, object]:
    """pickle 캐시가 있으면 사용하고, 없으면 원본 UCI-HAR txt를 읽습니다. ++"""
    if args.cache_file.exists():
        return pd.read_pickle(filepath_or_buffer=args.cache_file)

    dataset = UCI_HAR(
        path=str(args.dataset_root) + os.sep,
        delimiter=r"\s+",
        encoding="utf-8",
        use_hand_crafted_feature=False,
        verbose=True,
    )
    dataset.execute()

    raw = {
        "activities": dataset.activities,
        "signal_types": dataset.signal_types,
        "train_subjects": dataset.train_subjects,
        "X_train": dataset.X_train,
        "y_train": dataset.y_train,
        "test_subjects": dataset.test_subjects,
        "X_test": dataset.X_test,
        "y_test": dataset.y_test,
    }
    return raw


def normalize_by_train(
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """train 통계로 train/test를 같은 방식으로 정규화합니다. ++"""
    tr_mean = X_train.mean(axis=(0, 1), keepdims=True)
    tr_std = X_train.std(axis=(0, 1), keepdims=True)
    tr_std = np.where(tr_std == 0, 1.0, tr_std)
    return (X_train - tr_mean) / tr_std, (X_test - tr_mean) / tr_std


def stratified_train_val_split(
    X: np.ndarray,
    y: np.ndarray,
    val_size: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """sklearn 없이 클래스 비율을 유지하며 train/val을 나눕니다. ++"""
    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []

    for class_id in sorted(np.unique(y)):
        class_indices = np.where(y == class_id)[0]
        rng.shuffle(class_indices)

        val_count = max(1, int(round(len(class_indices) * val_size)))
        val_indices.extend(class_indices[:val_count].tolist())
        train_indices.extend(class_indices[val_count:].tolist())

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return X[train_indices], X[val_indices], y[train_indices], y[val_indices]


def to_conv1d_layout(X: np.ndarray) -> np.ndarray:
    """UCI-HAR (N, L, C)를 PyTorch Conv1d 입력 (N, C, L)로 바꿉니다. ++"""
    return X.transpose(0, 2, 1).astype(np.float32)


def make_confusion_matrix(
    y_true: list[int],
    y_pred: list[int],
    num_classes: int,
) -> np.ndarray:
    """sklearn 없이 confusion matrix를 계산합니다. ++"""
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_label, pred_label in zip(y_true, y_pred):
        matrix[true_label, pred_label] += 1
    return matrix


def print_classification_report(
    y_true: list[int],
    y_pred: list[int],
    labels_text: list[str],
) -> None:
    """precision/recall/f1-score를 간단히 출력합니다. ++"""
    matrix = make_confusion_matrix(y_true, y_pred, len(labels_text))

    print(f"{'class':>20} {'precision':>10} {'recall':>10} {'f1-score':>10} {'support':>10}")
    for class_id, class_name in enumerate(labels_text):
        tp = matrix[class_id, class_id]
        fp = matrix[:, class_id].sum() - tp
        fn = matrix[class_id, :].sum() - tp
        support = matrix[class_id, :].sum()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        print(f"{class_name:>20} {precision:10.4f} {recall:10.4f} {f1:10.4f} {support:10d}")


def build_model(model_name: str, input_channels: int, num_classes: int) -> torch.nn.Module:
    """문자열 이름에 맞는 모델 객체를 생성합니다. ++"""
    if model_name == "mc_cnngru":
        return MC_CNNGRU(
            input_channels=input_channels,
            num_classes=num_classes,
            gru_hidden_sizes=(128, 64),
        )

    if model_name == "msff_cnngru":
        return MSFF_CNNGRU(
            input_channels=input_channels,
            num_classes=num_classes,
            kernel_sizes=(3, 5, 7),
            conv1_filters=64,
            conv2_filters=128,
            gru_hidden=128,
            pool_size=2,
        )

    raise ValueError(f"지원하지 않는 모델입니다: {model_name}")


def build_optimizer(args: argparse.Namespace, model: torch.nn.Module) -> torch.optim.Optimizer:
    """CLI 옵션에 맞는 optimizer를 생성합니다. ++"""
    if args.optimizer == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

    if args.optimizer == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

    raise ValueError(f"지원하지 않는 optimizer입니다: {args.optimizer}")


def build_scheduler(
    args: argparse.Namespace,
    optimizer: torch.optim.Optimizer,
) -> torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau | None:
    """CLI 옵션에 맞는 learning rate scheduler를 생성합니다. ++"""
    if args.scheduler == "none":
        return None

    if args.scheduler == "plateau":
        # validation accuracy가 plateau에 도달하면 learning rate를 절반으로 줄입니다. ++
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=args.plateau_patience,
        )

    if args.scheduler == "warmup_cosine":
        # warm-up 이후 cosine 곡선으로 base lr에서 min_lr까지 천천히 낮춥니다. ++
        min_lr_ratio = args.min_lr / args.lr
        warmup_epochs = max(1, args.warmup_epochs)
        total_epochs = max(1, args.epochs)

        def lr_lambda(epoch: int) -> float:
            # epoch는 scheduler 내부 epoch index입니다. ++
            if epoch < warmup_epochs:
                return max(min_lr_ratio, float(epoch + 1) / float(warmup_epochs))

            progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    if args.scheduler == "sgdr":
        # SGDR: cosine annealing을 주기적으로 restart합니다. ++
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=args.sgdr_t0,
            T_mult=args.sgdr_t_mult,
            eta_min=args.min_lr,
        )

    raise ValueError(f"지원하지 않는 scheduler입니다: {args.scheduler}")


if __name__ == "__main__":
    args = parse_args()

    dataset_name = "UCI-HAR"
    model_name = args.model
    ckpt_file = "cp.tar"

    gpu_name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = init_seed_gpu_in_torch(random_state=args.seed, gpus=gpu_name, verbose=True)
    dtype = torch.float32

    save_path = HAR_ROOT / "results" / dataset_name / model_name / f"batch({args.batch_size})"
    ckpt_path = save_path / ckpt_file
    save_path.mkdir(parents=True, exist_ok=True)

    print(f"[+] Save Path: {save_path}")
    print(f"[+] Checkpoint: {ckpt_path}\n")

    "===== Dataset ====="
    raw = load_uci_har(args)

    idx_to_labels = raw["activities"]
    labels_text = list(idx_to_labels.values())

    train_subjects = raw["train_subjects"]
    X_train = raw["X_train"]
    y_train = raw["y_train"]

    test_subjects = raw["test_subjects"]
    X_test = raw["X_test"]
    y_test = raw["y_test"]

    print("----- Train & Test -----")
    print(f"* Train Subjects: {np.unique(train_subjects)}")
    print(f"  - X: {X_train.shape}; y: {y_train.shape} with C: {len(np.unique(y_train))}")
    print(f"* Test Subjects: {np.unique(test_subjects)}")
    print(f"  - X: {X_test.shape}; y: {y_test.shape} with C: {len(np.unique(y_test))}\n")

    "===== Pre-Processing ====="
    X_train, X_test = normalize_by_train(X_train, X_test)

    X_train, X_val, y_train, y_val = stratified_train_val_split(
        X=X_train,
        y=y_train,
        val_size=args.val_size,
        seed=args.seed,
    )

    # UCI-HAR loader 출력은 (N, L, C)이므로 Conv1d 모델 입력인 (N, C, L)로 변환합니다. ++
    X_train = to_conv1d_layout(X_train)
    X_val = to_conv1d_layout(X_val)
    X_test = to_conv1d_layout(X_test)

    print("----- Train / Validation / Test -----")
    print(f"* Train: X: {X_train.shape}; y: {y_train.shape} with C: {len(np.unique(y_train))}")
    print(f"* Validation: X: {X_val.shape}; y: {y_val.shape} with C: {len(np.unique(y_val))}")
    print(f"* Test: X: {X_test.shape}; y: {y_test.shape} with C: {len(np.unique(y_test))}\n")

    "===== Dataset & DataLoader ====="
    train = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
    val = TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val))
    test = TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test))

    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(test, batch_size=args.batch_size, shuffle=False, drop_last=False)

    print("----- Mini-Batch -----")
    print(f"[+] Train: {len(train_loader)}")
    print(f"[+] Validation: {len(val_loader)}")
    print(f"[+] Test: {len(test_loader)}\n")

    "===== Model ====="
    model = build_model(
        model_name=model_name,
        input_channels=X_train.shape[1],
        num_classes=len(np.unique(y_train)),
    ).to(device)

    try:
        from torchinfo import summary

        summary(
            model=model,
            input_size=(1, X_train.shape[1], X_train.shape[2]),
            device=device,
            verbose=1,
        )
        print()
    except ImportError:
        print("[!] torchinfo가 없어 summary를 건너뜁니다.\n")

    "===== Optimizer & Scheduler & Criterion ====="
    optimizer = build_optimizer(args=args, model=model)
    scheduler = build_scheduler(args=args, optimizer=optimizer)
    criterion = torch.nn.CrossEntropyLoss()

    print(f"[+] Optimizer: {args.optimizer}")
    print(f"[+] Scheduler: {args.scheduler}\n")

    "===== Training ====="
    start = time.perf_counter()

    history = trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        save_ckpt_file=ckpt_path,
        monitor=args.monitor,
        device=device,
        dtype=dtype,
    )

    end = time.perf_counter()
    print(f"[+] Training time: {end - start:.6f} sec\n")

    "===== Evaluation ====="
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    start = time.perf_counter()

    test_logs = evaluator(
        model=model,
        criterion=criterion,
        test_loader=test_loader,
        device=device,
        dtype=dtype,
    )

    end = time.perf_counter()
    print(f"[+] Inference time({args.batch_size}): {end - start:.6f} sec\n")
    print(f"[+] Test loss: {test_logs['test_loss']:.4f}")
    print(f"[+] Test accuracy: {test_logs['test_accuracy']:.4f}\n")

    print("===== Classification Report =====")
    print_classification_report(
        y_true=test_logs["y_true"],
        y_pred=test_logs["y_pred"],
        labels_text=labels_text,
    )

    print("===== Confusion Matrix =====")
    print(
        make_confusion_matrix(
            y_true=test_logs["y_true"],
            y_pred=test_logs["y_pred"],
            num_classes=len(labels_text),
        )
    )
