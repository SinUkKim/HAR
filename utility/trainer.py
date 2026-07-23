"""학습 루프 공통 유틸리티입니다. ++

새 데이터셋/새 모델을 추가해도 같은 trainer를 재사용하기 위한 파일입니다. ++
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader


def accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> int:
    """logits에서 가장 큰 클래스를 예측값으로 보고 맞힌 개수를 셉니다. ++"""
    pred = logits.argmax(dim=1)
    return int((pred == y).sum().item())


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, float]:
    """train_loader 전체를 한 번 돌며 순전파/역전파/파라미터 업데이트를 수행합니다. ++"""
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_count = 0

    for x, y in loader:
        x = x.to(device=device, dtype=dtype)
        y = y.to(device=device)

        # 순전파: 모델이 클래스별 raw score(logits)를 만듭니다. ++
        logits = model(x)
        loss = criterion(logits, y)

        # 역전파: gradient를 계산하고 optimizer가 파라미터를 갱신합니다. ++
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_size = y.size(0)
        total_loss += float(loss.item()) * batch_size
        total_correct += accuracy_from_logits(logits, y)
        total_count += batch_size

    return {
        "loss": total_loss / total_count,
        "accuracy": total_correct / total_count,
    }


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, float]:
    """검증 데이터에서 loss와 accuracy를 계산합니다. ++"""
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_count = 0

    for x, y in loader:
        x = x.to(device=device, dtype=dtype)
        y = y.to(device=device)

        logits = model(x)
        loss = criterion(logits, y)

        batch_size = y.size(0)
        total_loss += float(loss.item()) * batch_size
        total_correct += accuracy_from_logits(logits, y)
        total_count += batch_size

    return {
        "loss": total_loss / total_count,
        "accuracy": total_correct / total_count,
    }


def select_monitor_value(
    monitor: str,
    train_logs: dict[str, float],
    val_logs: dict[str, float],
) -> float:
    """checkpoint 저장 기준으로 사용할 metric 값을 고릅니다. ++"""
    values = {
        "train_loss": train_logs["loss"],
        "train_accuracy": train_logs["accuracy"],
        "val_loss": val_logs["loss"],
        "val_accuracy": val_logs["accuracy"],
    }
    if monitor not in values:
        raise ValueError(f"지원하지 않는 monitor입니다: {monitor}")
    return values[monitor]


def is_better_monitor(current: float, best: float, monitor: str) -> bool:
    """loss는 낮을수록, accuracy는 높을수록 좋은 값입니다. ++"""
    if "loss" in monitor:
        return current < best
    return current > best


def get_current_lr(optimizer: torch.optim.Optimizer) -> float:
    """optimizer의 첫 번째 parameter group learning rate를 반환합니다. ++"""
    return float(optimizer.param_groups[0]["lr"])


def trainer(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    criterion: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    save_ckpt_file: str | Path,
    monitor: str,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, list[float]]:
    """공통 학습 엔진입니다. ++

    새 모델을 넣어도 model/optimizer/loader만 바꾸면 같은 방식으로 학습합니다. ++
    """
    save_ckpt_file = Path(save_ckpt_file)
    save_ckpt_file.parent.mkdir(parents=True, exist_ok=True)

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "lr": [],
    }

    best_value = float("inf") if "loss" in monitor else -float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        train_logs = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            dtype=dtype,
        )
        val_logs = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            dtype=dtype,
        )

        history["train_loss"].append(train_logs["loss"])
        history["train_accuracy"].append(train_logs["accuracy"])
        history["val_loss"].append(val_logs["loss"])
        history["val_accuracy"].append(val_logs["accuracy"])
        history["lr"].append(get_current_lr(optimizer))

        monitor_value = select_monitor_value(monitor, train_logs, val_logs)
        if is_better_monitor(monitor_value, best_value, monitor):
            best_value = monitor_value
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            torch.save(
                {
                    "epoch": epoch,
                    "monitor": monitor,
                    "monitor_value": monitor_value,
                    "model_state_dict": best_state,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "history": history,
                },
                save_ckpt_file,
            )

        if scheduler is not None:
            # ReduceLROnPlateau는 metric 입력이 필요하고, 일반 scheduler는 필요 없습니다. ++
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_logs["accuracy"])
            else:
                scheduler.step()

        print(
            f"Epoch {epoch:03d}/{epochs:03d} | "
            f"lr {get_current_lr(optimizer):.6f} | "
            f"train loss {train_logs['loss']:.4f} | "
            f"train acc {train_logs['accuracy']:.4f} | "
            f"val loss {val_logs['loss']:.4f} | "
            f"val acc {val_logs['accuracy']:.4f}"
        )

    model.load_state_dict(best_state)
    print(f"[+] Best epoch: {best_epoch}, {monitor}: {best_value:.4f}")
    return history
