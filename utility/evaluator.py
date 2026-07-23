"""평가 루프 공통 유틸리티입니다. ++"""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader


@torch.no_grad()
def evaluator(
    model: nn.Module,
    criterion: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, object]:
    """test_loader에서 loss, accuracy, y_true, y_pred를 계산합니다. ++"""
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_count = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    for x, y in test_loader:
        x = x.to(device=device, dtype=dtype)
        y = y.to(device=device)

        logits = model(x)
        loss = criterion(logits, y)
        pred = logits.argmax(dim=1)

        batch_size = y.size(0)
        total_loss += float(loss.item()) * batch_size
        total_correct += int((pred == y).sum().item())
        total_count += batch_size

        y_true.extend(y.cpu().tolist())
        y_pred.extend(pred.cpu().tolist())

    return {
        "test_loss": total_loss / total_count,
        "test_accuracy": total_correct / total_count,
        "y_true": y_true,
        "y_pred": y_pred,
    }
