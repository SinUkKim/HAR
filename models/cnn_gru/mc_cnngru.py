"""첫 번째 논문 그림의 Multichannel CNN-GRU 모델을 PyTorch로 구현한 파일입니다. ++

UCI-HAR inertial signal 기준 기본 입력은 (batch, 9, 128)입니다. ++
PyTorch Conv1d 입력은 (batch, channel, time)을 사용합니다. ++
"""

from __future__ import annotations

import torch
from torch import nn


class ConvBranch(nn.Module):
    """서로 다른 kernel size를 쓰는 CNN branch 하나를 표현합니다. ++"""

    def __init__(self, input_channels: int, kernel_size: int) -> None:
        super().__init__()

        # 논문 그림의 padding=same을 PyTorch Conv1d로 재현합니다. ++
        # kernel_size가 3, 5, 7처럼 홀수이면 kernel_size // 2 padding으로 길이가 유지됩니다. ++
        same_padding = kernel_size // 2

        self.layers = nn.Sequential(
            nn.Conv1d(
                in_channels=input_channels,
                out_channels=64,
                kernel_size=kernel_size,
                padding=same_padding,
            ),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Conv1d(
                in_channels=64,
                out_channels=128,
                kernel_size=kernel_size,
                padding=same_padding,
            ),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """입력 x: (batch, input_channels, time). ++"""
        return self.layers(x)


class MC_CNNGRU(nn.Module):
    """A Multichannel CNN-GRU Model for Human Activity Recognition 구현체입니다. ++

    UCI-HAR inertial signal 기준 기본 입력은 (batch, 9, 128)입니다. ++

    각 branch 출력: ++
        PyTorch: (batch, 128, 64) ++
        Keras식으로 보면: (batch, 64, 128) ++

    concat 이후: ++
        PyTorch: (batch, 128, 192) ++
        Keras식으로 보면: (batch, 192, 128) ++

    그래서 첫 번째 GRU의 input_size는 128입니다. ++
    """

    def __init__(
        self,
        input_channels: int = 9,
        num_classes: int = 6,
        gru_hidden_sizes: tuple[int, int] = (128, 64),
    ) -> None:
        super().__init__()

        # 논문 그림의 Channel-1, Channel-2, Channel-3입니다. ++
        # 세 branch는 같은 입력을 보지만 kernel size가 각각 3, 5, 7입니다. ++
        self.branch_k3 = ConvBranch(input_channels=input_channels, kernel_size=3)
        self.branch_k5 = ConvBranch(input_channels=input_channels, kernel_size=5)
        self.branch_k7 = ConvBranch(input_channels=input_channels, kernel_size=7)

        first_gru_hidden, second_gru_hidden = gru_hidden_sizes

        # GRU는 (batch, time, feature)를 받도록 batch_first=True를 사용합니다. ++
        self.gru1 = nn.GRU(
            input_size=128,
            hidden_size=first_gru_hidden,
            batch_first=True,
        )
        self.gru2 = nn.GRU(
            input_size=first_gru_hidden,
            hidden_size=second_gru_hidden,
            batch_first=True,
        )

        self.output_bn = nn.BatchNorm1d(second_gru_hidden)
        self.classifier = nn.Linear(second_gru_hidden, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        return_probs: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """모델의 순전파입니다. ++

        Args: ++
            x: UCI-HAR 기준 (batch, 9, 128) 형태의 입력 텐서. ++
            return_probs: True이면 (logits, probs)를 반환합니다. ++

        Returns: ++
            기본값은 logits: (batch, num_classes). ++
            return_probs=True이면 (logits, softmax 확률)을 반환합니다. ++
        """

        if x.ndim != 3:
            raise ValueError(
                "입력 x는 (batch, channel, time) 형태의 3차원 텐서여야 합니다. "
                f"현재 shape: {tuple(x.shape)}"
            )

        # 1) 서로 다른 kernel size를 가진 세 CNN branch를 통과합니다. ++
        # 입력: (B, C, L), 각 branch 출력: (B, 128, L/2). ++
        y3 = self.branch_k3(x)
        y5 = self.branch_k5(x)
        y7 = self.branch_k7(x)

        # 2) 논문 그림의 Concatenate(axis=1)를 재현합니다. ++
        # Keras Conv1D: (batch, time, filters)에서 axis=1은 time 축입니다. ++
        # PyTorch Conv1d: (batch, filters, time)이므로 같은 동작은 dim=2입니다. ++
        #
        # 결과 shape: ++
        #   y3/y5/y7: (B, 128, L/2) ++
        #   y:        (B, 128, 3L/2) ++
        y = torch.cat((y3, y5, y7), dim=2)

        # 3) GRU 입력 형식인 (batch, time, feature)로 바꿉니다. ++
        # (B, 128, 3L/2) -> (B, 3L/2, 128). ++
        y = y.transpose(1, 2)

        # 4) 논문 그림의 GRU(units=128) -> GRU(units=64)입니다. ++
        # (B, 3L/2, 128) -> (B, 3L/2, 64). ++
        y, _ = self.gru1(y)
        y, _ = self.gru2(y)

        # 5) GlobalAveragePooling1D: time 축 전체를 평균냅니다. ++
        # (B, 3L/2, 64) -> (B, 64). ++
        y = y.mean(dim=1)

        # 6) BatchNormalization 후 Classification Layer로 logits를 만듭니다. ++
        y = self.output_bn(y)
        logits = self.classifier(y)

        if return_probs:
            # 학습에는 logits를 쓰고, 확률 확인이 필요할 때만 softmax를 계산합니다. ++
            probs = torch.softmax(logits, dim=1)
            return logits, probs

        return logits
