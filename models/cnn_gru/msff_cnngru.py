"""두 번째 논문의 Multi-Scale Feature Extraction Fusion CNN-GRU 모델입니다. ++

기준 hyperparameter는 사용자가 제공한 표를 따릅니다. ++
Window size=128, step=64, kernel size=3/5/7, filters=64/128, GRU=128/128입니다. ++
"""

from __future__ import annotations

import torch
from torch import nn


class DepthwiseSeparableConv1d(nn.Module):
    """SeparableConv1D를 PyTorch로 구현한 모듈입니다. ++

    Depthwise convolution은 각 입력 channel을 따로 convolution합니다. ++
    Pointwise convolution은 kernel_size=1 convolution으로 channel 정보를 섞습니다. ++
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()

        # padding=same을 위해 홀수 kernel 기준 kernel_size // 2 padding을 사용합니다. ++
        same_padding = kernel_size // 2

        self.depthwise = nn.Conv1d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            padding=same_padding,
            groups=in_channels,
        )
        self.pointwise = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """입력 x: (batch, in_channels, time). ++"""
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class FeatureExtractionBlock(nn.Module):
    """두 번째 논문 figure의 Feature Extraction Block입니다. ++

    한 block은 하나의 kernel size를 담당합니다. ++

    block 내부 흐름: ++
        SeparableConv1D(filters=64) -> ReLU -> MaxPooling1D(size=2) -> BatchNorm ++
        -> SeparableConv1D(filters=128) -> ReLU -> BatchNorm ++
        -> GRU(units=128) -> GRU(units=128) ++
    """

    def __init__(
        self,
        input_channels: int,
        kernel_size: int,
        conv1_filters: int = 64,
        conv2_filters: int = 128,
        gru1_hidden: int = 128,
        gru2_hidden: int = 128,
        pool_size: int = 2,
    ) -> None:
        super().__init__()

        # Separable convolution 1: 입력 sensor channel에서 64개 feature map을 만듭니다. ++
        self.conv1 = DepthwiseSeparableConv1d(
            in_channels=input_channels,
            out_channels=conv1_filters,
            kernel_size=kernel_size,
        )
        self.relu1 = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=pool_size)
        self.bn1 = nn.BatchNorm1d(conv1_filters)

        # Separable convolution 2: 64개 feature map을 128개 feature map으로 확장합니다. ++
        self.conv2 = DepthwiseSeparableConv1d(
            in_channels=conv1_filters,
            out_channels=conv2_filters,
            kernel_size=kernel_size,
        )
        self.relu2 = nn.ReLU()
        self.bn2 = nn.BatchNorm1d(conv2_filters)

        # GRU는 (batch, time, feature)를 받기 때문에 forward에서 transpose를 수행합니다. ++
        self.gru1 = nn.GRU(
            input_size=conv2_filters,
            hidden_size=gru1_hidden,
            batch_first=True,
        )
        self.gru2 = nn.GRU(
            input_size=gru1_hidden,
            hidden_size=gru2_hidden,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Feature Extraction Block의 순전파입니다. ++

        Args: ++
            x: (batch, input_channels, time) 형태의 입력 텐서. ++

        Returns: ++
            GRU 출력: (batch, time/2, 128). ++
        """

        # 1) SeparableConv1D(filters=64) -> ReLU -> MaxPooling1D -> BatchNorm입니다. ++
        # (B, C, L) -> (B, 64, L) -> (B, 64, L/2). ++
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool(x)
        x = self.bn1(x)

        # 2) SeparableConv1D(filters=128) -> ReLU -> BatchNorm입니다. ++
        # (B, 64, L/2) -> (B, 128, L/2). ++
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.bn2(x)

        # 3) GRU 입력 형식인 (batch, time, feature)로 바꿉니다. ++
        # (B, 128, L/2) -> (B, L/2, 128). ++
        x = x.transpose(1, 2)

        # 4) GRU(units=128) -> GRU(units=128)입니다. ++
        # (B, L/2, 128) -> (B, L/2, 128). ++
        x, _ = self.gru1(x)
        x, _ = self.gru2(x)
        return x


class MSFF_CNNGRU(nn.Module):
    """Multi-Scale Feature Extraction Fusion CNN-GRU 구현체입니다. ++

    UCI-HAR inertial signal 기준 기본 입력은 (batch, 9, 128)입니다. ++

    각 block 출력: ++
        kernel=3 block: (batch, 64, 128) ++
        kernel=5 block: (batch, 64, 128) ++
        kernel=7 block: (batch, 64, 128) ++

    concat 이후: ++
        (batch, 64, 384) ++

    이후 GlobalAveragePooling1D로 time 축을 평균내어 (batch, 384)를 만들고 분류합니다. ++
    """

    def __init__(
        self,
        input_channels: int = 9,
        num_classes: int = 6,
        kernel_sizes: tuple[int, int, int] = (3, 5, 7),
        conv1_filters: int = 64,
        conv2_filters: int = 128,
        gru_hidden: int = 128,
        pool_size: int = 2,
    ) -> None:
        super().__init__()

        # 논문 그림의 Block1, Block2, Block3입니다. ++
        # 세 block은 같은 입력을 보지만 kernel size가 각각 3, 5, 7입니다. ++
        self.blocks = nn.ModuleList(
            [
                FeatureExtractionBlock(
                    input_channels=input_channels,
                    kernel_size=kernel_size,
                    conv1_filters=conv1_filters,
                    conv2_filters=conv2_filters,
                    gru1_hidden=gru_hidden,
                    gru2_hidden=gru_hidden,
                    pool_size=pool_size,
                )
                for kernel_size in kernel_sizes
            ]
        )

        # 세 block을 feature 축으로 concat하므로 최종 feature 수는 128 * 3 = 384입니다. ++
        fused_features = gru_hidden * len(kernel_sizes)
        self.output_bn = nn.BatchNorm1d(fused_features)
        self.classifier = nn.Linear(fused_features, num_classes)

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

        # 1) 서로 다른 kernel size를 가진 세 Feature Extraction Block을 통과합니다. ++
        # 입력: (B, C, L), 각 block 출력: (B, L/2, 128). ++
        block_outputs = [block(x) for block in self.blocks]

        # 2) 세 block 출력을 feature 축으로 concatenate합니다. ++
        # 결과 shape: ++
        #   block_outputs: 각각 (B, L/2, 128) ++
        #   y:             (B, L/2, 384) ++
        y = torch.cat(block_outputs, dim=2)

        # 3) GlobalAveragePooling1D: time 축 전체를 평균냅니다. ++
        # (B, L/2, 384) -> (B, 384). ++
        y = y.mean(dim=1)

        # 4) BatchNormalization 후 Classification Layer로 logits를 만듭니다. ++
        y = self.output_bn(y)
        logits = self.classifier(y)

        if return_probs:
            # 학습에는 logits를 쓰고, 확률 확인이 필요할 때만 softmax를 계산합니다. ++
            probs = torch.softmax(logits, dim=1)
            return logits, probs

        return logits
