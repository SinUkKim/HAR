"""MSNCVGA model from the paper and its public reference implementation.

The model contract is one ``(batch, channels, time)`` tensor in and class
logits out.  Paper-protocol UCI-HAR inputs have shape ``(B, 8, 500)``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
import torch.nn.functional as F


class ChannelFirstLayerNorm(nn.Module):
    """Layer normalization over the channel axis of a ``(B, C, L)`` tensor."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        variance = (x - mean).square().mean(dim=1, keepdim=True)
        x = (x - mean) * torch.rsqrt(variance + self.eps)
        return x * self.weight[:, None] + self.bias[:, None]


class AttentionUnit(nn.Module):
    """Global relation attention along the middle axis.

    The paper uses a full ``Linear(D, D)`` query projection for every view.
    ``allow_smaller_axis`` only handles an incomplete final batch by taking the
    corresponding leading submatrix of the learned sample-view projection.
    """

    def __init__(
        self,
        axis_size: int,
        chunk_size: int = 256,
        allow_smaller_axis: bool = False,
    ) -> None:
        super().__init__()
        self.axis_size = axis_size
        self.chunk_size = chunk_size
        self.allow_smaller_axis = allow_smaller_axis
        self.query_projection = nn.Linear(axis_size, axis_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outer_size, relation_size, length = x.shape
        if relation_size != self.axis_size and not (
            self.allow_smaller_axis and relation_size < self.axis_size
        ):
            raise ValueError(
                f"attention axis must have size {self.axis_size}, "
                f"but received {relation_size}"
            )

        values = x.transpose(1, 2).reshape(outer_size * length, relation_size, 1)
        pooled = x.mean(dim=2)
        if relation_size == self.axis_size:
            query = self.query_projection(pooled)
        else:
            # The official implementation fixes sample-view projection size to
            # the training batch.  Use its leading submatrix only for the final
            # smaller validation/test batch; full batches follow it exactly.
            weight = self.query_projection.weight[:relation_size, :relation_size]
            bias = self.query_projection.bias[:relation_size]
            query = F.linear(pooled, weight, bias)
        query = query.unsqueeze(1).repeat_interleave(length, dim=0)

        # Relation matrices are quadratic in the selected view.  Chunking keeps
        # sample-view attention usable with the pipeline's larger batch sizes.
        augmented: list[torch.Tensor] = []
        for start in range(0, values.shape[0], self.chunk_size):
            value_chunk = values[start : start + self.chunk_size]
            query_chunk = query[start : start + self.chunk_size]
            energy = torch.matmul(value_chunk, query_chunk)
            relation = torch.softmax(energy, dim=-1)
            augmented.append(torch.bmm(relation, value_chunk))

        output = torch.cat(augmented, dim=0)
        return output.reshape(outer_size, length, relation_size).transpose(1, 2)


class MultiViewAttentionUnit(nn.Module):
    """Fuse channel, sequence, and sample-view global attention maps."""

    def __init__(
        self,
        channels: int,
        length: int,
        kernel_size: int,
        batch_size: int,
    ) -> None:
        super().__init__()
        self.norm = ChannelFirstLayerNorm(channels)
        self.expand = nn.Conv1d(channels, 2 * channels, kernel_size=1)

        self.channel_attention = AttentionUnit(axis_size=channels)
        self.sequence_attention = AttentionUnit(axis_size=length)
        self.sample_attention = AttentionUnit(
            axis_size=batch_size,
            allow_smaller_axis=True,
        )

        self.view_weights = nn.Parameter(torch.full((3,), 0.25))
        self.output_scale = nn.Parameter(torch.full((1, channels, 1), 0.25))
        self.project = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                bias=False,
            ),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        attention_source, value = self.expand(self.norm(x)).chunk(2, dim=1)

        channel_map = self.channel_attention(attention_source)
        sequence_map = self.sequence_attention(attention_source.transpose(1, 2)).transpose(1, 2)
        sample_map = self.sample_attention(attention_source.permute(1, 0, 2)).permute(1, 0, 2)

        attention = (
            self.view_weights[0] * channel_map
            + self.view_weights[1] * sequence_map
            + self.view_weights[2] * sample_map
        )
        return shortcut + self.output_scale * self.project(value * attention)


class GatedSpatialAttentionUnit(nn.Module):
    """Depthwise local gating followed by a residual projection."""

    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        self.norm = ChannelFirstLayerNorm(channels)
        self.expand = nn.Conv1d(channels, 2 * channels, kernel_size=1)
        self.gate = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=channels,
        )
        self.project = nn.Conv1d(channels, channels, kernel_size=1)
        self.output_scale = nn.Parameter(torch.full((1, channels, 1), 0.25))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        gate_source, value = self.expand(self.norm(x)).chunk(2, dim=1)
        gated = value * self.gate(gate_source)
        return shortcut + self.output_scale * self.project(gated)


class CrossViewGatedAttention(nn.Module):
    """Global multi-view attention followed by local gated attention."""

    def __init__(
        self,
        channels: int,
        length: int,
        kernel_size: int,
        batch_size: int,
    ) -> None:
        super().__init__()
        self.multi_view = MultiViewAttentionUnit(
            channels,
            length,
            kernel_size,
            batch_size,
        )
        self.spatial_gate = GatedSpatialAttentionUnit(channels, kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial_gate(self.multi_view(x))


class WeightedConv1d(nn.Module):
    """Position-weighted 1-D convolution used by the MSNCVGA paper."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        bias: bool = True,
        density_pattern: Sequence[float] = (0.7, 1.0, 0.7),
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        if in_channels % groups != 0 or out_channels % groups != 0:
            raise ValueError("in_channels and out_channels must be divisible by groups")

        self.stride = stride
        self.padding = padding
        self.groups = groups
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels // groups, kernel_size)
        )
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")
        self.register_buffer(
            "position_weights",
            self._make_position_weights(kernel_size, density_pattern),
        )

    @staticmethod
    def _make_position_weights(
        kernel_size: int,
        density_pattern: Sequence[float],
    ) -> torch.Tensor:
        if len(density_pattern) != 3:
            raise ValueError("density_pattern must contain left, center, and right values")
        half = kernel_size // 2
        left = torch.linspace(density_pattern[0], density_pattern[1], half + 1)[:-1]
        right = torch.linspace(density_pattern[1], density_pattern[2], half + 1)[1:]
        return torch.cat((left, torch.tensor([density_pattern[1]]), right))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weighted_kernel = self.weight * self.position_weights.view(1, 1, -1)
        return F.conv1d(
            x,
            weighted_kernel,
            bias=self.bias,
            stride=self.stride,
            padding=self.padding,
            groups=self.groups,
        )


class WeightedConvCVGABlock(nn.Module):
    """Downsample with weighted convolution, then enhance with CVGA."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        output_length: int,
        kernel_size: int,
        groups: int,
        batch_size: int,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            WeightedConv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=2,
                padding=kernel_size // 2,
                groups=groups,
            ),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=1),
        )
        self.attention = CrossViewGatedAttention(
            channels=out_channels,
            length=output_length,
            kernel_size=kernel_size,
            batch_size=batch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attention(self.features(x))


def _downsampled_length(length: int) -> int:
    """Length after same-padded stride-2 convolution and size-3 max pooling."""
    output_length = (length + 1) // 2 - 2
    if output_length < 1:
        raise ValueError(f"input sequence is too short for three MSNCVGA stages: {length}")
    return output_length


class MSNCVGA(nn.Module):
    """Multi-Scale Network with Cross-View Gated Attention for HAR."""

    def __init__(
        self,
        input_channels: int = 8,
        num_classes: int = 6,
        input_length: int = 500,
        batch_size: int = 32,
        kernel_sizes: tuple[int, int, int] = (3, 5, 7),
        gru_hidden: int = 15,
        gru_layers: int = 2,
    ) -> None:
        super().__init__()
        if len(kernel_sizes) != 3 or any(kernel % 2 == 0 for kernel in kernel_sizes):
            raise ValueError("kernel_sizes must contain three odd values")

        stage_lengths: list[int] = []
        current_length = input_length
        for _ in range(3):
            current_length = _downsampled_length(current_length)
            stage_lengths.append(current_length)

        stage_channels = (2 * input_channels, 4 * input_channels, 8 * input_channels)
        stage_groups = (1, 2, 4)

        self.input_channels = input_channels
        self.input_length = input_length
        self.input_projection = nn.Conv1d(input_channels, 3 * input_channels, kernel_size=1)

        branches: list[nn.ModuleList] = []
        for kernel_size in kernel_sizes:
            blocks = nn.ModuleList()
            in_channels = input_channels
            for out_channels, output_length, groups in zip(
                stage_channels,
                stage_lengths,
                stage_groups,
            ):
                blocks.append(
                    WeightedConvCVGABlock(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        output_length=output_length,
                        kernel_size=kernel_size,
                        groups=groups,
                        batch_size=batch_size,
                    )
                )
                in_channels = out_channels
            branches.append(blocks)
        self.scale_branches = nn.ModuleList(branches)

        fusion_kernel = kernel_sizes[-1]
        self.fusion_downsamples = nn.ModuleList(
            [
                WeightedConvCVGABlock(
                    in_channels=stage_channels[stage - 1],
                    out_channels=stage_channels[stage],
                    output_length=stage_lengths[stage],
                    kernel_size=fusion_kernel,
                    groups=stage_groups[stage],
                    batch_size=batch_size,
                )
                for stage in (1, 2)
            ]
        )
        self.fusion_projections = nn.ModuleList(
            [
                nn.Conv1d(3 * channels, channels, kernel_size=1)
                for channels in stage_channels
            ]
        )
        self.fusion_weights = nn.Parameter(torch.full((3,), 0.25))

        final_channels = 4 * stage_channels[-1]
        self.context_gru = nn.GRU(
            input_size=stage_lengths[-1],
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Conv1d(final_channels, num_classes, kernel_size=1),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_probs: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(
                "input must have shape (batch, channel, time); "
                f"received {tuple(x.shape)}"
            )
        if x.shape[1] != self.input_channels or x.shape[2] != self.input_length:
            raise ValueError(
                f"expected (*, {self.input_channels}, {self.input_length}), "
                f"received {tuple(x.shape)}"
            )

        scale_features = list(self.input_projection(x).chunk(3, dim=1))
        fusion: torch.Tensor | None = None

        for stage in range(3):
            scale_features = [
                self.scale_branches[branch][stage](feature)
                for branch, feature in enumerate(scale_features)
            ]
            concatenated = torch.cat(scale_features, dim=1)
            current_fusion = self.fusion_projections[stage](concatenated)

            if fusion is None:
                fusion = self.fusion_weights[stage] * current_fusion
            else:
                fusion = self.fusion_downsamples[stage - 1](fusion)
                fusion = fusion + self.fusion_weights[stage] * current_fusion

        if fusion is None:  # pragma: no cover - the model always has three stages
            raise RuntimeError("fusion branch produced no features")

        sequence = torch.cat((*scale_features, fusion), dim=1)
        sequence, _ = self.context_gru(sequence)
        logits = self.classifier(sequence).squeeze(-1)

        if return_probs:
            return logits, torch.softmax(logits, dim=1)
        return logits


if __name__ == "__main__":
    model = MSNCVGA(
        input_channels=8,
        num_classes=6,
        input_length=500,
        batch_size=32,
    )
    sample = torch.randn(32, 8, 500)
    output = model(sample)
    print(output.shape)
