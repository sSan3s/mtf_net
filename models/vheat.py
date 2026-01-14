"""
vHeat Backbone for MTF-Net

vHeat (Visual Heat Conduction) backbone with pretrained ImageNet weights.
Based on the official vHeat implementation.

Channel structure for vHeat-Small: [96, 192, 384, 768]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
from functools import partial


class MLP(nn.Module):
    """MLP module matching vHeat checkpoint structure."""

    def __init__(self, dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        # Use named submodules to match checkpoint keys: fc1, fc2
        self.fc1 = nn.Conv2d(dim, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        return x


class HeatBlock(nn.Module):
    """
    Heat Diffusion Block - Core building block of vHeat.

    Contains:
    - LayerNorm
    - Heat Operator (with dwconv, linear, frequency-domain processing)
    - MLP
    - Residual connections with learnable gamma
    """

    def __init__(
        self,
        dim: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.dim = dim

        # Learnable scaling factors
        self.gamma1 = nn.Parameter(torch.ones(dim) * 1e-6)
        self.gamma2 = nn.Parameter(torch.ones(dim) * 1e-6)

        # Norm layers
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        # Heat operator
        self.op = HeatOperator(dim)

        # MLP - use named module to match checkpoint
        self.mlp = MLP(dim, mlp_ratio)

        # Drop path (stochastic depth)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x: torch.Tensor, freq_embed: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, C, H, W = x.shape

        # First residual block (Heat operator)
        x_norm = x.permute(0, 2, 3, 1)  # B, H, W, C
        x_norm = self.norm1(x_norm)
        x_norm = x_norm.permute(0, 3, 1, 2)  # B, C, H, W

        x = x + self.drop_path(self.gamma1.view(1, -1, 1, 1) * self.op(x_norm, freq_embed))

        # Second residual block (MLP)
        x_norm = x.permute(0, 2, 3, 1)
        x_norm = self.norm2(x_norm)
        x_norm = x_norm.permute(0, 3, 1, 2)

        x = x + self.drop_path(self.gamma2.view(1, -1, 1, 1) * self.mlp(x_norm))

        return x


class HeatOperator(nn.Module):
    """
    Heat Operator - Performs heat diffusion in frequency domain.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

        # Depthwise convolution for local features
        self.dwconv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)

        # Linear projection
        self.linear = nn.Linear(dim, dim * 2)

        # Output normalization and projection
        self.out_norm = nn.LayerNorm(dim)
        self.out_linear = nn.Linear(dim, dim)

        # Key projection for heat conduction
        self.to_k = nn.Sequential(
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor, freq_embed: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, C, H, W = x.shape

        # Local features via dwconv
        local_feat = self.dwconv(x)

        # Reshape for linear
        x_flat = x.permute(0, 2, 3, 1)  # B, H, W, C

        # Project to get value and gate
        proj = self.linear(x_flat)  # B, H, W, 2C
        v, g = proj.chunk(2, dim=-1)  # Each: B, H, W, C

        # Apply gating
        out = v * F.silu(g)

        # Heat conduction with frequency embedding
        if freq_embed is not None:
            k = self.to_k(freq_embed)  # H, W, C
            # Heat diffusion in frequency domain
            out = out * k.unsqueeze(0)

        # Output projection
        out = self.out_norm(out)
        out = self.out_linear(out)

        # Reshape back
        out = out.permute(0, 3, 1, 2)  # B, C, H, W

        # Combine with local features
        out = out + local_feat

        return out


class PatchEmbed(nn.Module):
    """
    Patch Embedding using overlapping convolutions.
    Matches checkpoint structure: norm1 = [Identity, BatchNorm], norm2 = [Identity, BatchNorm]
    """

    def __init__(self, in_channels: int = 3, embed_dim: int = 96):
        super().__init__()

        # Two-stage conv for patch embedding
        self.conv1 = nn.Conv2d(in_channels, embed_dim // 2, 3, stride=2, padding=1)
        # norm1 is Sequential with [0]=Identity, [1]=BatchNorm to match checkpoint keys
        self.norm1 = nn.Sequential(
            nn.Identity(),
            nn.BatchNorm2d(embed_dim // 2),
        )

        self.conv2 = nn.Conv2d(embed_dim // 2, embed_dim, 3, stride=2, padding=1)
        # norm2 is Sequential with [0]=Identity, [1]=BatchNorm
        self.norm2 = nn.Sequential(
            nn.Identity(),
            nn.BatchNorm2d(embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.norm1(x)
        x = F.gelu(x)

        x = self.conv2(x)
        x = self.norm2(x)

        return x


class Downsample(nn.Sequential):
    """
    Downsample layer between stages.
    Inherits from Sequential to match checkpoint keys: 0=Conv, 1=BatchNorm
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__(
            nn.Conv2d(in_dim, out_dim, 3, stride=2, padding=1),
            nn.BatchNorm2d(out_dim)
        )


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample."""

    def __init__(self, drop_prob: float = 0.):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0. or not self.training:
            return x

        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        output = x.div(keep_prob) * random_tensor
        return output


class VHeatBackbone(nn.Module):
    """
    vHeat Backbone for feature extraction.

    Outputs multi-scale features at 4 stages.

    Args:
        in_channels: Input image channels (default: 3)
        embed_dim: Base embedding dimension (default: 96 for vHeat-Small)
        depths: Number of blocks at each stage (default: [2, 2, 18, 2] for Small)
        mlp_ratio: MLP expansion ratio
        drop_path_rate: Stochastic depth rate
    """

    def __init__(
        self,
        in_channels: int = 3,
        embed_dim: int = 96,
        depths: Tuple[int, ...] = (2, 2, 18, 2),
        mlp_ratio: float = 4.0,
        drop_path_rate: float = 0.1,
    ):
        super().__init__()

        self.num_stages = len(depths)
        self.embed_dim = embed_dim

        # Channel dimensions at each stage
        self.dims = [embed_dim * (2 ** i) for i in range(self.num_stages)]
        # [96, 192, 384, 768] for vHeat-Small

        # Patch embedding
        self.patch_embed = PatchEmbed(in_channels, embed_dim)

        # Frequency embeddings for each stage (learnable)
        self.freq_embed = nn.ParameterList()
        for i, dim in enumerate(self.dims):
            # Spatial size halves each stage (starting from input/4 due to patch_embed)
            h = w = 56 // (2 ** i)  # Assuming 224 input
            freq = nn.Parameter(torch.zeros(h, w, dim))
            nn.init.trunc_normal_(freq, std=0.02)
            self.freq_embed.append(freq)

        # Build stages
        self.layers = nn.ModuleList()

        # Stochastic depth decay rule
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        cur = 0
        for i, depth in enumerate(depths):
            dim = self.dims[i]

            # Blocks for this stage
            blocks = nn.ModuleList([
                HeatBlock(
                    dim=dim,
                    mlp_ratio=mlp_ratio,
                    drop_path=dpr[cur + j],
                )
                for j in range(depth)
            ])

            # Add downsample if not last stage
            if i < self.num_stages - 1:
                downsample = Downsample(dim, self.dims[i + 1])
                stage = nn.ModuleList([*blocks, downsample])
            else:
                stage = blocks

            self.layers.append(stage)
            cur += depth

        # Final norms for each stage output
        self.norms = nn.ModuleList([
            nn.LayerNorm(dim) for dim in self.dims
        ])

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """
        Forward pass returning multi-scale features.

        Args:
            x: Input tensor [B, 3, H, W]

        Returns:
            Tuple of features at each stage:
            - Stage 0: [B, 96, H/4, W/4]
            - Stage 1: [B, 192, H/8, W/8]
            - Stage 2: [B, 384, H/16, W/16]
            - Stage 3: [B, 768, H/32, W/32]
        """
        # Patch embedding: [B, 3, H, W] -> [B, 96, H/4, W/4]
        x = self.patch_embed(x)

        features = []

        for i, stage in enumerate(self.layers):
            # Get frequency embedding for this stage
            freq = self.freq_embed[i]

            # Resize frequency embedding if needed (for different input sizes)
            B, C, H, W = x.shape
            if freq.shape[0] != H or freq.shape[1] != W:
                freq = F.interpolate(
                    freq.permute(2, 0, 1).unsqueeze(0),
                    size=(H, W),
                    mode='bilinear',
                    align_corners=False
                ).squeeze(0).permute(1, 2, 0)

            # Process blocks
            if i < self.num_stages - 1:
                # All blocks except last (downsample)
                for block in stage[:-1]:
                    x = block(x, freq)

                # Save feature before downsample
                x_norm = x.permute(0, 2, 3, 1)
                x_norm = self.norms[i](x_norm)
                x_norm = x_norm.permute(0, 3, 1, 2)
                features.append(x_norm)

                # Downsample
                x = stage[-1](x)
            else:
                # Last stage - no downsample
                for block in stage:
                    x = block(x, freq)

                x_norm = x.permute(0, 2, 3, 1)
                x_norm = self.norms[i](x_norm)
                x_norm = x_norm.permute(0, 3, 1, 2)
                features.append(x_norm)

        return tuple(features)

    def load_pretrained(self, checkpoint_path: str, strict: bool = False):
        """
        Load pretrained weights from checkpoint.

        Args:
            checkpoint_path: Path to .pth file
            strict: Whether to strictly enforce matching keys
        """
        # Use weights_only=False for compatibility with checkpoints containing config
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

        # Handle different checkpoint formats
        if 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        # Load weights
        missing, unexpected = self.load_state_dict(state_dict, strict=strict)

        if missing:
            print(f"Missing keys: {len(missing)}")
            for k in missing[:10]:
                print(f"  {k}")
            if len(missing) > 10:
                print(f"  ... and {len(missing) - 10} more")

        if unexpected:
            print(f"Unexpected keys: {len(unexpected)}")
            for k in unexpected[:10]:
                print(f"  {k}")
            if len(unexpected) > 10:
                print(f"  ... and {len(unexpected) - 10} more")

        print(f"Loaded pretrained weights from {checkpoint_path}")

        return missing, unexpected


def vheat_small(pretrained_path: Optional[str] = None) -> VHeatBackbone:
    """
    Create vHeat-Small backbone.

    Args:
        pretrained_path: Path to pretrained weights (optional)

    Returns:
        VHeatBackbone model
    """
    model = VHeatBackbone(
        in_channels=3,
        embed_dim=96,
        depths=(2, 2, 18, 2),
        mlp_ratio=4.0,
        drop_path_rate=0.1,
    )

    if pretrained_path:
        model.load_pretrained(pretrained_path)

    return model


if __name__ == "__main__":
    # Test vHeat backbone
    print("Testing vHeat-Small backbone...")

    model = vheat_small()

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # Test forward pass
    x = torch.randn(2, 3, 384, 384)
    features = model(x)

    print("\nFeature shapes:")
    for i, f in enumerate(features):
        print(f"  Stage {i}: {f.shape}")

    print("\nExpected channel dimensions:", model.dims)