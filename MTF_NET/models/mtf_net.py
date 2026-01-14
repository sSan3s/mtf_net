"""
MTF-Net (Mirror-Thermal Fusion Network)
Core model implementation for thermal diffusion-based mirror segmentation.

Key Innovation: Adaptive Thermal Conductance module that regulates
energy flow based on symmetry (SAAM) and depth discontinuity (∇D).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict


class AdaptiveThermalConductance(nn.Module):
    """
    Adaptive Thermal Conductance Module (k_MTF)

    Implements the core equation:
    k_MTF = k_FVE * (1 + α * SAAM) * exp(-β * |∇D|)

    - SAAM: Enhances conductance at symmetric regions
    - |∇D|: Acts as barrier, reducing conductance at depth discontinuities

    α and β are learnable parameters to adapt to dataset characteristics.
    Uses softplus to ensure β stays above minimum threshold (gradient-friendly).
    """

    def __init__(
        self,
        k_fve: float = 1.0,
        alpha_init: float = 5.0,
        beta_init: float = 2.0,  # Higher initial value
        learnable: bool = True
    ):
        super().__init__()
        self.k_fve = k_fve

        # Make alpha and beta learnable by default
        if learnable:
            self.alpha = nn.Parameter(torch.tensor(alpha_init))
            # Store raw beta, will apply softplus + offset in forward
            # Initialize so that softplus(beta_raw) + 1.0 ≈ beta_init
            beta_raw_init = beta_init - 1.0  # softplus(1.0) ≈ 1.31, close enough
            self.beta_raw = nn.Parameter(torch.tensor(beta_raw_init))
        else:
            self.register_buffer('alpha', torch.tensor(alpha_init))
            self.register_buffer('beta_raw', torch.tensor(beta_init - 1.0))

    def forward(self, saam: torch.Tensor, depth_gradient: torch.Tensor) -> torch.Tensor:
        # Alpha: simple clamp
        alpha = torch.clamp(self.alpha, 2.0, 20.0)

        # Beta: softplus + offset ensures beta > 1.0 always (gradient-friendly)
        beta = F.softplus(self.beta_raw) + 1.0
        beta = torch.clamp(beta, max=10.0)  # Upper bound only

        symmetry_term = 1.0 + alpha * saam
        barrier_term = torch.exp(-beta * depth_gradient)
        k_mtf = self.k_fve * symmetry_term * barrier_term
        return k_mtf

    def get_params(self) -> Dict[str, float]:
        """Return current alpha and beta values for logging."""
        alpha_val = torch.clamp(self.alpha, 2.0, 20.0).item()
        beta_val = (F.softplus(self.beta_raw) + 1.0).item()
        return {
            'alpha': alpha_val,
            'beta': beta_val
        }


class MTFDiffusion(nn.Module):
    """
    MTF Thermal Diffusion Layer

    Models mirror segmentation as thermal equilibrium process.
    U_{t+1} = U_t + dt * k_MTF * ∇²U_t
    """

    def __init__(
        self,
        num_iterations: int = 5,
        dt: float = 0.1,
        use_learned_refinement: bool = True,
        learnable_conductance: bool = True  # New parameter
    ):
        super().__init__()
        self.num_iterations = num_iterations
        self.dt = dt

        # Laplacian kernel
        laplacian_kernel = torch.tensor([
            [0.0,  1.0, 0.0],
            [1.0, -4.0, 1.0],
            [0.0,  1.0, 0.0]
        ]).view(1, 1, 3, 3)
        self.register_buffer('laplacian_kernel', laplacian_kernel)

        # Learnable thermal conductance parameters
        self.thermal_conductance = AdaptiveThermalConductance(
            k_fve=1.0, alpha_init=5.0, beta_init=1.0,
            learnable=learnable_conductance
        )

        self.use_learned_refinement = use_learned_refinement
        if use_learned_refinement:
            self.refinement = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 1, kernel_size=3, padding=1),
            )

    def compute_laplacian(self, U: torch.Tensor) -> torch.Tensor:
        U_padded = F.pad(U, (1, 1, 1, 1), mode='reflect')
        return F.conv2d(U_padded, self.laplacian_kernel)

    def diffusion_step(self, U: torch.Tensor, k_mtf: torch.Tensor) -> torch.Tensor:
        laplacian_U = self.compute_laplacian(U)
        U_next = U + self.dt * k_mtf * laplacian_U
        return torch.clamp(U_next, 0.0, 1.0)

    def forward(
        self,
        U_0: torch.Tensor,
        saam: torch.Tensor,
        depth_gradient: torch.Tensor,
        return_intermediate: bool = False
    ) -> torch.Tensor:
        k_mtf = self.thermal_conductance(saam, depth_gradient)

        # Clamp k_mtf to prevent instability
        k_mtf = torch.clamp(k_mtf, 0.0, 10.0)

        U = U_0
        intermediates = [U_0] if return_intermediate else None

        for t in range(self.num_iterations):
            U = self.diffusion_step(U, k_mtf)
            # Handle NaN during diffusion
            U = torch.nan_to_num(U, nan=0.0)
            if return_intermediate:
                intermediates.append(U)

        if self.use_learned_refinement:
            U = U + self.refinement(U)
            U = torch.clamp(U, 0.0, 1.0)

        # Final NaN check
        U = torch.nan_to_num(U, nan=0.0)

        if return_intermediate:
            return U, intermediates
        return U


class DepthGradientModule(nn.Module):
    """Depth Gradient Module (Barrier) - computes |∇D|"""

    def __init__(self, in_channels: int = 64):
        super().__init__()
        self.depth_proj = nn.Conv2d(in_channels, 1, kernel_size=1)

        sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def forward(self, depth_features: torch.Tensor) -> torch.Tensor:
        D = self.depth_proj(depth_features)
        D_padded = F.pad(D, (1, 1, 1, 1), mode='reflect')
        grad_x = F.conv2d(D_padded, self.sobel_x)
        grad_y = F.conv2d(D_padded, self.sobel_y)
        grad_magnitude = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)

        # Per-sample normalization to avoid batch-wide issues
        B = grad_magnitude.shape[0]
        grad_magnitude_flat = grad_magnitude.view(B, -1)
        max_vals = grad_magnitude_flat.max(dim=1, keepdim=True)[0].view(B, 1, 1, 1)

        # Safe normalization
        normalized = grad_magnitude / (max_vals + 1e-8)

        # Clamp to valid range and handle NaN
        normalized = torch.clamp(normalized, 0.0, 1.0)
        normalized = torch.nan_to_num(normalized, nan=0.0)

        return normalized


class SymmetryAttentionModule(nn.Module):
    """Symmetry-Aware Attention Module (SAAM) - Bridge"""

    def __init__(self, in_channels: int = 64):
        super().__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, kernel_size=1)

        self.output_proj = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Sigmoid()
        )
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        B, C, H, W = features.shape

        Q = self.query_conv(features).view(B, -1, H * W)
        K = self.key_conv(features).view(B, -1, H * W)
        V = self.value_conv(features).view(B, -1, H * W)

        K_flipped = K.view(B, -1, H, W).flip(dims=[-1]).view(B, -1, H * W)

        attention = torch.bmm(Q.transpose(1, 2), K_flipped)
        attention = F.softmax(attention / (C ** 0.5), dim=-1)

        out = torch.bmm(V, attention.transpose(1, 2)).view(B, C, H, W)
        out = self.gamma * out + features

        return self.output_proj(out)


class MirrorIntensityContrastModule(nn.Module):
    """Mirror Intensity Contrast Module (MIC) - Heat Source"""

    def __init__(self, in_channels: int = 64):
        super().__init__()
        self.contrast_encoder = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.contrast_encoder(features)


class CCDDecoder(nn.Module):
    """Cascaded Context Decoder (CCD)"""

    def __init__(
        self,
        in_channels_list: Tuple[int, ...] = (64, 128, 256, 512),
        out_channels: int = 64
    ):
        super().__init__()
        self.num_stages = len(in_channels_list)

        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_ch, out_channels, kernel_size=1)
            for in_ch in in_channels_list
        ])

        self.fusion_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
            for _ in range(self.num_stages - 1)
        ])

        # Output raw logits (NO Sigmoid here!)
        self.output_head = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, 1, kernel_size=1)
            # Sigmoid removed - will be applied in loss or during inference
        )

        # Initialize output layer with small positive bias
        # This prevents all-negative logits at start of training
        self._init_output_bias()

    def _init_output_bias(self):
        """Initialize output layer to prevent collapse to all-zeros."""
        for m in self.output_head.modules():
            if isinstance(m, nn.Conv2d) and m.out_channels == 1:
                # Small positive bias to encourage initial predictions > 0.5
                nn.init.constant_(m.bias, 0.1)
                # Xavier initialization for weights
                nn.init.xavier_uniform_(m.weight)

    def forward(
        self,
        encoder_features: Tuple[torch.Tensor, ...],
        diffusion_output: torch.Tensor
    ) -> torch.Tensor:
        features = [self.lateral_convs[i](encoder_features[i]) for i in range(self.num_stages)]

        out = features[-1]
        for i in range(self.num_stages - 2, -1, -1):
            out = F.interpolate(out, size=features[i].shape[2:], mode='bilinear', align_corners=False)
            out = out + features[i]
            out = self.fusion_convs[i](out)

        diffusion_resized = F.interpolate(diffusion_output, size=out.shape[2:], mode='bilinear', align_corners=False)
        out = out * (1 + diffusion_resized)

        return self.output_head(out)


class MTFNet(nn.Module):
    """
    MTF-Net (Mirror-Thermal Fusion Network)

    Complete architecture for mirror segmentation using thermal diffusion.
    Supports pretrained vHeat backbone for better feature extraction.

    Channel structure:
    - vHeat-Small: [96, 192, 384, 768]
    - Simple encoder: [64, 128, 256, 512] (default)
    """

    def __init__(
        self,
        backbone_channels: Tuple[int, ...] = (96, 192, 384, 768),  # vHeat-Small
        diffusion_iterations: int = 3,
        diffusion_dt: float = 0.1,
        use_pretrained: bool = True,
        pretrained_path: Optional[str] = None,  # Path to vHeat weights
        logit_scale: float = 1.0  # Scale factor for output logits (helps with confidence)
    ):
        super().__init__()
        self.use_pretrained = use_pretrained
        self.backbone_channels = backbone_channels
        self.logit_scale = logit_scale

        # RGB Encoder
        if use_pretrained:
            from .vheat import vheat_small
            self.rgb_encoder = vheat_small(pretrained_path=pretrained_path)
            # vHeat outputs [96, 192, 384, 768]
            actual_channels = (96, 192, 384, 768)
        else:
            self.rgb_encoder = self._build_encoder(3, backbone_channels)
            actual_channels = backbone_channels

        # Depth encoder (always simple encoder, 1 channel input)
        self.depth_encoder = self._build_encoder(1, actual_channels)

        # Core modules - use actual output channels
        self.mic = MirrorIntensityContrastModule(in_channels=actual_channels[-1])
        self.saam = SymmetryAttentionModule(in_channels=actual_channels[-1])
        self.depth_gradient = DepthGradientModule(in_channels=actual_channels[-1])

        # Thermal diffusion
        self.mtf_diffusion = MTFDiffusion(
            num_iterations=diffusion_iterations,
            dt=diffusion_dt,
            use_learned_refinement=True
        )

        # Decoder - use actual channels
        self.decoder = CCDDecoder(in_channels_list=actual_channels, out_channels=64)

    def _build_encoder(self, in_channels: int, channels: Tuple[int, ...]) -> nn.ModuleList:
        """Build simple CNN encoder."""
        encoder = nn.ModuleList()
        prev_ch = in_channels
        for ch in channels:
            encoder.append(nn.Sequential(
                nn.Conv2d(prev_ch, ch, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(ch, ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(ch),
                nn.ReLU(inplace=True)
            ))
            prev_ch = ch
        return encoder

    def encode(self, x: torch.Tensor, encoder) -> Tuple[torch.Tensor, ...]:
        """Encode input through backbone."""
        if isinstance(encoder, nn.ModuleList):
            # Simple encoder
            features = []
            for stage in encoder:
                x = stage(x)
                features.append(x)
            return tuple(features)
        else:
            # vHeat backbone - returns tuple directly
            return encoder(x)

    def forward(
        self,
        rgb: torch.Tensor,
        depth: Optional[torch.Tensor] = None,
        return_intermediates: bool = False
    ) -> Dict[str, torch.Tensor]:
        B, _, H, W = rgb.shape

        if depth is None:
            depth = torch.zeros(B, 1, H, W, device=rgb.device, dtype=rgb.dtype)

        # Encode
        rgb_features = self.encode(rgb, self.rgb_encoder)
        depth_features = self.encode(depth, self.depth_encoder)

        rgb_deep = rgb_features[-1]
        depth_deep = depth_features[-1]

        # Generate components
        U_0 = self.mic(rgb_deep)
        saam = self.saam(rgb_deep)
        depth_grad = self.depth_gradient(depth_deep)

        # Resize depth_grad to match saam size (vHeat has different spatial size)
        if depth_grad.shape[-2:] != saam.shape[-2:]:
            depth_grad = F.interpolate(depth_grad, size=saam.shape[-2:], mode='bilinear', align_corners=False)

        # Thermal diffusion
        if return_intermediates:
            U_t, diffusion_history = self.mtf_diffusion(U_0, saam, depth_grad, return_intermediate=True)
        else:
            U_t = self.mtf_diffusion(U_0, saam, depth_grad)

        # Upsample and decode
        U_t_upsampled = F.interpolate(U_t, size=(H // 2, W // 2), mode='bilinear', align_corners=False)
        logits = self.decoder(rgb_features, U_t_upsampled)
        logits = F.interpolate(logits, size=(H, W), mode='bilinear', align_corners=False)

        # Apply logit scaling to boost confidence
        if self.logit_scale != 1.0:
            logits = logits * self.logit_scale

        # Output: logits for training, prob for inference/metrics
        # Always include U_0 for auxiliary loss
        output = {
            'logits': logits,                    # Raw logits for loss computation
            'mask': torch.sigmoid(logits),       # Probabilities for metrics/visualization
            'U_0': U_0                           # Initial heat source for auxiliary loss
        }

        if return_intermediates:
            k_mtf = self.mtf_diffusion.thermal_conductance(saam, depth_grad)
            output.update({
                'U_t': U_t, 'k_mtf': k_mtf,
                'saam': saam, 'depth_grad': depth_grad,
                'diffusion_history': diffusion_history
            })

        return output


if __name__ == "__main__":
    # Quick test
    model = MTFNet()
    x = torch.randn(2, 3, 256, 256)
    d = torch.randn(2, 1, 256, 256)
    out = model(x, d)
    print(f"Output mask shape: {out['mask'].shape}")
    print("MTF-Net test passed!")