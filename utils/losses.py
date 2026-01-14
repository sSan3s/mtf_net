"""
Loss Functions for Mirror Segmentation

Includes:
- Binary Cross-Entropy Loss
- Dice Loss
- IoU Loss
- Edge-Aware Loss
- Combined MTF-Net Loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class DiceLoss(nn.Module):
    """
    Dice Loss for binary segmentation (expects probabilities).

    Dice = 2 * |A ∩ B| / (|A| + |B|)
    Loss = 1 - Dice
    """

    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred: Predicted probabilities [B, 1, H, W], values in [0, 1]
            target: Ground truth mask [B, 1, H, W]
        """
        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)

        intersection = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return (1 - dice).mean()


class DiceLossWithLogits(nn.Module):
    """
    Dice Loss that accepts logits (applies sigmoid internally).
    More numerically stable for training.
    """

    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(
        self,
        pred_logits: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred_logits: Predicted logits [B, 1, H, W]
            target: Ground truth mask [B, 1, H, W]
        """
        pred = torch.sigmoid(pred_logits)

        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)

        intersection = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return (1 - dice).mean()


class IoULoss(nn.Module):
    """
    IoU (Jaccard) Loss for binary segmentation (expects probabilities).

    IoU = |A ∩ B| / |A ∪ B|
    Loss = 1 - IoU
    """

    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)

        intersection = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1) - intersection

        iou = (intersection + self.smooth) / (union + self.smooth)
        return (1 - iou).mean()


class IoULossWithLogits(nn.Module):
    """
    IoU Loss that accepts logits (applies sigmoid internally).
    """

    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(
        self,
        pred_logits: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        pred = torch.sigmoid(pred_logits)

        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)

        intersection = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1) - intersection

        iou = (intersection + self.smooth) / (union + self.smooth)
        return (1 - iou).mean()


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.

    FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        # Clamp for numerical stability
        pred = torch.clamp(pred, 1e-7, 1 - 1e-7)

        # Compute focal weight
        pt = pred * target + (1 - pred) * (1 - target)
        focal_weight = (1 - pt) ** self.gamma

        # Compute BCE
        bce = -target * torch.log(pred) - (1 - target) * torch.log(1 - pred)

        # Apply alpha weighting
        alpha_weight = target * self.alpha + (1 - target) * (1 - self.alpha)

        focal_loss = alpha_weight * focal_weight * bce
        return focal_loss.mean()


class EdgeAwareLoss(nn.Module):
    """
    Edge-Aware Loss (expects probabilities).
    """

    def __init__(self, edge_weight: float = 5.0):
        super().__init__()
        self.edge_weight = edge_weight

        sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def compute_edges(self, mask: torch.Tensor) -> torch.Tensor:
        mask_padded = F.pad(mask, (1, 1, 1, 1), mode='reflect')
        grad_x = F.conv2d(mask_padded, self.sobel_x)
        grad_y = F.conv2d(mask_padded, self.sobel_y)
        edges = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
        return (edges > 0.1).float()

    def forward(self, pred: torch.Tensor, target: torch.Tensor, edge_gt: Optional[torch.Tensor] = None) -> torch.Tensor:
        edges = edge_gt if edge_gt is not None else self.compute_edges(target)
        weight_map = 1.0 + self.edge_weight * edges
        pred_clamped = torch.clamp(pred, 1e-7, 1 - 1e-7)
        bce = -target * torch.log(pred_clamped) - (1 - target) * torch.log(1 - pred_clamped)
        return (bce * weight_map).mean()


class EdgeAwareLossWithLogits(nn.Module):
    """
    Edge-Aware Loss using F.binary_cross_entropy_with_logits.

    Numerically stable and AMP-compatible.
    Expects LOGITS as input.
    """

    def __init__(self, edge_weight: float = 10.0):  # Increased for sharper boundaries
        super().__init__()
        self.edge_weight = edge_weight

        # Sobel kernels for edge detection
        sobel_x = torch.tensor([
            [-1., 0., 1.],
            [-2., 0., 2.],
            [-1., 0., 1.]
        ]).view(1, 1, 3, 3)

        sobel_y = torch.tensor([
            [-1., -2., -1.],
            [0., 0., 0.],
            [1., 2., 1.]
        ]).view(1, 1, 3, 3)

        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def compute_edges(self, mask: torch.Tensor) -> torch.Tensor:
        """Compute edge map using Sobel operator."""
        mask_padded = F.pad(mask, (1, 1, 1, 1), mode='reflect')

        grad_x = F.conv2d(mask_padded, self.sobel_x)
        grad_y = F.conv2d(mask_padded, self.sobel_y)

        edges = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
        edges = (edges > 0.1).float()

        return edges

    def forward(
        self,
        pred_logits: torch.Tensor,
        target: torch.Tensor,
        edge_gt: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            pred_logits: Predicted LOGITS [B, 1, H, W]
            target: Ground truth mask [B, 1, H, W]
            edge_gt: Optional ground truth edge map [B, 1, H, W]
        """
        # Compute edges from target if not provided
        if edge_gt is None:
            edges = self.compute_edges(target)
        else:
            edges = edge_gt

        # Create weight map (higher weight at edges for sharper boundaries)
        weight_map = 1.0 + self.edge_weight * edges

        # Use F.binary_cross_entropy_with_logits with per-pixel weights
        # This is numerically stable and AMP-compatible!
        bce_map = F.binary_cross_entropy_with_logits(
            pred_logits, target, reduction='none'
        )

        # Apply edge weights
        weighted_loss = (bce_map * weight_map).mean()

        return weighted_loss


class FocalLossWithLogits(nn.Module):
    """
    Focal Loss that accepts logits.

    FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(
        self,
        pred_logits: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        # Apply sigmoid to get probabilities
        pred = torch.sigmoid(pred_logits)

        # Compute focal weight
        pt = pred * target + (1 - pred) * (1 - target)
        focal_weight = (1 - pt) ** self.gamma

        # Use BCE with logits for numerical stability
        bce = F.binary_cross_entropy_with_logits(pred_logits, target, reduction='none')

        # Apply alpha weighting
        alpha_weight = target * self.alpha + (1 - target) * (1 - self.alpha)

        focal_loss = alpha_weight * focal_weight * bce
        return focal_loss.mean()


class BoundaryLoss(nn.Module):
    """
    Boundary Loss using distance transform.

    Penalizes predictions far from ground truth boundary.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        pred: torch.Tensor,
        dist_map: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred: Predicted mask [B, 1, H, W]
            dist_map: Signed distance transform of GT boundary
        """
        return (pred * dist_map).mean()


class StructureLoss(nn.Module):
    """
    Structure-Aware Loss combining global and local information.

    Based on weighted BCE + IoU for structure preservation.
    Uses manual BCE computation for AMP compatibility.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        # Weighted BCE
        wbce = self._weighted_bce(pred, target)

        # Weighted IoU
        wiou = self._weighted_iou(pred, target)

        return wbce + wiou

    def _weighted_bce(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Clamp for numerical stability
        pred = torch.clamp(pred, 1e-7, 1 - 1e-7)

        # Compute per-sample weights
        pos_weight = (1 - target).sum(dim=(1, 2, 3)) / (target.sum(dim=(1, 2, 3)) + 1e-6)
        pos_weight = pos_weight.view(-1, 1, 1, 1)

        # Manual BCE computation (AMP-safe)
        bce = -pos_weight * target * torch.log(pred) - (1 - target) * torch.log(1 - pred)
        return bce.mean()

    def _weighted_iou(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        smooth: float = 1e-6
    ) -> torch.Tensor:
        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)

        inter = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1) - inter

        iou = (inter + smooth) / (union + smooth)
        return (1 - iou).mean()


class MTFNetLoss(nn.Module):
    """
    Combined Loss for MTF-Net Training.

    IMPORTANT: This loss expects RAW LOGITS (before sigmoid), not probabilities!

    Strategy: BCE primary for location, IoU for structure, Dice disabled.
    Includes auxiliary loss on U_0 (initial heat source) to supervise backbone.
    """

    def __init__(
        self,
        bce_weight: float = 1.0,     # Primary for location
        dice_weight: float = 0.0,    # Disabled - causes instability
        iou_weight: float = 1.5,     # Structure preservation
        edge_weight: float = 1.0,    # Edge refinement
        pos_weight: float = 3.0,     # Strong positive emphasis
        u0_weight: float = 0.5,      # Auxiliary loss on initial heat source
        use_focal: bool = False,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        use_deep_supervision: bool = False
    ):
        super().__init__()

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.edge_weight = edge_weight
        self.iou_weight = iou_weight
        self.u0_weight = u0_weight
        self.use_focal = use_focal
        self.use_deep_supervision = use_deep_supervision

        # Register pos_weight as buffer
        self.register_buffer('pos_weight_tensor', torch.tensor([pos_weight]))

        self.dice_loss = DiceLossWithLogits()
        self.iou_loss = IoULossWithLogits()
        self.edge_loss = EdgeAwareLossWithLogits(edge_weight=3.0)

    def forward(
        self,
        pred_logits: torch.Tensor,
        target: torch.Tensor,
        edge_gt: Optional[torch.Tensor] = None,
        U_0: Optional[torch.Tensor] = None  # Initial heat source for auxiliary loss
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss.
        """
        losses = {}

        # Ensure pred and target have same size
        if pred_logits.shape != target.shape:
            pred_logits = F.interpolate(pred_logits, size=target.shape[2:], mode='bilinear', align_corners=False)

        # BCE Loss with pos_weight
        if self.use_focal:
            bce = FocalLossWithLogits()(pred_logits, target)
        else:
            bce = F.binary_cross_entropy_with_logits(
                pred_logits, target,
                pos_weight=self.pos_weight_tensor
            )
        losses['bce'] = bce

        # Dice Loss (can be disabled via weight=0)
        dice = self.dice_loss(pred_logits, target)
        losses['dice'] = dice

        # IoU Loss - for structure preservation
        iou = self.iou_loss(pred_logits, target)
        losses['iou'] = iou

        # Edge-Aware Loss
        if self.edge_weight > 0:
            edge = self.edge_loss(pred_logits, target, edge_gt)
            losses['edge'] = edge
        else:
            losses['edge'] = torch.tensor(0.0, device=pred_logits.device)

        # U_0 Auxiliary Loss - supervises initial heat source
        if U_0 is not None and self.u0_weight > 0:
            # Resize U_0 to match target
            if U_0.shape[-2:] != target.shape[-2:]:
                U_0_resized = F.interpolate(U_0, size=target.shape[-2:], mode='bilinear', align_corners=False)
            else:
                U_0_resized = U_0

            # U_0 is already sigmoid-applied (from MIC), so use BCE directly
            u0_loss = F.binary_cross_entropy_with_logits(
                U_0_resized, target,
                reduction='mean'
            )
            losses['u0'] = u0_loss
        else:
            losses['u0'] = torch.tensor(0.0, device=pred_logits.device)

        # Deep supervision (optional)
        losses['deep_supervision'] = torch.tensor(0.0, device=pred_logits.device)

        # Total loss
        total = (
            self.bce_weight * losses['bce'] +
            self.dice_weight * losses['dice'] +
            self.iou_weight * losses['iou'] +
            self.edge_weight * losses['edge'] +
            self.u0_weight * losses['u0']
        )
        losses['total'] = total

        return losses


class ThermalConsistencyLoss(nn.Module):
    """
    Thermal Consistency Loss for MTF diffusion.

    Ensures that the thermal diffusion process converges smoothly
    and maintains physical plausibility.
    """

    def __init__(self, smoothness_weight: float = 0.1):
        super().__init__()
        self.smoothness_weight = smoothness_weight

    def forward(
        self,
        diffusion_history: list,
        k_mtf: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            diffusion_history: List of U_t at each iteration
            k_mtf: Thermal conductance map
        """
        loss = 0.0

        # Temporal smoothness: consecutive states should be similar
        for i in range(1, len(diffusion_history)):
            diff = diffusion_history[i] - diffusion_history[i-1]
            loss += torch.abs(diff).mean()

        # Spatial smoothness in final state (weighted by k_mtf)
        final_U = diffusion_history[-1]

        # Compute gradients
        grad_x = final_U[:, :, :, 1:] - final_U[:, :, :, :-1]
        grad_y = final_U[:, :, 1:, :] - final_U[:, :, :-1, :]

        # Weight by conductance (high conductance → expect smooth)
        k_x = k_mtf[:, :, :, :-1]
        k_y = k_mtf[:, :, :-1, :]

        spatial_loss = (k_x * torch.abs(grad_x)).mean() + (k_y * torch.abs(grad_y)).mean()

        return self.smoothness_weight * (loss + spatial_loss)


if __name__ == "__main__":
    # Test losses
    print("Testing Loss Functions...")

    batch_size = 4
    H, W = 256, 256

    # Create test data - LOGITS (before sigmoid)
    pred_logits = torch.randn(batch_size, 1, H, W)
    pred_prob = torch.sigmoid(pred_logits)
    target = (torch.rand(batch_size, 1, H, W) > 0.5).float()
    edge_gt = (torch.rand(batch_size, 1, H, W) > 0.8).float()

    # Test individual losses (with logits)
    print("\nIndividual Losses (with logits):")
    print(f"  BCEWithLogitsLoss: {nn.BCEWithLogitsLoss()(pred_logits, target).item():.4f}")
    print(f"  DiceLossWithLogits: {DiceLossWithLogits()(pred_logits, target).item():.4f}")
    print(f"  IoULossWithLogits: {IoULossWithLogits()(pred_logits, target).item():.4f}")
    print(f"  FocalLossWithLogits: {FocalLossWithLogits()(pred_logits, target).item():.4f}")
    print(f"  EdgeAwareLossWithLogits: {EdgeAwareLossWithLogits()(pred_logits, target, edge_gt).item():.4f}")

    # Test individual losses (with probabilities - for backward compatibility)
    print("\nIndividual Losses (with probabilities):")
    print(f"  DiceLoss: {DiceLoss()(pred_prob, target).item():.4f}")
    print(f"  IoULoss: {IoULoss()(pred_prob, target).item():.4f}")

    # Test combined loss (expects LOGITS!)
    print("\nMTFNet Combined Loss (with logits + pos_weight):")
    criterion = MTFNetLoss(
        bce_weight=1.0,
        dice_weight=0.5,
        edge_weight=1.0,
        iou_weight=1.0,
        pos_weight=5.0  # For class imbalance
    )

    losses = criterion(pred_logits, target, edge_gt)
    for name, value in losses.items():
        print(f"  {name}: {value.item():.4f}")

    # Test with perfect prediction (logits that give prob close to target)
    print("\nPerfect Prediction Losses:")
    # Create logits that will produce near-perfect predictions
    perfect_logits = torch.where(target > 0.5,
                                  torch.tensor(10.0),  # High logit for positive
                                  torch.tensor(-10.0))  # Low logit for negative
    perfect_losses = criterion(perfect_logits, target, edge_gt)
    for name, value in perfect_losses.items():
        print(f"  {name}: {value.item():.6f}")

    print("\nLoss functions test passed!")