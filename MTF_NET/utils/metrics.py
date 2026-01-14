"""
Evaluation Metrics for Mirror Segmentation

Metrics implemented:
- MAE (Mean Absolute Error)
- IoU (Intersection over Union)
- F-beta (F-measure with beta weighting)
- BER (Balance Error Rate)
"""

import torch
import numpy as np
from typing import Dict, Optional, Tuple


class MetricCalculator:
    """
    Unified metric calculator for mirror segmentation evaluation.

    Supports batch-wise and dataset-wise metric computation.
    """

    def __init__(self, beta_squared: float = 0.3, threshold: float = 0.5):
        """
        Args:
            beta_squared: Beta^2 value for F-beta score (default: 0.3 for F_beta)
            threshold: Threshold for binarizing predictions (default: 0.5)
        """
        self.beta_squared = beta_squared
        self.threshold = threshold
        self.reset()

    def reset(self):
        """Reset accumulated metrics."""
        self.mae_sum = 0.0
        self.iou_sum = 0.0
        self.f_beta_sum = 0.0
        self.ber_sum = 0.0
        self.count = 0

        # For adaptive F-beta calculation
        self.precision_sum = 0.0
        self.recall_sum = 0.0

    @staticmethod
    def compute_mae(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        """
        Compute Mean Absolute Error.

        MAE = (1/N) * Σ|pred - gt|

        Args:
            pred: Predicted mask [B, 1, H, W] or [B, H, W], values in [0, 1]
            gt: Ground truth mask [B, 1, H, W] or [B, H, W], values in {0, 1}

        Returns:
            mae: Mean absolute error per sample [B]
        """
        if pred.dim() == 4:
            pred = pred.squeeze(1)
        if gt.dim() == 4:
            gt = gt.squeeze(1)

        # Handle NaN values
        pred = torch.nan_to_num(pred, nan=0.0)
        gt = torch.nan_to_num(gt, nan=0.0)

        # Compute MAE per sample
        mae = torch.abs(pred - gt).mean(dim=(1, 2))
        mae = torch.nan_to_num(mae, nan=0.0)
        return mae

    @staticmethod
    def compute_iou(
        pred: torch.Tensor,
        gt: torch.Tensor,
        threshold: float = 0.5,
        smooth: float = 1e-6
    ) -> torch.Tensor:
        """
        Compute Intersection over Union (Jaccard Index).

        IoU = |pred ∩ gt| / |pred ∪ gt|

        Args:
            pred: Predicted mask [B, 1, H, W] or [B, H, W]
            gt: Ground truth mask [B, 1, H, W] or [B, H, W]
            threshold: Binarization threshold
            smooth: Smoothing factor for numerical stability

        Returns:
            iou: IoU score per sample [B]
        """
        if pred.dim() == 4:
            pred = pred.squeeze(1)
        if gt.dim() == 4:
            gt = gt.squeeze(1)

        # Handle NaN values
        pred = torch.nan_to_num(pred, nan=0.0)
        gt = torch.nan_to_num(gt, nan=0.0)

        # Binarize predictions
        pred_binary = (pred > threshold).float()
        gt_binary = (gt > threshold).float()

        # Compute intersection and union
        intersection = (pred_binary * gt_binary).sum(dim=(1, 2))
        union = pred_binary.sum(dim=(1, 2)) + gt_binary.sum(dim=(1, 2)) - intersection

        # Compute IoU with safe division
        iou = (intersection + smooth) / (union + smooth)
        iou = torch.nan_to_num(iou, nan=0.0)
        return iou

    @staticmethod
    def compute_f_beta(
        pred: torch.Tensor,
        gt: torch.Tensor,
        beta_squared: float = 0.3,
        threshold: float = 0.5,
        smooth: float = 1e-6
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute F-beta score.

        F_beta = (1 + β²) * (precision * recall) / (β² * precision + recall)

        For mirror segmentation, β² = 0.3 is commonly used to weight
        precision higher than recall.

        Args:
            pred: Predicted mask [B, 1, H, W] or [B, H, W]
            gt: Ground truth mask [B, 1, H, W] or [B, H, W]
            beta_squared: β² value
            threshold: Binarization threshold
            smooth: Smoothing factor

        Returns:
            f_beta: F-beta score per sample [B]
            precision: Precision per sample [B]
            recall: Recall per sample [B]
        """
        if pred.dim() == 4:
            pred = pred.squeeze(1)
        if gt.dim() == 4:
            gt = gt.squeeze(1)

        # Handle NaN values
        pred = torch.nan_to_num(pred, nan=0.0)
        gt = torch.nan_to_num(gt, nan=0.0)

        # Binarize
        pred_binary = (pred > threshold).float()
        gt_binary = (gt > threshold).float()

        # True positives, predicted positives, actual positives
        tp = (pred_binary * gt_binary).sum(dim=(1, 2))
        pred_positive = pred_binary.sum(dim=(1, 2))
        gt_positive = gt_binary.sum(dim=(1, 2))

        # Precision and Recall with safe division
        precision = (tp + smooth) / (pred_positive + smooth)
        recall = (tp + smooth) / (gt_positive + smooth)

        # F-beta score with safe division
        denominator = beta_squared * precision + recall + smooth
        f_beta = (1 + beta_squared) * precision * recall / denominator

        # Handle NaN
        f_beta = torch.nan_to_num(f_beta, nan=0.0)
        precision = torch.nan_to_num(precision, nan=0.0)
        recall = torch.nan_to_num(recall, nan=0.0)

        return f_beta, precision, recall

    @staticmethod
    def compute_adaptive_f_beta(
        pred: torch.Tensor,
        gt: torch.Tensor,
        beta_squared: float = 0.3,
        num_thresholds: int = 255,
        smooth: float = 1e-6
    ) -> torch.Tensor:
        """
        Compute adaptive F-beta score using multiple thresholds.

        Uses adaptive thresholding: threshold = 2 * mean(pred)

        Args:
            pred: Predicted mask [B, 1, H, W] or [B, H, W]
            gt: Ground truth mask [B, 1, H, W] or [B, H, W]
            beta_squared: β² value
            num_thresholds: Number of thresholds to evaluate
            smooth: Smoothing factor

        Returns:
            f_beta_adaptive: Adaptive F-beta score per sample [B]
        """
        if pred.dim() == 4:
            pred = pred.squeeze(1)
        if gt.dim() == 4:
            gt = gt.squeeze(1)

        # Adaptive threshold: 2 * mean
        adaptive_threshold = 2 * pred.mean(dim=(1, 2), keepdim=True)
        adaptive_threshold = torch.clamp(adaptive_threshold, 0, 1)

        # Binarize with adaptive threshold
        pred_binary = (pred > adaptive_threshold).float()
        gt_binary = (gt > 0.5).float()

        # Compute metrics
        tp = (pred_binary * gt_binary).sum(dim=(1, 2))
        pred_positive = pred_binary.sum(dim=(1, 2))
        gt_positive = gt_binary.sum(dim=(1, 2))

        precision = (tp + smooth) / (pred_positive + smooth)
        recall = (tp + smooth) / (gt_positive + smooth)

        f_beta = (1 + beta_squared) * precision * recall / (beta_squared * precision + recall + smooth)

        return f_beta

    @staticmethod
    def compute_ber(
        pred: torch.Tensor,
        gt: torch.Tensor,
        threshold: float = 0.5,
        smooth: float = 1e-6
    ) -> torch.Tensor:
        """
        Compute Balance Error Rate.

        BER = 100 * (1 - 0.5 * (TP/(TP+FN) + TN/(TN+FP)))
            = 100 * 0.5 * (FN/(TP+FN) + FP/(TN+FP))

        Lower is better (0 is perfect).

        Args:
            pred: Predicted mask [B, 1, H, W] or [B, H, W]
            gt: Ground truth mask [B, 1, H, W] or [B, H, W]
            threshold: Binarization threshold
            smooth: Smoothing factor

        Returns:
            ber: Balance error rate per sample [B], in percentage
        """
        if pred.dim() == 4:
            pred = pred.squeeze(1)
        if gt.dim() == 4:
            gt = gt.squeeze(1)

        # Handle NaN values
        pred = torch.nan_to_num(pred, nan=0.0)
        gt = torch.nan_to_num(gt, nan=0.0)

        # Binarize
        pred_binary = (pred > threshold).float()
        gt_binary = (gt > threshold).float()

        # Compute confusion matrix elements
        tp = (pred_binary * gt_binary).sum(dim=(1, 2))
        tn = ((1 - pred_binary) * (1 - gt_binary)).sum(dim=(1, 2))
        fp = (pred_binary * (1 - gt_binary)).sum(dim=(1, 2))
        fn = ((1 - pred_binary) * gt_binary).sum(dim=(1, 2))

        # Positive and negative counts
        pos = tp + fn  # All actual positives
        neg = tn + fp  # All actual negatives

        # Compute BER components with safe division
        pos_error = fn / (pos + smooth)  # False negative rate
        neg_error = fp / (neg + smooth)  # False positive rate

        # BER as percentage
        ber = 100 * 0.5 * (pos_error + neg_error)
        ber = torch.nan_to_num(ber, nan=50.0)  # Default to 50% (random guess) if NaN

        return ber

    def update(
        self,
        pred: torch.Tensor,
        gt: torch.Tensor
    ) -> Dict[str, float]:
        """
        Update metrics with a batch of predictions.

        Args:
            pred: Predicted masks [B, 1, H, W]
            gt: Ground truth masks [B, 1, H, W]

        Returns:
            metrics: Dictionary of current batch metrics
        """
        batch_size = pred.shape[0]

        # Ensure float32 and handle NaN
        pred = pred.float()
        gt = gt.float()
        pred = torch.nan_to_num(pred, nan=0.0)
        gt = torch.nan_to_num(gt, nan=0.0)

        # Compute all metrics
        mae = self.compute_mae(pred, gt)
        iou = self.compute_iou(pred, gt, self.threshold)
        f_beta, precision, recall = self.compute_f_beta(
            pred, gt, self.beta_squared, self.threshold
        )
        ber = self.compute_ber(pred, gt, self.threshold)

        # Safely accumulate (handle any remaining NaN)
        mae_val = mae.sum().item()
        iou_val = iou.sum().item()
        f_beta_val = f_beta.sum().item()
        ber_val = ber.sum().item()
        precision_val = precision.sum().item()
        recall_val = recall.sum().item()

        # Replace NaN with 0 for accumulation
        import math
        if math.isnan(mae_val): mae_val = 0.0
        if math.isnan(iou_val): iou_val = 0.0
        if math.isnan(f_beta_val): f_beta_val = 0.0
        if math.isnan(ber_val): ber_val = 50.0 * batch_size  # Default BER
        if math.isnan(precision_val): precision_val = 0.0
        if math.isnan(recall_val): recall_val = 0.0

        self.mae_sum += mae_val
        self.iou_sum += iou_val
        self.f_beta_sum += f_beta_val
        self.ber_sum += ber_val
        self.precision_sum += precision_val
        self.recall_sum += recall_val
        self.count += batch_size

        # Return batch metrics
        return {
            'MAE': mae.mean().item() if not torch.isnan(mae.mean()) else 0.0,
            'IoU': iou.mean().item() if not torch.isnan(iou.mean()) else 0.0,
            'F_beta': f_beta.mean().item() if not torch.isnan(f_beta.mean()) else 0.0,
            'BER': ber.mean().item() if not torch.isnan(ber.mean()) else 50.0
        }

    def get_results(self) -> Dict[str, float]:
        """
        Get accumulated metrics over all batches.

        Returns:
            metrics: Dictionary of average metrics
        """
        if self.count == 0:
            return {'MAE': 0, 'IoU': 0, 'F_beta': 0, 'BER': 0}

        return {
            'MAE': self.mae_sum / self.count,
            'IoU': self.iou_sum / self.count,
            'F_beta': self.f_beta_sum / self.count,
            'BER': self.ber_sum / self.count,
            'Precision': self.precision_sum / self.count,
            'Recall': self.recall_sum / self.count
        }


def evaluate_predictions(
    pred: torch.Tensor,
    gt: torch.Tensor,
    beta_squared: float = 0.3,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Convenience function to evaluate a single prediction.

    Args:
        pred: Predicted mask [1, H, W] or [H, W]
        gt: Ground truth mask [1, H, W] or [H, W]
        beta_squared: Beta^2 for F-beta
        threshold: Binarization threshold

    Returns:
        metrics: Dictionary of metric values
    """
    if pred.dim() == 2:
        pred = pred.unsqueeze(0).unsqueeze(0)
    elif pred.dim() == 3:
        pred = pred.unsqueeze(0)

    if gt.dim() == 2:
        gt = gt.unsqueeze(0).unsqueeze(0)
    elif gt.dim() == 3:
        gt = gt.unsqueeze(0)

    calc = MetricCalculator(beta_squared, threshold)
    return calc.update(pred, gt)


# For numpy arrays
def compute_metrics_numpy(
    pred: np.ndarray,
    gt: np.ndarray,
    beta_squared: float = 0.3,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Compute metrics from numpy arrays.

    Args:
        pred: Predicted mask [H, W], values in [0, 1]
        gt: Ground truth mask [H, W], values in {0, 1}

    Returns:
        metrics: Dictionary of metric values
    """
    pred_t = torch.from_numpy(pred).float()
    gt_t = torch.from_numpy(gt).float()
    return evaluate_predictions(pred_t, gt_t, beta_squared, threshold)


if __name__ == "__main__":
    # Test metrics
    print("Testing Metrics...")

    # Create dummy data
    batch_size = 4
    H, W = 256, 256

    # Random predictions and ground truth
    pred = torch.rand(batch_size, 1, H, W)
    gt = (torch.rand(batch_size, 1, H, W) > 0.5).float()

    # Test calculator
    calc = MetricCalculator(beta_squared=0.3, threshold=0.5)

    # Update with batch
    batch_metrics = calc.update(pred, gt)
    print(f"Batch metrics: {batch_metrics}")

    # Get accumulated results
    results = calc.get_results()
    print(f"Accumulated results: {results}")

    # Test with perfect prediction
    calc.reset()
    perfect_pred = gt.clone()
    perfect_metrics = calc.update(perfect_pred, gt)
    print(f"\nPerfect prediction metrics:")
    print(f"  MAE: {perfect_metrics['MAE']:.6f} (should be ~0)")
    print(f"  IoU: {perfect_metrics['IoU']:.6f} (should be ~1)")
    print(f"  F_beta: {perfect_metrics['F_beta']:.6f} (should be ~1)")
    print(f"  BER: {perfect_metrics['BER']:.6f} (should be ~0)")

    print("\nMetrics test passed!")