#!/usr/bin/env python3
"""
MTF-Net Evaluation Script

Evaluate trained MTF-Net model on test set with comprehensive metrics.

Usage:
    python test.py --checkpoint experiments/mtf_net_xxx/checkpoints/best_model.pth
    python test.py --checkpoint best_model.pth --data_root ./data/RGBD-Mirror --save_pred
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, Optional
import json

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast
from tqdm import tqdm
from PIL import Image
import cv2

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from models.mtf_net import MTFNet
from datasets.rgbd_mirror import RGBDMirrorDataset
from utils.metrics import MetricCalculator


def get_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='MTF-Net Evaluation')

    # Required
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')

    # Data
    parser.add_argument('--data_root', type=str, default='./data/RGBD-Mirror',
                        help='Root directory of dataset')
    parser.add_argument('--image_size', type=int, default=384,
                        help='Input image size')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size for evaluation')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')

    # Output
    parser.add_argument('--save_pred', action='store_true', default=False,
                        help='Save prediction masks')
    parser.add_argument('--save_dir', type=str, default='./predictions',
                        help='Directory to save predictions')
    parser.add_argument('--save_overlay', action='store_true', default=False,
                        help='Save prediction overlays on original images')
    parser.add_argument('--save_intermediates', action='store_true', default=False,
                        help='Save intermediate diffusion outputs')

    # Evaluation settings
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Binarization threshold')
    parser.add_argument('--beta_squared', type=float, default=0.3,
                        help='Beta squared for F-beta score')
    parser.add_argument('--multi_scale', action='store_true', default=False,
                        help='Use multi-scale testing')
    parser.add_argument('--flip_test', action='store_true', default=False,
                        help='Use horizontal flip testing')

    # System
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use')
    parser.add_argument('--use_amp', action='store_true', default=True,
                        help='Use automatic mixed precision')

    return parser.parse_args()


class Evaluator:
    """MTF-Net Evaluator class."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

        # Setup save directory
        if args.save_pred:
            self.save_dir = Path(args.save_dir)
            self.save_dir.mkdir(parents=True, exist_ok=True)
            (self.save_dir / 'masks').mkdir(exist_ok=True)
            if args.save_overlay:
                (self.save_dir / 'overlays').mkdir(exist_ok=True)
            if args.save_intermediates:
                (self.save_dir / 'intermediates').mkdir(exist_ok=True)

        # Load model
        self._load_model()

        # Build dataloader
        self._build_dataloader()

        # Metric calculator
        self.metric_calc = MetricCalculator(
            beta_squared=args.beta_squared,
            threshold=args.threshold
        )

        # ImageNet normalization (for denormalization)
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(self.device)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(self.device)

    def _load_model(self):
        """Load model from checkpoint."""
        print(f"Loading model from {self.args.checkpoint}")

        checkpoint = torch.load(self.args.checkpoint, map_location=self.device)

        # Get model config from checkpoint or use defaults
        if 'args' in checkpoint:
            ckpt_args = checkpoint['args']
            backbone_channels = tuple(ckpt_args.get('backbone_channels', [64, 128, 256, 512]))
            diffusion_iterations = ckpt_args.get('diffusion_iterations', 5)
            diffusion_dt = ckpt_args.get('diffusion_dt', 0.1)
        else:
            backbone_channels = (64, 128, 256, 512)
            diffusion_iterations = 5
            diffusion_dt = 0.1

        # Build model
        self.model = MTFNet(
            backbone_channels=backbone_channels,
            diffusion_iterations=diffusion_iterations,
            diffusion_dt=diffusion_dt
        ).to(self.device)

        # Load weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        print(f"Model loaded successfully")
        if 'epoch' in checkpoint:
            print(f"  Epoch: {checkpoint['epoch']}")
        if 'best_iou' in checkpoint:
            print(f"  Best IoU: {checkpoint['best_iou']:.4f}")

    def _build_dataloader(self):
        """Build test dataloader."""
        print(f"Loading test dataset from {self.args.data_root}")

        self.test_dataset = RGBDMirrorDataset(
            root_dir=self.args.data_root,
            split='test',
            image_size=self.args.image_size,
            use_edge=False,
            use_depth=False,
            augment=False
        )

        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=self.args.batch_size,
            shuffle=False,
            num_workers=self.args.num_workers,
            pin_memory=True
        )

        print(f"Test samples: {len(self.test_dataset)}")

    def denormalize(self, tensor: torch.Tensor) -> torch.Tensor:
        """Denormalize image tensor."""
        return tensor * self.std + self.mean

    def multi_scale_predict(
            self,
            image: torch.Tensor,
            depth: torch.Tensor,
            scales: list = [0.75, 1.0, 1.25]
    ) -> torch.Tensor:
        """Multi-scale prediction."""
        H, W = image.shape[2:]
        predictions = []

        for scale in scales:
            # Resize
            new_h, new_w = int(H * scale), int(W * scale)
            scaled_image = F.interpolate(image, size=(new_h, new_w), mode='bilinear', align_corners=False)
            scaled_depth = F.interpolate(depth, size=(new_h, new_w), mode='bilinear', align_corners=False)

            # Predict
            with autocast(enabled=self.args.use_amp):
                outputs = self.model(scaled_image, scaled_depth)
                pred = outputs['mask']

            # Resize back
            pred = F.interpolate(pred, size=(H, W), mode='bilinear', align_corners=False)
            predictions.append(pred)

        # Average predictions
        return torch.stack(predictions).mean(dim=0)

    def flip_predict(
            self,
            image: torch.Tensor,
            depth: torch.Tensor
    ) -> torch.Tensor:
        """Prediction with horizontal flip augmentation."""
        # Original prediction
        with autocast(enabled=self.args.use_amp):
            outputs = self.model(image, depth)
            pred = outputs['mask']

        # Flipped prediction
        flipped_image = torch.flip(image, dims=[-1])
        flipped_depth = torch.flip(depth, dims=[-1])

        with autocast(enabled=self.args.use_amp):
            outputs_flip = self.model(flipped_image, flipped_depth)
            pred_flip = outputs_flip['mask']

        # Flip back and average
        pred_flip = torch.flip(pred_flip, dims=[-1])
        return (pred + pred_flip) / 2

    def save_prediction(
            self,
            pred: torch.Tensor,
            image: torch.Tensor,
            mask: torch.Tensor,
            name: str,
            intermediates: Optional[Dict] = None
    ):
        """Save prediction results."""
        # Convert to numpy
        pred_np = (pred.squeeze().cpu().numpy() * 255).astype(np.uint8)

        # Save mask
        mask_path = self.save_dir / 'masks' / f'{name}.png'
        Image.fromarray(pred_np).save(mask_path)

        # Save overlay
        if self.args.save_overlay:
            # Denormalize image
            image_denorm = self.denormalize(image)
            image_np = (image_denorm.squeeze().permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

            # Create colored overlay
            overlay = image_np.copy()
            pred_binary = (pred.squeeze().cpu().numpy() > self.args.threshold).astype(np.uint8)

            # Red for predicted mirror regions
            overlay[pred_binary == 1] = [0, 0, 255]

            # Blend
            result = cv2.addWeighted(image_np, 0.6, overlay, 0.4, 0)

            # Add contours
            contours, _ = cv2.findContours(pred_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(result, contours, -1, (0, 255, 0), 2)

            overlay_path = self.save_dir / 'overlays' / f'{name}_overlay.png'
            cv2.imwrite(str(overlay_path), result)

        # Save intermediates
        if self.args.save_intermediates and intermediates is not None:
            inter_dir = self.save_dir / 'intermediates' / name
            inter_dir.mkdir(parents=True, exist_ok=True)

            for key, value in intermediates.items():
                if isinstance(value, torch.Tensor):
                    value_np = value.squeeze().cpu().numpy()
                    if value_np.ndim == 2:
                        value_np = (value_np * 255).astype(np.uint8)
                        Image.fromarray(value_np).save(inter_dir / f'{key}.png')

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        """Run evaluation on test set."""
        print("\n" + "=" * 60)
        print("Starting Evaluation")
        print("=" * 60)

        self.metric_calc.reset()

        pbar = tqdm(self.test_loader, desc="Evaluating")

        for batch in pbar:
            # Move to device
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            depth = batch.get('depth', torch.zeros_like(masks)).to(self.device)
            names = batch['name']

            # Predict
            if self.args.multi_scale:
                pred = self.multi_scale_predict(images, depth)
            elif self.args.flip_test:
                pred = self.flip_predict(images, depth)
            else:
                with autocast(enabled=self.args.use_amp):
                    return_inter = self.args.save_pred and self.args.save_intermediates
                    outputs = self.model(images, depth, return_intermediates=return_inter)
                    pred = outputs['mask']

            # IMPORTANT: Convert to float32 for accurate metric computation
            pred = pred.float()
            masks = masks.float()

            # Update metrics
            batch_metrics = self.metric_calc.update(pred, masks)

            pbar.set_postfix({
                'MAE': f"{batch_metrics['MAE']:.4f}",
                'IoU': f"{batch_metrics['IoU']:.4f}",
                'F_beta': f"{batch_metrics['F_beta']:.4f}",
                'BER': f"{batch_metrics['BER']:.4f}"
            })

            # Save predictions
            if self.args.save_pred:
                for i, name in enumerate(names):
                    intermediates = None
                    if self.args.save_intermediates and isinstance(outputs, dict):
                        intermediates = {
                            k: v[i:i + 1] for k, v in outputs.items()
                            if isinstance(v, torch.Tensor) and k != 'mask'
                        }

                    self.save_prediction(
                        pred[i:i + 1],
                        images[i:i + 1],
                        masks[i:i + 1],
                        name,
                        intermediates
                    )

        # Get final metrics
        metrics = self.metric_calc.get_results()

        # Print results
        print("\n" + "=" * 60)
        print("Evaluation Results")
        print("=" * 60)
        print(f"  MAE:     {metrics['MAE']:.6f} (lower is better)")
        print(f"  IoU:     {metrics['IoU']:.6f} (higher is better)")
        print(f"  F_beta:  {metrics['F_beta']:.6f} (higher is better)")
        print(f"  BER:     {metrics['BER']:.4f}% (lower is better)")
        print("=" * 60)

        # Save metrics
        if self.args.save_pred:
            metrics_path = self.save_dir / 'metrics.json'
            with open(metrics_path, 'w') as f:
                json.dump(metrics, f, indent=2)
            print(f"\nMetrics saved to {metrics_path}")

        return metrics


def main():
    args = get_args()

    # Print configuration
    print("\n" + "=" * 60)
    print("MTF-Net Evaluation Configuration")
    print("=" * 60)
    for key, value in vars(args).items():
        print(f"  {key}: {value}")
    print("=" * 60 + "\n")

    # Create evaluator and run
    evaluator = Evaluator(args)
    metrics = evaluator.evaluate()

    return metrics


if __name__ == "__main__":
    main()