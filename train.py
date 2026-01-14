#!/usr/bin/env python3
"""
MTF-Net Training Script

Train the Mirror-Thermal Fusion Network for mirror segmentation.

Usage:
    python train.py --config configs/default.yaml
    python train.py --data_root ./data/RGBD-Mirror --epochs 100 --batch_size 8
"""

import os
import sys
import argparse
import logging
import random
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from models.mtf_net import MTFNet
from datasets.rgbd_mirror import RGBDMirrorDataset, get_dataloaders
from utils.losses import MTFNetLoss
from utils.metrics import MetricCalculator


# =============================================================================
# Configuration
# =============================================================================

def get_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='MTF-Net Training')

    # Data
    parser.add_argument('--data_root', type=str, default='./data/RGBD-Mirror',
                        help='Root directory of RGBD-Mirror dataset')
    parser.add_argument('--image_size', type=int, default=384,
                        help='Input image size')
    parser.add_argument('--use_edge', action='store_true', default=True,
                        help='Use edge supervision')
    parser.add_argument('--use_depth', action='store_true', default=False,
                        help='Use depth input')

    # Model
    parser.add_argument('--backbone_channels', type=int, nargs='+',
                        default=[96, 192, 384, 768],  # vHeat-Small channels
                        help='Backbone channel dimensions')
    parser.add_argument('--diffusion_iterations', type=int, default=3,
                        help='Number of thermal diffusion iterations (reduced from 5)')
    parser.add_argument('--diffusion_dt', type=float, default=0.1,
                        help='Diffusion time step')
    parser.add_argument('--use_pretrained', action='store_true', default=True,
                        help='Use pretrained vHeat backbone (recommended)')
    parser.add_argument('--pretrained_path', type=str, default='./pretrained/vHeat_small.pth',
                        help='Path to pretrained backbone weights')
    parser.add_argument('--logit_scale', type=float, default=1.5,
                        help='Scale factor for output logits (helps prevent confidence collapse)')

    # Training
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Training batch size')
    parser.add_argument('--lr', type=float, default=3e-5,
                        help='Initial learning rate for backbone')
    parser.add_argument('--physics_lr_mult', type=float, default=20.0,
                        help='Physics params (α,β) LR multiplier (default: 20x backbone)')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay')
    parser.add_argument('--scheduler', type=str, default='cosine',
                        choices=['cosine', 'step', 'plateau'],
                        help='Learning rate scheduler')
    parser.add_argument('--warmup_epochs', type=int, default=10,
                        help='Number of warmup epochs (increased for stability)')

    # Loss weights (BCE + IoU primary, U_0 auxiliary supervision)
    parser.add_argument('--bce_weight', type=float, default=1.0,
                        help='BCE loss weight')
    parser.add_argument('--dice_weight', type=float, default=0.0,
                        help='Dice loss weight (disabled)')
    parser.add_argument('--edge_weight', type=float, default=1.0,
                        help='Edge loss weight')
    parser.add_argument('--iou_weight', type=float, default=1.5,
                        help='IoU loss weight (structure)')
    parser.add_argument('--pos_weight', type=float, default=3.0,
                        help='Positive class weight for BCE (high to overcome background bias)')
    parser.add_argument('--u0_weight', type=float, default=0.5,
                        help='U_0 auxiliary loss weight (supervises initial heat source)')
    parser.add_argument('--use_focal', action='store_true', default=False,
                        help='Use focal loss instead of BCE')

    # Optimization
    parser.add_argument('--grad_clip', type=float, default=1.0,
                        help='Gradient clipping norm')
    parser.add_argument('--use_amp', action='store_true', default=True,
                        help='Use automatic mixed precision')
    parser.add_argument('--accumulation_steps', type=int, default=1,
                        help='Gradient accumulation steps')

    # System
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda/cpu)')

    # Logging & Checkpointing
    parser.add_argument('--exp_name', type=str, default='mtf_net',
                        help='Experiment name')
    parser.add_argument('--save_dir', type=str, default='./experiments',
                        help='Directory to save checkpoints')
    parser.add_argument('--log_interval', type=int, default=10,
                        help='Logging interval (iterations)')
    parser.add_argument('--eval_interval', type=int, default=5,
                        help='Evaluation interval (epochs)')
    parser.add_argument('--save_interval', type=int, default=10,
                        help='Checkpoint save interval (epochs)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')

    return parser.parse_args()


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logging(save_dir: Path) -> logging.Logger:
    """Setup logging configuration."""
    logger = logging.getLogger('MTFNet')
    logger.setLevel(logging.INFO)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(console_format)

    # File handler
    file_handler = logging.FileHandler(save_dir / 'train.log')
    file_handler.setLevel(logging.DEBUG)
    file_format = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_format)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


# =============================================================================
# Training Components
# =============================================================================

class Trainer:
    """MTF-Net Trainer class."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

        # Setup directories
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.save_dir = Path(args.save_dir) / f"{args.exp_name}_{timestamp}"
        self.save_dir.mkdir(parents=True, exist_ok=True)
        (self.save_dir / 'checkpoints').mkdir(exist_ok=True)

        # Setup logging
        self.logger = setup_logging(self.save_dir)
        self.writer = SummaryWriter(self.save_dir / 'tensorboard')

        self.logger.info(f"Experiment directory: {self.save_dir}")
        self.logger.info(f"Device: {self.device}")

        # Set seed
        set_seed(args.seed)

        # Build components
        self._build_model()
        self._build_dataloaders()
        self._build_optimizer()
        self._build_criterion()

        # Training state
        self.start_epoch = 0
        self.global_step = 0
        self.best_iou = 0.0

        # Mixed precision
        self.scaler = GradScaler() if args.use_amp else None

        # Resume from checkpoint
        if args.resume:
            self._load_checkpoint(args.resume)

    def _build_model(self):
        """Build MTF-Net model."""
        self.logger.info("Building MTF-Net model...")

        # Resolve pretrained path
        pretrained_path = None
        if self.args.use_pretrained:
            import os
            if os.path.exists(self.args.pretrained_path):
                pretrained_path = self.args.pretrained_path
                self.logger.info(f"Using pretrained vHeat backbone: {pretrained_path}")
            else:
                self.logger.warning(f"Pretrained weights not found: {self.args.pretrained_path}")
                self.logger.warning("Training without pretrained weights!")

        self.model = MTFNet(
            backbone_channels=tuple(self.args.backbone_channels),
            diffusion_iterations=self.args.diffusion_iterations,
            diffusion_dt=self.args.diffusion_dt,
            use_pretrained=self.args.use_pretrained,
            pretrained_path=pretrained_path,
            logit_scale=self.args.logit_scale
        ).to(self.device)

        self.logger.info(f"Logit scale: {self.args.logit_scale}")

        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        self.logger.info(f"Total parameters: {total_params:,}")
        self.logger.info(f"Trainable parameters: {trainable_params:,}")

    def _build_dataloaders(self):
        """Build data loaders."""
        self.logger.info(f"Loading dataset from {self.args.data_root}")

        self.train_loader, self.test_loader = get_dataloaders(
            root_dir=self.args.data_root,
            batch_size=self.args.batch_size,
            image_size=self.args.image_size,
            num_workers=self.args.num_workers,
            use_edge=self.args.use_edge,
            use_depth=self.args.use_depth
        )

        self.logger.info(f"Train samples: {len(self.train_loader.dataset)}")
        self.logger.info(f"Test samples: {len(self.test_loader.dataset)}")

    def _build_optimizer(self):
        """Build optimizer and scheduler with separate LR for physics parameters."""
        self.logger.info("Building optimizer and scheduler...")

        # Separate parameters into groups
        # 1. Physics parameters (α, β) - higher learning rate
        # 2. Rest of model - standard learning rate
        physics_params = []
        other_params = []

        for name, param in self.model.named_parameters():
            if 'alpha' in name or 'beta' in name:  # Catches both 'beta' and 'beta_raw'
                physics_params.append(param)
                self.logger.info(f"Physics param: {name}")
            else:
                other_params.append(param)

        # Physics params get higher LR based on multiplier
        physics_lr = self.args.lr * self.args.physics_lr_mult  # e.g., 3e-5 * 20 = 6e-4

        if len(physics_params) == 0:
            self.logger.warning("No physics parameters found! Using single param group.")
            self.optimizer = optim.AdamW(
                self.model.parameters(),
                lr=self.args.lr,
                weight_decay=self.args.weight_decay,
                betas=(0.9, 0.999)
            )
        else:
            self.optimizer = optim.AdamW([
                {'params': other_params, 'lr': self.args.lr, 'name': 'backbone'},
                {'params': physics_params, 'lr': physics_lr, 'name': 'physics'}
            ], weight_decay=self.args.weight_decay, betas=(0.9, 0.999))

        self.logger.info(
            f"Optimizer LR - Backbone: {self.args.lr}, Physics (α,β): {physics_lr} ({self.args.physics_lr_mult}x)")

        # Learning rate scheduler
        if self.args.scheduler == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.args.epochs - self.args.warmup_epochs,
                eta_min=self.args.lr * 0.01
            )
        elif self.args.scheduler == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=30,
                gamma=0.1
            )
        elif self.args.scheduler == 'plateau':
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=0.5,
                patience=10,
                verbose=True
            )

        # Warmup scheduler
        if self.args.warmup_epochs > 0:
            self.warmup_scheduler = optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=0.1,
                end_factor=1.0,
                total_iters=self.args.warmup_epochs * len(self.train_loader)
            )

    def _build_criterion(self):
        """Build loss function."""
        self.criterion = MTFNetLoss(
            bce_weight=self.args.bce_weight,
            dice_weight=self.args.dice_weight,
            edge_weight=self.args.edge_weight,
            iou_weight=self.args.iou_weight,
            pos_weight=self.args.pos_weight,
            u0_weight=self.args.u0_weight,
            use_focal=self.args.use_focal
        ).to(self.device)

        self.logger.info(f"Loss weights - BCE: {self.args.bce_weight}, Dice: {self.args.dice_weight}, "
                         f"Edge: {self.args.edge_weight}, IoU: {self.args.iou_weight}, "
                         f"U0: {self.args.u0_weight}, pos_weight: {self.args.pos_weight}")

    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save training checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_iou': self.best_iou,
            'args': vars(self.args)
        }

        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()

        # Save regular checkpoint
        path = self.save_dir / 'checkpoints' / f'checkpoint_epoch_{epoch}.pth'
        torch.save(checkpoint, path)
        self.logger.info(f"Checkpoint saved: {path}")

        # Save best checkpoint
        if is_best:
            best_path = self.save_dir / 'checkpoints' / 'best_model.pth'
            torch.save(checkpoint, best_path)
            self.logger.info(f"Best model saved: {best_path}")

        # Save latest checkpoint
        latest_path = self.save_dir / 'checkpoints' / 'latest.pth'
        torch.save(checkpoint, latest_path)

    def _load_checkpoint(self, path: str):
        """Load training checkpoint."""
        self.logger.info(f"Loading checkpoint from {path}")

        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.start_epoch = checkpoint['epoch'] + 1
        self.global_step = checkpoint['global_step']
        self.best_iou = checkpoint['best_iou']

        if self.scaler is not None and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        self.logger.info(f"Resumed from epoch {checkpoint['epoch']}, best IoU: {self.best_iou:.4f}")

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()

        epoch_losses = {
            'total': 0.0, 'bce': 0.0, 'dice': 0.0,
            'iou': 0.0, 'edge': 0.0
        }
        num_batches = len(self.train_loader)
        nan_count = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.args.epochs}")

        for batch_idx, batch in enumerate(pbar):
            # Move to device
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            depth = batch.get('depth', torch.zeros_like(masks)).to(self.device)
            edge_gt = batch.get('edge', None)
            if edge_gt is not None:
                edge_gt = edge_gt.to(self.device)

            # Forward pass with mixed precision
            with autocast(enabled=self.args.use_amp):
                outputs = self.model(images, depth)

                # Use LOGITS for loss (numerically stable!)
                pred_logits = outputs['logits']
                U_0 = outputs.get('U_0', None)  # Initial heat source for auxiliary loss

                losses = self.criterion(pred_logits, masks, edge_gt, U_0=U_0)
                loss = losses['total'] / self.args.accumulation_steps

            # Check for NaN loss
            if torch.isnan(loss) or torch.isinf(loss):
                nan_count += 1
                self.logger.warning(f"NaN/Inf loss detected at batch {batch_idx}, skipping...")
                self.optimizer.zero_grad()
                continue

            # Backward pass
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # Gradient accumulation
            if (batch_idx + 1) % self.args.accumulation_steps == 0:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
                    self.optimizer.step()

                self.optimizer.zero_grad()

            # Warmup scheduler step
            if epoch < self.args.warmup_epochs:
                self.warmup_scheduler.step()

            # Update metrics
            for key in epoch_losses:
                if key in losses:
                    epoch_losses[key] += losses[key].item()

            # Logging
            if (batch_idx + 1) % self.args.log_interval == 0:
                lr = self.optimizer.param_groups[0]['lr']

                # Get prediction stats to detect collapse
                with torch.no_grad():
                    pred_prob = outputs['mask']
                    logits_min = pred_logits.min().item()
                    logits_max = pred_logits.max().item()
                    prob_mean = pred_prob.mean().item()

                pbar.set_postfix({
                    'loss': f"{losses['total'].item():.4f}",
                    'dice': f"{losses['dice'].item():.4f}",
                    'prob': f"{prob_mean:.3f}",  # Should stay around 0.2-0.5
                    'lr': f"{lr:.2e}"
                })

                # TensorBoard logging
                self.writer.add_scalar('Train/Loss', losses['total'].item(), self.global_step)
                self.writer.add_scalar('Train/BCE', losses['bce'].item(), self.global_step)
                self.writer.add_scalar('Train/Dice', losses['dice'].item(), self.global_step)
                self.writer.add_scalar('Train/IoU_loss', losses['iou'].item(), self.global_step)
                self.writer.add_scalar('Train/LR', lr, self.global_step)
                self.writer.add_scalar('Train/Logits_min', logits_min, self.global_step)
                self.writer.add_scalar('Train/Logits_max', logits_max, self.global_step)
                self.writer.add_scalar('Train/Prob_mean', prob_mean, self.global_step)

            self.global_step += 1

        # Average losses
        for key in epoch_losses:
            epoch_losses[key] /= num_batches

        return epoch_losses

    @torch.no_grad()
    def evaluate(self, epoch: int) -> Dict[str, float]:
        """Evaluate on test set."""
        self.model.eval()

        metric_calculator = MetricCalculator(beta_squared=0.3, threshold=0.5)

        pbar = tqdm(self.test_loader, desc="Evaluating")

        first_batch = True
        for batch in pbar:
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            depth = batch.get('depth', torch.zeros_like(masks)).to(self.device)

            # Forward pass
            with autocast(enabled=self.args.use_amp):
                outputs = self.model(images, depth)
                # Use PROBABILITIES (sigmoid applied) for metrics
                pred_mask = outputs['mask']

            # IMPORTANT: Convert to float32 for accurate metric computation
            pred_mask = pred_mask.float()
            masks = masks.float()

            # Debug: Print stats for first batch
            if first_batch:
                has_nan_pred = torch.isnan(pred_mask).any().item()
                has_nan_mask = torch.isnan(masks).any().item()
                has_inf_pred = torch.isinf(pred_mask).any().item()

                self.logger.info(f"[DEBUG] Pred - min: {pred_mask.min():.4f}, max: {pred_mask.max():.4f}, "
                                 f"mean: {pred_mask.mean():.4f}, dtype: {pred_mask.dtype}")
                self.logger.info(f"[DEBUG] Mask - min: {masks.min():.4f}, max: {masks.max():.4f}, "
                                 f"mean: {masks.mean():.4f}, dtype: {masks.dtype}")
                self.logger.info(f"[DEBUG] Shapes - pred: {pred_mask.shape}, mask: {masks.shape}")
                self.logger.info(
                    f"[DEBUG] Has NaN pred: {has_nan_pred}, Has NaN mask: {has_nan_mask}, Has Inf pred: {has_inf_pred}")

                # Log learned thermal conductance parameters
                thermal_params = self.model.mtf_diffusion.thermal_conductance.get_params()
                self.logger.info(f"[PARAMS] α (symmetry): {thermal_params['alpha']:.4f}, "
                                 f"β (barrier): {thermal_params['beta']:.4f}")

                # Check unique values in binarized predictions
                pred_binary = (pred_mask > 0.5).float()
                mask_binary = (masks > 0.5).float()
                self.logger.info(
                    f"[DEBUG] Pred>0.5 sum: {pred_binary.sum().item():.0f}, Mask>0.5 sum: {mask_binary.sum().item():.0f}")
                first_batch = False

            # Handle NaN in predictions
            if torch.isnan(pred_mask).any():
                pred_mask = torch.nan_to_num(pred_mask, nan=0.0)

            # Update metrics
            batch_metrics = metric_calculator.update(pred_mask, masks)
            pbar.set_postfix({
                'MAE': f"{batch_metrics['MAE']:.4f}",
                'IoU': f"{batch_metrics['IoU']:.4f}"
            })

        # Get final metrics
        metrics = metric_calculator.get_results()

        # Log to TensorBoard
        for name, value in metrics.items():
            self.writer.add_scalar(f'Eval/{name}', value, epoch)

        return metrics

    def train(self):
        """Main training loop."""
        self.logger.info("=" * 60)
        self.logger.info("Starting Training")
        self.logger.info("=" * 60)

        for epoch in range(self.start_epoch, self.args.epochs):
            self.logger.info(f"\nEpoch {epoch + 1}/{self.args.epochs}")
            self.logger.info("-" * 40)

            # Train
            train_losses = self.train_epoch(epoch + 1)

            self.logger.info(f"Train Loss - Total: {train_losses['total']:.4f}, "
                             f"BCE: {train_losses['bce']:.4f}, Dice: {train_losses['dice']:.4f}")

            # Update scheduler
            if epoch >= self.args.warmup_epochs:
                if self.args.scheduler == 'plateau':
                    # Will update after evaluation
                    pass
                else:
                    self.scheduler.step()

            # Evaluate
            if (epoch + 1) % self.args.eval_interval == 0:
                metrics = self.evaluate(epoch + 1)

                self.logger.info(f"Eval Metrics - MAE: {metrics['MAE']:.4f}, "
                                 f"IoU: {metrics['IoU']:.4f}, "
                                 f"F_beta: {metrics['F_beta']:.4f}, "
                                 f"BER: {metrics['BER']:.4f}")

                # Update plateau scheduler
                if self.args.scheduler == 'plateau' and epoch >= self.args.warmup_epochs:
                    self.scheduler.step(metrics['IoU'])

                # Save best model
                is_best = metrics['IoU'] > self.best_iou
                if is_best:
                    self.best_iou = metrics['IoU']
                    self.logger.info(f"New best IoU: {self.best_iou:.4f}")

                # Save checkpoint
                if (epoch + 1) % self.args.save_interval == 0 or is_best:
                    self._save_checkpoint(epoch + 1, is_best)

        # Final save
        self._save_checkpoint(self.args.epochs, is_best=False)

        self.logger.info("=" * 60)
        self.logger.info(f"Training completed! Best IoU: {self.best_iou:.4f}")
        self.logger.info("=" * 60)

        self.writer.close()


# =============================================================================
# Main
# =============================================================================

def main():
    args = get_args()

    # Print configuration
    print("\n" + "=" * 60)
    print("MTF-Net Training Configuration")
    print("=" * 60)
    for key, value in vars(args).items():
        print(f"  {key}: {value}")
    print("=" * 60 + "\n")

    # Create trainer and start training
    trainer = Trainer(args)
    trainer.train()


if __name__ == "__main__":
    main()