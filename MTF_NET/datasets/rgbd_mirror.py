"""
RGBD-Mirror Dataset

Dataset structure:
    data/RGBD-Mirror/
    ├── train/
    │   ├── image/      # RGB images
    │   ├── mask/       # Ground truth masks
    │   └── edge/       # Edge maps (optional supervision)
    └── test/
        ├── image/
        └── mask/
"""

import os
import random
from typing import Dict, List, Optional, Tuple, Callable
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np


class RGBDMirrorDataset(Dataset):
    """
    RGBD-Mirror Dataset for mirror segmentation.

    Args:
        root_dir: Root directory containing train/test folders
        split: 'train' or 'test'
        image_size: Target size for resizing (H, W) or single int for square
        use_edge: Whether to load edge maps (train only)
        use_depth: Whether to load depth maps (if available)
        augment: Whether to apply data augmentation (train only)
        normalize: Whether to normalize images
    """

    def __init__(
            self,
            root_dir: str,
            split: str = 'train',
            image_size: int = 384,
            use_edge: bool = True,
            use_depth: bool = True,
            augment: bool = True,
            normalize: bool = True
    ):
        self.root_dir = Path(root_dir)
        self.split = split
        self.image_size = (image_size, image_size) if isinstance(image_size, int) else image_size
        self.use_edge = use_edge and split == 'train'
        self.use_depth = use_depth
        self.augment = augment and split == 'train'
        self.normalize = normalize

        # Set up directories
        self.split_dir = self.root_dir / split
        self.image_dir = self.split_dir / 'image'
        self.mask_dir = self.split_dir / 'mask'
        self.edge_dir = self.split_dir / 'edge' if self.use_edge else None
        self.depth_dir = self.split_dir / 'depth' if self.use_depth else None

        # Get image list
        self.image_names = self._get_image_list()

        # Normalization parameters (ImageNet)
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]

        print(f"[{split.upper()}] Loaded {len(self.image_names)} samples from {self.split_dir}")

    def _get_image_list(self) -> List[str]:
        """Get list of image filenames."""
        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")

        # Support multiple image formats
        extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        images = []

        for f in sorted(self.image_dir.iterdir()):
            if f.suffix.lower() in extensions:
                images.append(f.stem)

        return images

    def _find_file(self, directory: Path, name: str) -> Optional[Path]:
        """Find file with various extensions."""
        for ext in ['.png', '.jpg', '.jpeg', '.bmp']:
            path = directory / f"{name}{ext}"
            if path.exists():
                return path
        return None

    def _load_image(self, path: Path) -> Image.Image:
        """Load RGB image."""
        return Image.open(path).convert('RGB')

    def _load_mask(self, path: Path) -> Image.Image:
        """Load binary mask."""
        mask = Image.open(path).convert('L')
        return mask

    def _load_depth(self, path: Path) -> Image.Image:
        """Load depth map."""
        depth = Image.open(path).convert('L')
        return depth

    def _augment(
            self,
            image: Image.Image,
            mask: Image.Image,
            edge: Optional[Image.Image] = None,
            depth: Optional[Image.Image] = None
    ) -> Tuple:
        """Apply synchronized augmentation."""

        # Random horizontal flip
        if random.random() > 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
            if edge is not None:
                edge = edge.transpose(Image.FLIP_LEFT_RIGHT)
            if depth is not None:
                depth = depth.transpose(Image.FLIP_LEFT_RIGHT)

        # Random vertical flip
        if random.random() > 0.5:
            image = image.transpose(Image.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.FLIP_TOP_BOTTOM)
            if edge is not None:
                edge = edge.transpose(Image.FLIP_TOP_BOTTOM)
            if depth is not None:
                depth = depth.transpose(Image.FLIP_TOP_BOTTOM)

        # Random rotation (0, 90, 180, 270 degrees)
        if random.random() > 0.5:
            angle = random.choice([90, 180, 270])
            image = image.rotate(angle)
            mask = mask.rotate(angle)
            if edge is not None:
                edge = edge.rotate(angle)
            if depth is not None:
                depth = depth.rotate(angle)

        return image, mask, edge, depth

    def _color_augment(self, image: Image.Image) -> Image.Image:
        """Apply color augmentation to image only."""
        # Random brightness, contrast, saturation
        from torchvision.transforms import ColorJitter
        jitter = ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
        return jitter(image)

    def _to_tensor(self, image: Image.Image, is_mask: bool = False) -> torch.Tensor:
        """Convert PIL image to tensor."""
        if is_mask:
            # Mask: [H, W] -> [1, H, W], values in [0, 1]
            tensor = torch.from_numpy(np.array(image)).float() / 255.0
            tensor = tensor.unsqueeze(0)
        else:
            # Image: [H, W, 3] -> [3, H, W], values in [0, 1]
            tensor = torch.from_numpy(np.array(image)).float() / 255.0
            tensor = tensor.permute(2, 0, 1)
        return tensor

    def _normalize(self, tensor: torch.Tensor) -> torch.Tensor:
        """Normalize tensor with ImageNet stats."""
        mean = torch.tensor(self.mean).view(3, 1, 1)
        std = torch.tensor(self.std).view(3, 1, 1)
        return (tensor - mean) / std

    def __len__(self) -> int:
        return len(self.image_names)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        name = self.image_names[idx]

        # Load image
        image_path = self._find_file(self.image_dir, name)
        if image_path is None:
            raise FileNotFoundError(f"Image not found: {name}")
        image = self._load_image(image_path)

        # Load mask
        mask_path = self._find_file(self.mask_dir, name)
        if mask_path is None:
            raise FileNotFoundError(f"Mask not found: {name}")
        mask = self._load_mask(mask_path)

        # Load edge (optional)
        edge = None
        if self.use_edge and self.edge_dir is not None:
            edge_path = self._find_file(self.edge_dir, name)
            if edge_path is not None:
                edge = self._load_mask(edge_path)

        # Load depth (optional)
        depth = None
        if self.use_depth and self.depth_dir is not None:
            depth_path = self._find_file(self.depth_dir, name)
            if depth_path is not None:
                depth = self._load_depth(depth_path)

        # Resize
        image = image.resize(self.image_size, Image.BILINEAR)
        mask = mask.resize(self.image_size, Image.NEAREST)
        if edge is not None:
            edge = edge.resize(self.image_size, Image.NEAREST)
        if depth is not None:
            depth = depth.resize(self.image_size, Image.BILINEAR)

        # Augmentation
        if self.augment:
            image, mask, edge, depth = self._augment(image, mask, edge, depth)
            image = self._color_augment(image)

        # Convert to tensor
        image_tensor = self._to_tensor(image, is_mask=False)
        mask_tensor = self._to_tensor(mask, is_mask=True)

        # Binarize mask
        mask_tensor = (mask_tensor > 0.5).float()

        # Normalize image
        if self.normalize:
            image_tensor = self._normalize(image_tensor)

        # Build output dictionary
        output = {
            'image': image_tensor,
            'mask': mask_tensor,
            'name': name
        }

        if edge is not None:
            edge_tensor = self._to_tensor(edge, is_mask=True)
            edge_tensor = (edge_tensor > 0.5).float()
            output['edge'] = edge_tensor

        if depth is not None:
            depth_tensor = self._to_tensor(depth, is_mask=True)
            output['depth'] = depth_tensor
        else:
            # Placeholder depth (zeros)
            output['depth'] = torch.zeros(1, *self.image_size)

        return output


def get_dataloaders(
        root_dir: str,
        batch_size: int = 8,
        image_size: int = 384,
        num_workers: int = 4,
        use_edge: bool = True,
        use_depth: bool = True
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and test dataloaders.

    Args:
        root_dir: Root directory of RGBD-Mirror dataset
        batch_size: Batch size
        image_size: Image size
        num_workers: Number of data loading workers
        use_edge: Whether to load edge maps
        use_depth: Whether to load depth maps

    Returns:
        train_loader, test_loader
    """
    train_dataset = RGBDMirrorDataset(
        root_dir=root_dir,
        split='train',
        image_size=image_size,
        use_edge=use_edge,
        use_depth=use_depth,
        augment=True
    )

    test_dataset = RGBDMirrorDataset(
        root_dir=root_dir,
        split='test',
        image_size=image_size,
        use_edge=False,
        use_depth=use_depth,
        augment=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1,  # For accurate evaluation
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, test_loader


if __name__ == "__main__":
    # Test dataset
    print("Testing RGBDMirrorDataset...")

    # Create a dummy dataset structure for testing
    import tempfile
    import shutil

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create directory structure
        for split in ['train', 'test']:
            for subdir in ['image', 'mask', 'edge']:
                os.makedirs(os.path.join(tmpdir, split, subdir), exist_ok=True)

        # Create dummy images
        for i in range(5):
            # Train
            img = Image.new('RGB', (256, 256), color=(128, 128, 128))
            img.save(os.path.join(tmpdir, 'train', 'image', f'{i:04d}.png'))

            mask = Image.new('L', (256, 256), color=128)
            mask.save(os.path.join(tmpdir, 'train', 'mask', f'{i:04d}.png'))

            edge = Image.new('L', (256, 256), color=64)
            edge.save(os.path.join(tmpdir, 'train', 'edge', f'{i:04d}.png'))

            # Test
            img.save(os.path.join(tmpdir, 'test', 'image', f'{i:04d}.png'))
            mask.save(os.path.join(tmpdir, 'test', 'mask', f'{i:04d}.png'))

        # Test dataset
        dataset = RGBDMirrorDataset(
            root_dir=tmpdir,
            split='train',
            image_size=384,
            use_edge=True,
            augment=True
        )

        print(f"Dataset size: {len(dataset)}")

        # Get a sample
        sample = dataset[0]
        print(f"Sample keys: {sample.keys()}")
        print(f"Image shape: {sample['image'].shape}")
        print(f"Mask shape: {sample['mask'].shape}")
        if 'edge' in sample:
            print(f"Edge shape: {sample['edge'].shape}")
        print(f"Depth shape: {sample['depth'].shape}")

        # Test dataloader
        train_loader, test_loader = get_dataloaders(
            root_dir=tmpdir,
            batch_size=2,
            image_size=256,
            num_workers=0
        )

        for batch in train_loader:
            print(f"\nBatch image shape: {batch['image'].shape}")
            print(f"Batch mask shape: {batch['mask'].shape}")
            break

        print("\nDataset test passed!")