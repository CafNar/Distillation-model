import torch
from torch.utils.data import Dataset
import numpy as np
import cv2
import os
from PIL import Image


class KITTIRelativeDepthDataset(Dataset):
    """
    KITTI Dataset for relative depth estimation
    Depth maps are normalized to [0, 1] range
    """
    
    def __init__(self, data_dir, split='train', height=256, width=256, augmentation=True):
        """
        Args:
            data_dir: Path to KITTI dataset
            split: 'train', 'val', or 'test'
            height: Target height (256 for EfficientNet)
            width: Target width (256 for EfficientNet)
            augmentation: Apply data augmentation
        """
        self.data_dir = data_dir
        self.split = split
        self.height = height
        self.width = width
        self.augmentation = augmentation
        
        # Load image and depth pairs
        self.samples = self._load_samples()
        
        print(f"Loaded {len(self.samples)} samples for {split} split")
    
    def _load_samples(self):
        """Load image and depth file paths"""
        samples = []
        
        # Paths for KITTI dataset
        if self.split == 'train':
            image_dir = os.path.join(self.data_dir, 'training', 'image_2')
            depth_dir = os.path.join(self.data_dir, 'training', 'depth_2')
        else:
            image_dir = os.path.join(self.data_dir, 'testing', 'image_2')
            depth_dir = os.path.join(self.data_dir, 'testing', 'depth_2')
        
        # Get all image files
        if os.path.exists(image_dir):
            image_files = sorted([f for f in os.listdir(image_dir) if f.endswith('.png') or f.endswith('.jpg')])
            
            for img_file in image_files:
                img_path = os.path.join(image_dir, img_file)
                depth_path = os.path.join(depth_dir, img_file.replace('.jpg', '.png'))
                
                if os.path.exists(depth_path) or self.split != 'train':
                    samples.append({
                        'image': img_path,
                        'depth': depth_path if os.path.exists(depth_path) else None
                    })
        
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def _load_image(self, path):
        """Load and preprocess image"""
        image = cv2.imread(path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.width, self.height))
        image = image.astype(np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)
        return image
    
    def _load_depth(self, path):
        """Load and preprocess depth map to relative depth [0, 1]"""
        if path is None or not os.path.exists(path):
            return None
        
        # Load depth (KITTI depth is in 16-bit PNG, scaled by 256)
        depth = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if depth is None:
            return None
        
        # Convert to meters (scale factor 256)
        depth = depth.astype(np.float32) / 256.0
        
        # Resize
        depth = cv2.resize(depth, (self.width, self.height))
        
        # Convert to relative depth [0, 1] by normalization
        depth_max = depth.max()
        depth_min = depth.min()
        if depth_max > depth_min:
            depth_normalized = (depth - depth_min) / (depth_max - depth_min)
        else:
            depth_normalized = depth
        
        depth_normalized = torch.from_numpy(depth_normalized).unsqueeze(0)
        
        return depth_normalized
    
    def _augment(self, image, depth):
        """Apply data augmentation"""
        if not self.augmentation:
            return image, depth
        
        # Random horizontal flip
        if np.random.random() > 0.5:
            image = torch.flip(image, dims=[-1])
            if depth is not None:
                depth = torch.flip(depth, dims=[-1])
        
        # Random color jitter
        if np.random.random() > 0.5:
            brightness = 0.2
            contrast = 0.2
            saturation = 0.2
            
            image = image * (1 + (np.random.random() - 0.5) * contrast)
            image = image + (np.random.random() - 0.5) * brightness
            gray = image.mean(dim=0, keepdim=True)
            image = image * (1 + (np.random.random() - 0.5) * saturation) + gray * (1 - (1 + (np.random.random() - 0.5) * saturation))
            image = torch.clamp(image, 0, 1)
        
        return image, depth
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load image and depth
        image = self._load_image(sample['image'])
        depth = self._load_depth(sample['depth']) if sample['depth'] else None
        
        # Apply augmentation
        image, depth = self._augment(image, depth)
        
        # Create mask for valid depth pixels
        if depth is not None:
            mask = (depth > 0).float()
        else:
            mask = torch.ones_like(image[:1])
            depth = torch.zeros_like(image[:1])
        
        return {
            'image': image,
            'depth': depth,
            'mask': mask,
            'path': sample['image']
        }