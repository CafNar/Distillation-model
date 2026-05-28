import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os

# Try to import Depth Anything V2
try:
    from depth_anything_v2.dpt import DepthAnythingV2
    DEPTH_ANYTHING_AVAILABLE = True
except ImportError:
    print("Depth Anything V2 not installed. Please run: pip install git+https://github.com/DepthAnything/Depth-Anything-V2.git")
    DEPTH_ANYTHING_AVAILABLE = False


class FeatureAcclimationModule(nn.Module):
    """
    Feature Acclimation Module (FAM) from DisDepth paper
    Adapts teacher features to be student-friendly
    """
    
    def __init__(self, dim, num_heads=4, mlp_ratio=4):
        super().__init__()
        
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True, dropout=0.1)
        
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(dim * mlp_ratio, dim),
            nn.Dropout(0.1)
        )
    
    def forward(self, x):
        B, C, H, W = x.shape
        
        # Reshape to sequence: [B, H*W, C]
        x_flat = x.flatten(2).transpose(1, 2)
        
        # Pre-LN attention
        x_norm = self.norm1(x_flat)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x_flat = x_flat + attn_out
        
        # Pre-LN MLP
        x_norm = self.norm2(x_flat)
        mlp_out = self.mlp(x_norm)
        x_flat = x_flat + mlp_out
        
        # Reshape back: [B, C, H, W]
        x_out = x_flat.transpose(1, 2).reshape(B, C, H, W)
        
        return x_out


class DepthAnythingV2Teacher(nn.Module):
    """
    Depth Anything V2 Small as Teacher Model
    Outputs relative depth (no metric scale)
    """
    
    def __init__(self, encoder='vits', pretrained=True, input_size=256):
        super().__init__()
        
        self.input_size = input_size
        
        if not DEPTH_ANYTHING_AVAILABLE:
            raise ImportError("Depth Anything V2 is required but not installed")
        
        # Model configuration for Depth Anything V2 Small (vits)
        model_configs = {
            'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
            'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
            'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
            'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
        }
        
        # Initialize Depth Anything V2
        self.model = DepthAnythingV2(**model_configs[encoder])
        
        if pretrained:
            # Load pretrained weights for relative depth
            checkpoint_path = f'checkpoints/depth_anything_v2_{encoder}.pth'
            if os.path.exists(checkpoint_path):
                checkpoint = torch.load(checkpoint_path, map_location='cpu')
                self.model.load_state_dict(checkpoint, strict=True)
                print(f"Loaded pretrained weights from {checkpoint_path}")
            else:
                print(f"Warning: Pretrained weights not found at {checkpoint_path}")
                print("Please download from: https://github.com/DepthAnything/Depth-Anything-V2")
        
        # Get feature channels
        self.feature_channels = model_configs[encoder]['out_channels']
        self.num_stages = len(self.feature_channels)
        
        # Feature Acclimation Modules for each stage
        self.fams = nn.ModuleList([
            FeatureAcclimationModule(ch, num_heads=4) for ch in self.feature_channels
        ])
        
        # Freeze teacher backbone for distillation
        for param in self.model.parameters():
            param.requires_grad = False
        
        print(f"Depth Anything V2 Teacher initialized with encoder: {encoder}")
        print(f"Feature channels: {self.feature_channels}")
    
    def forward(self, x, return_features=False, acclimated=False):
        """
        Forward pass through Depth Anything V2
        
        Args:
            x: Input image [B, 3, H, W]
            return_features: Return intermediate features
            acclimated: Apply FAM to features
            
        Returns:
            depth: Relative depth map [B, 1, H, W]
            features: Multi-scale features (if return_features)
        """
        # Ensure input size matches teacher's expected size
        if x.shape[-2:] != (self.input_size, self.input_size):
            x_resized = F.interpolate(x, size=(self.input_size, self.input_size), 
                                     mode='bilinear', align_corners=False)
        else:
            x_resized = x
        
        # Get relative depth from Depth Anything V2
        with torch.no_grad():
            depth = self.model(x_resized)
        
        # Normalize depth to [0, 1] range for consistency
        depth_min = depth.min()
        depth_max = depth.max()
        depth_normalized = (depth - depth_min) / (depth_max - depth_min + 1e-6)
        
        # Resize back to original input size if needed
        if depth_normalized.shape[-2:] != x.shape[-2:]:
            depth_normalized = F.interpolate(depth_normalized, size=x.shape[-2:], 
                                            mode='bilinear', align_corners=False)
        
        if return_features:
            # Extract intermediate features
            features = self._extract_features(x_resized)
            
            # Apply FAM if needed
            if acclimated:
                features = [fams(feat) for fams, feat in zip(self.fams, features)]
            
            # Resize features to match student feature sizes
            features = self._align_feature_sizes(features, x.shape[-2:])
            
            return depth_normalized, features
        else:
            return depth_normalized
    
    def _extract_features(self, x):
        """
        Extract multi-scale features from Depth Anything V2
        This accesses the DPT decoder's intermediate outputs
        """
        features = []
        
        with torch.no_grad():
            # Get encoder features from DINOv2
            encoder_features = self.model.pretrained.get_intermediate_layers(
                x, 
                n=self.model.num_features
            )
            
            # Process through DPT decoder stages to get multi-scale features
            for stage_idx, stage in enumerate(self.model.scratch.refinenet):
                if stage_idx < len(encoder_features):
                    feat = encoder_features[stage_idx]
                    # Reshape to spatial feature map
                    H, W = x.shape[-2] // (2 ** (stage_idx + 1)), x.shape[-1] // (2 ** (stage_idx + 1))
                    feat = feat.reshape(x.shape[0], -1, H, W)
                    feat = stage(feat)
                    features.append(feat)
        
        # Ensure we have features for all stages
        while len(features) < self.num_stages:
            features.append(features[-1])
        
        return features[:self.num_stages]
    
    def _align_feature_sizes(self, features, target_size):
        """
        Align feature map sizes to target resolution
        """
        aligned_features = []
        H, W = target_size
        
        for feat in features:
            # Resize features to have consistent spatial dimensions
            feat_resized = F.interpolate(feat, size=(H // 8, W // 8), 
                                        mode='bilinear', align_corners=False)
            aligned_features.append(feat_resized)
        
        return aligned_features
    
    def get_adapted_features(self, x):
        """
        Get features adapted by FAM for distillation
        Used during Stage 2 training
        """
        x_resized = F.interpolate(x, size=(self.input_size, self.input_size),
                                 mode='bilinear', align_corners=False)
        
        features = self._extract_features(x_resized)
        adapted_features = [fams(feat) for fams, feat in zip(self.fams, features)]
        adapted_features = self._align_feature_sizes(adapted_features, x.shape[-2:])
        
        return adapted_features