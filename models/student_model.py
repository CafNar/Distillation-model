import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from .lg_conv import LocalGlobalConv


class RelativeDepthDecoder(nn.Module):
    """
    Decoder for relative depth estimation
    Output: depth map in [0, 1] range (relative depth)
    """
    
    def __init__(self, backbone_channels, num_features=[128, 64, 32, 16], output_size=256):
        super().__init__()
        
        self.output_size = output_size
        
        # Decoder blocks with LG-Conv
        self.decoder_blocks = nn.ModuleList()
        self.upsample_convs = nn.ModuleList()
        
        # Start from deepest feature
        in_ch = backbone_channels[-1]
        
        for i, out_ch in enumerate(num_features):
            # Upsample + convolution
            self.upsample_convs.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
                )
            )
            
            # LG-Conv block for refined depth prediction
            self.decoder_blocks.append(
                nn.Sequential(
                    LocalGlobalConv(out_ch, out_ch),
                    nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True)
                )
            )
            
            in_ch = out_ch
        
        # Final depth prediction head (relative depth in [0, 1])
        self.depth_head = nn.Sequential(
            nn.Conv2d(num_features[-1], num_features[-1], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_features[-1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_features[-1], 1, kernel_size=1),
            nn.Sigmoid()  # Output in [0, 1] for relative depth
        )
    
    def forward(self, features):
        """
        Args:
            features: List of features from encoder [f1, f2, f3, f4]
                     from shallow to deep
        Returns:
            depth_map: Relative depth map [B, 1, H, W] in [0, 1]
        """
        x = features[-1]  # Start from deepest feature
        
        for upsample, decoder in zip(self.upsample_convs, self.decoder_blocks):
            x = upsample(x)
            x = decoder(x)
        
        # Final depth prediction
        depth_map = self.depth_head(x)
        
        # Ensure output size matches target (256x256)
        if depth_map.shape[-2:] != (self.output_size, self.output_size):
            depth_map = F.interpolate(
                depth_map, 
                size=(self.output_size, self.output_size), 
                mode='bilinear', 
                align_corners=False
            )
        
        return depth_map


class EfficientNetLite4Student(nn.Module):
    """
    EfficientNet-Lite4 based student model for relative depth estimation
    Uses LG-Conv blocks for enhanced global context
    """
    
    def __init__(self, pretrained=True, output_size=256):
        super().__init__()
        
        self.output_size = output_size
        
        # Load EfficientNet-Lite4 backbone
        # Note: timm uses 'efficientnet_lite4' as model name
        self.backbone = timm.create_model(
            'efficientnet_lite4',
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3, 4)  # Multi-scale features
        )
        
        # Get backbone feature channels
        dummy_input = torch.randn(1, 3, 256, 256)
        with torch.no_grad():
            features = self.backbone(dummy_input)
            self.backbone_channels = [f.shape[1] for f in features]
        
        print(f"EfficientNet-Lite4 feature channels: {self.backbone_channels}")
        
        # Feature adapters for distillation (align dimensions)
        self.feature_adapters = nn.ModuleList([
            nn.Conv2d(ch, ch, kernel_size=1) for ch in self.backbone_channels
        ])
        
        # Decoder with LG-Conv
        self.decoder = RelativeDepthDecoder(
            backbone_channels=self.backbone_channels,
            num_features=[128, 64, 32, 16],
            output_size=output_size
        )
    
    def forward(self, x, return_features=False):
        """
        Forward pass
        Args:
            x: Input image [B, 3, H, W] (will be resized to 256x256)
            return_features: Whether to return intermediate features for distillation
        Returns:
            depth_map: Relative depth [B, 1, 256, 256] in [0, 1]
            features: List of features from each stage (if return_features)
        """
        # Ensure input size is 256x256
        if x.shape[-2:] != (self.output_size, self.output_size):
            x = F.interpolate(x, size=(self.output_size, self.output_size), 
                             mode='bilinear', align_corners=False)
        
        # Extract multi-scale features from backbone
        backbone_features = self.backbone(x)
        
        # Adapt features for distillation
        adapted_features = []
        for i, feat in enumerate(backbone_features):
            if i < len(self.feature_adapters):
                adapted_feat = self.feature_adapters[i](feat)
                adapted_features.append(adapted_feat)
            else:
                adapted_features.append(feat)
        
        # Decoder to get depth map
        depth_map = self.decoder(backbone_features)
        
        if return_features:
            return depth_map, adapted_features
        else:
            return depth_map