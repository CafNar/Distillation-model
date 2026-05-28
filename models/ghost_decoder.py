import torch
import torch.nn as nn
import torch.nn.functional as F


class GhostDecoder(nn.Module):
    """
    Ghost decoder for acclimating teacher features
    Copy of student decoder architecture but frozen during Stage 1 training
    """
    
    def __init__(self, feature_channels, num_features=[128, 64, 32, 16], output_size=256):
        super().__init__()
        
        self.output_size = output_size
        
        # Decoder blocks (same as student)
        self.decoder_blocks = nn.ModuleList()
        self.upsample_convs = nn.ModuleList()
        
        in_ch = feature_channels[-1]
        
        for i, out_ch in enumerate(num_features):
            self.upsample_convs.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
                )
            )
            
            self.decoder_blocks.append(
                nn.Sequential(
                    nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True)
                )
            )
            
            in_ch = out_ch
        
        # Depth prediction head
        self.depth_head = nn.Sequential(
            nn.Conv2d(num_features[-1], num_features[-1], kernel_size=3, padding=1),
            nn.BatchNorm2d(num_features[-1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_features[-1], 1, kernel_size=1),
            nn.Sigmoid()
        )
    
    def forward(self, features):
        """
        Args:
            features: List of features from teacher [f1, f2, f3, f4]
        Returns:
            depth_map: Relative depth map [B, 1, H, W] in [0, 1]
        """
        x = features[-1]  # Start from deepest feature
        
        for upsample, decoder in zip(self.upsample_convs, self.decoder_blocks):
            x = upsample(x)
            x = decoder(x)
        
        depth_map = self.depth_head(x)
        
        # Ensure output size is 256x256
        if depth_map.shape[-2:] != (self.output_size, self.output_size):
            depth_map = F.interpolate(depth_map, size=(self.output_size, self.output_size),
                                     mode='bilinear', align_corners=False)
        
        return depth_map