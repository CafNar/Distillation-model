import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalGlobalConv(nn.Module):
    """
    Local-Global Convolution module from DisDepth paper
    Enhances CNN with global context without retraining backbone
    """
    
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        
        # Local branch - standard convolution
        self.local_branch = nn.Conv2d(
            in_channels, out_channels, 
            kernel_size=kernel_size, stride=stride, 
            padding=padding, bias=False
        )
        
        # Global branch - captures global context via average pooling
        self.global_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_fc = nn.Conv2d(out_channels, out_channels, kernel_size=1)
        self.global_relu = nn.ReLU(inplace=True)
        
        # Batch norm and activation
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        batch_size, _, h, w = x.shape
        
        # Local branch
        local_out = self.local_branch(x)
        
        # Global branch
        global_out = self.global_conv(x)
        global_out = self.global_pool(global_out)
        global_out = self.global_fc(global_out)
        global_out = self.global_relu(global_out)
        global_out = F.interpolate(global_out, size=(h, w), mode='bilinear', align_corners=False)
        
        # Combine
        out = local_out + global_out
        out = self.bn(out)
        out = self.relu(out)
        
        return out


class LGConvBottleneck(nn.Module):
    """
    Bottleneck block with LG-Conv for deeper networks
    """
    
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        
        hidden_channels = out_channels // expansion
        
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        
        self.conv2 = LocalGlobalConv(hidden_channels, hidden_channels, stride=stride)
        
        self.conv3 = nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        residual = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        out += self.shortcut(residual)
        out = self.relu(out)
        
        return out