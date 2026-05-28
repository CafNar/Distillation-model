import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaleInvariantAlignmentLoss(nn.Module):
    """
    Scale-invariant loss for relative depth
    Aligns prediction to ground truth using optimal scale and shift
    """
    
    def __init__(self, lambda_val=0.5):
        super().__init__()
        self.lambda_val = lambda_val
    
    def forward(self, pred, target, mask=None):
        """
        Args:
            pred: Predicted relative depth [B, 1, H, W] in [0, 1]
            target: Ground truth relative depth [B, 1, H, W] in [0, 1]
            mask: Valid pixels mask [B, 1, H, W]
        """
        # Ensure same shape
        if pred.shape != target.shape:
            target = F.interpolate(target, size=pred.shape[-2:], mode='bilinear', align_corners=False)
        
        # Apply mask if provided
        if mask is not None:
            pred = pred[mask > 0]
            target = target[mask > 0]
        
        # Align prediction to target using optimal scale and shift
        pred_aligned, scale, shift = self._align_scale_shift(pred, target)
        
        # Scale-invariant log loss on aligned predictions
        log_pred = torch.log(pred_aligned + 1e-6)
        log_target = torch.log(target + 1e-6)
        
        diff = log_pred - log_target
        
        loss = torch.sqrt(torch.mean(diff ** 2) - self.lambda_val * (torch.mean(diff) ** 2))
        
        return loss
    
    def _align_scale_shift(self, pred, target):
        """
        Align prediction to target using optimal scale (a) and shift (b)
        Solve: min ||a*pred + b - target||^2
        """
        # Flatten
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        # Compute optimal scale and shift
        pred_mean = pred_flat.mean()
        target_mean = target_flat.mean()
        
        cov = ((pred_flat - pred_mean) * (target_flat - target_mean)).sum()
        var = ((pred_flat - pred_mean) ** 2).sum()
        
        scale = cov / (var + 1e-6)
        shift = target_mean - scale * pred_mean
        
        # Apply alignment
        pred_aligned = scale * pred + shift
        
        return pred_aligned, scale, shift


class GradientMatchingLoss(nn.Module):
    """
    Gradient matching loss for preserving depth discontinuities
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, pred, target, mask=None):
        # Compute gradients
        pred_dx = torch.abs(pred[:, :, :, 1:] - pred[:, :, :, :-1])
        pred_dy = torch.abs(pred[:, :, 1:, :] - pred[:, :, :-1, :])
        
        target_dx = torch.abs(target[:, :, :, 1:] - target[:, :, :, :-1])
        target_dy = torch.abs(target[:, :, 1:, :] - target[:, :, :-1, :])
        
        if mask is not None:
            mask_dx = mask[:, :, :, 1:] * mask[:, :, :, :-1]
            mask_dy = mask[:, :, 1:, :] * mask[:, :, :-1, :]
            pred_dx = pred_dx[mask_dx > 0]
            pred_dy = pred_dy[mask_dy > 0]
            target_dx = target_dx[mask_dx > 0]
            target_dy = target_dy[mask_dy > 0]
        
        # L1 loss on gradients
        loss = F.l1_loss(pred_dx, target_dx) + F.l1_loss(pred_dy, target_dy)
        
        return loss


class RelativeDepthLoss(nn.Module):
    """
    Combined loss for relative depth estimation
    """
    
    def __init__(self, silog_weight=1.0, grad_weight=0.5):
        super().__init__()
        self.silog_loss = ScaleInvariantAlignmentLoss()
        self.grad_loss = GradientMatchingLoss()
        self.silog_weight = silog_weight
        self.grad_weight = grad_weight
    
    def forward(self, pred, target, mask=None):
        silog = self.silog_loss(pred, target, mask)
        grad = self.grad_loss(pred, target, mask)
        
        total = self.silog_weight * silog + self.grad_weight * grad
        
        return total