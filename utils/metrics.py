import torch
import numpy as np


def compute_relative_depth_metrics(pred, target, mask=None):
    """
    Compute metrics for relative depth estimation
    
    Args:
        pred: Predicted relative depth [B, 1, H, W] in [0, 1]
        target: Ground truth relative depth [B, 1, H, W] in [0, 1]
        mask: Optional valid pixels mask
    
    Returns:
        metrics: Dictionary of metrics
    """
    # Flatten
    if mask is not None:
        pred = pred[mask > 0]
        target = target[mask > 0]
    else:
        pred = pred.view(-1)
        target = target.view(-1)
    
    # Remove invalid values
    valid_mask = (target > 0) & (target < 1)
    pred = pred[valid_mask]
    target = target[valid_mask]
    
    # Align prediction to target scale
    pred_aligned, _, _ = align_scale_shift(pred, target)
    
    # Absolute relative error
    abs_rel = torch.mean(torch.abs(pred_aligned - target) / target)
    
    # Squared relative error
    sq_rel = torch.mean(((pred_aligned - target) ** 2) / target)
    
    # RMSE
    rmse = torch.sqrt(torch.mean((pred_aligned - target) ** 2))
    
    # RMSE log
    log_diff = torch.log(pred_aligned + 1e-6) - torch.log(target + 1e-6)
    rmse_log = torch.sqrt(torch.mean(log_diff ** 2))
    
    # Threshold accuracy
    thresh = torch.max(target / pred_aligned, pred_aligned / target)
    delta1 = (thresh < 1.25).float().mean()
    delta2 = (thresh < 1.25 ** 2).float().mean()
    delta3 = (thresh < 1.25 ** 3).float().mean()
    
    metrics = {
        'abs_rel': abs_rel.item(),
        'sq_rel': sq_rel.item(),
        'rmse': rmse.item(),
        'rmse_log': rmse_log.item(),
        'delta1': delta1.item(),
        'delta2': delta2.item(),
        'delta3': delta3.item()
    }
    
    return metrics


def align_scale_shift(pred, target):
    """Align prediction to target using optimal scale and shift"""
    pred_mean = pred.mean()
    target_mean = target.mean()
    
    cov = ((pred - pred_mean) * (target - target_mean)).sum()
    var = ((pred - pred_mean) ** 2).sum()
    
    scale = cov / (var + 1e-6)
    shift = target_mean - scale * pred_mean
    
    pred_aligned = scale * pred + shift
    
    return pred_aligned, scale, shift