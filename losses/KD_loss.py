import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentiveKnowledgeDistillationLoss(nn.Module):
    """
    Attentive Knowledge Distillation Loss from DisDepth paper
    Uses learned attention masks to focus on important regions
    """
    
    def __init__(self, channels_list, reduction=4):
        super().__init__()
        
        # Separate attention modules for each scale
        self.attention_modules = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch, ch // reduction, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(ch // reduction, 1, kernel_size=1),
                nn.Sigmoid()
            ) for ch in channels_list
        ])
        
        # Temperature for softening
        self.temperature = 1.0
    
    def forward(self, teacher_features, student_features, mask=None):
        """
        Args:
            teacher_features: List of features from teacher (adapted)
            student_features: List of features from student
            mask: Optional mask for valid regions
        Returns:
            loss: Total distillation loss
        """
        total_loss = 0.0
        num_levels = len(teacher_features)
        
        for i, (t_feat, s_feat, attn) in enumerate(zip(teacher_features, student_features, self.attention_modules)):
            # Ensure same spatial dimensions
            if t_feat.shape[-2:] != s_feat.shape[-2:]:
                s_feat = F.interpolate(s_feat, size=t_feat.shape[-2:], mode='bilinear', align_corners=False)
            
            # Generate attention mask from teacher features
            attention_mask = attn(t_feat)
            
            # Apply mask if provided
            if mask is not None:
                mask_resized = F.interpolate(mask.float(), size=t_feat.shape[-2:], mode='nearest')
                attention_mask = attention_mask * mask_resized
            
            # Normalize features for better distillation
            t_feat_norm = F.normalize(t_feat, dim=1)
            s_feat_norm = F.normalize(s_feat, dim=1)
            
            # Weighted MSE loss with cosine similarity
            mse_loss = torch.mean(attention_mask * ((t_feat - s_feat) ** 2))
            cos_loss = 1 - torch.mean(attention_mask * (t_feat_norm * s_feat_norm).sum(dim=1, keepdim=True))
            
            # Combined loss for this level
            level_loss = mse_loss + 0.5 * cos_loss
            
            # Weight by level importance (deeper features are more important)
            weight = (i + 1) / num_levels
            total_loss += weight * level_loss / num_levels
        
        return total_loss


class DepthDistillationLoss(nn.Module):
    """
    Output-level distillation loss for relative depth
    """
    
    def __init__(self, temperature=1.0):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, student_depth, teacher_depth, mask=None):
        """
        Distill depth predictions at output level
        """
        # Ensure same spatial dimensions
        if student_depth.shape != teacher_depth.shape:
            student_depth = F.interpolate(student_depth, size=teacher_depth.shape[-2:],
                                         mode='bilinear', align_corners=False)
        
        # Apply mask
        if mask is not None:
            mask_resized = F.interpolate(mask.float(), size=teacher_depth.shape[-2:], mode='nearest')
            student_depth = student_depth[mask_resized > 0]
            teacher_depth = teacher_depth[mask_resized > 0]
        
        # L1 loss on depth values
        loss = F.l1_loss(student_depth, teacher_depth)
        
        return loss