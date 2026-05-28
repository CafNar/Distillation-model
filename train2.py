import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import yaml
import os
from tensorboard import SummaryWriter

from models.efficientnet_student import EfficientNetLite4Student
from models.depth_anything_teacher import DepthAnythingV2Teacher
from losses.relative_depth_loss import RelativeDepthLoss
from losses.attentive_kd_loss import AttentiveKnowledgeDistillationLoss, DepthDistillationLoss
from datasets.kitti_relative import KITTIRelativeDepthDataset


class Stage2DistillationTrainer:
    """
    Stage 2: Train student with knowledge distillation
    Student learns from adapted teacher features
    """
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create directories
        os.makedirs(config['checkpoint']['checkpoint_dir'], exist_ok=True)
        os.makedirs(config['logging']['log_dir'], exist_ok=True)
        
        # TensorBoard writer
        self.writer = SummaryWriter(config['logging']['log_dir'])
        
        # Initialize teacher model (Depth Anything V2 Small, frozen)
        self.teacher = DepthAnythingV2Teacher(
            encoder=config['teacher']['encoder'],
            pretrained=config['teacher']['pretrained'],
            input_size=config['data']['height']
        ).to(self.device)
        
        # Load trained FAM from Stage 1 if available
        stage1_checkpoint = config.get('stage1_checkpoint', '')
        if os.path.exists(stage1_checkpoint):
            checkpoint = torch.load(stage1_checkpoint, map_location=self.device)
            self.teacher.fams.load_state_dict(checkpoint['fams_state_dict'])
            print(f"Loaded Stage 1 checkpoint from {stage1_checkpoint}")
        
        # Freeze teacher completely
        for param in self.teacher.parameters():
            param.requires_grad = False
        
        # Initialize student model (EfficientNet-Lite4)
        self.student = EfficientNetLite4Student(
            pretrained=config['student']['pretrained'],
            output_size=config['data']['height']
        ).to(self.device)
        
        # Task loss for relative depth estimation
        self.task_criterion = RelativeDepthLoss(
            silog_weight=config['loss']['silog_weight'],
            grad_weight=config['loss']['grad_weight']
        )
        
        # Feature-level knowledge distillation loss
        self.feature_kd_criterion = AttentiveKnowledgeDistillationLoss(
            channels_list=self.teacher.feature_channels,
            reduction=config['loss']['kd_reduction']
        )
        
        # Output-level distillation loss
        self.output_kd_criterion = DepthDistillationLoss(temperature=1.0)
        
        # Optimizer for student
        self.optimizer = AdamW(
            self.student.parameters(),
            lr=config['stage2']['learning_rate'],
            weight_decay=config['stage2']['weight_decay']
        )
        
        # Scheduler
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config['stage2']['epochs']
        )
        
        # Data loaders
        self.train_loader, self.val_loader = self._create_dataloaders()
        
        # Print model info
        student_params = sum(p.numel() for p in self.student.parameters())
        teacher_params = sum(p.numel() for p in self.teacher.parameters())
        
        print(f"Stage 2: Training student with knowledge distillation")
        print(f"Teacher (Depth Anything V2 Small) parameters: {teacher_params:,}")
        print(f"Student (EfficientNet-Lite4) parameters: {student_params:,}")
        print(f"Compression ratio: {teacher_params / student_params:.1f}x")
    
    def _create_dataloaders(self):
        """Create train and validation data loaders"""
        train_dataset = KITTIRelativeDepthDataset(
            data_dir=self.config['data']['data_dir'],
            split='train',
            height=self.config['data']['height'],
            width=self.config['data']['width'],
            augmentation=True
        )
        
        val_dataset = KITTIRelativeDepthDataset(
            data_dir=self.config['data']['data_dir'],
            split='val',
            height=self.config['data']['height'],
            width=self.config['data']['width'],
            augmentation=False
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['stage2']['batch_size'],
            shuffle=True,
            num_workers=self.config['data']['num_workers'],
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config['stage2']['batch_size'],
            shuffle=False,
            num_workers=self.config['data']['num_workers'],
            pin_memory=True
        )
        
        return train_loader, val_loader
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.student.train()
        self.teacher.eval()
        
        total_task_loss = 0
        total_feat_kd_loss = 0
        total_out_kd_loss = 0
        
        pbar = tqdm(self.train_loader, desc=f'Stage 2 Epoch {epoch}')
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            depths = batch['depth'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            # Teacher forward pass (get adapted features and depth)
            with torch.no_grad():
                teacher_depth, teacher_features = self.teacher(
                    images, 
                    return_features=True, 
                    acclimated=True
                )
            
            # Student forward pass
            student_depth, student_features = self.student(images, return_features=True)
            
            # 1. Task loss (ground truth supervision)
            task_loss = self.task_criterion(student_depth, depths, masks)
            
            # 2. Feature-level Knowledge Distillation loss
            feat_kd_loss = self.feature_kd_criterion(
                teacher_features, 
                student_features,
                masks
            )
            
            # 3. Output-level Distillation loss
            out_kd_loss = self.output_kd_criterion(
                student_depth, 
                teacher_depth,
                masks
            )
            
            # Combined loss (following DisDepth paper)
            total_loss = (
                task_loss + 
                self.config['stage2']['kd_weight'] * feat_kd_loss +
                self.config['stage2']['out_kd_weight'] * out_kd_loss
            )
            
            # Backward pass
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.config['stage2']['grad_clip'])
            self.optimizer.step()
            
            total_task_loss += task_loss.item()
            total_feat_kd_loss += feat_kd_loss.item()
            total_out_kd_loss += out_kd_loss.item()
            
            # Update progress bar
            pbar.set_postfix({
                'task': f'{task_loss.item():.4f}',
                'feat_kd': f'{feat_kd_loss.item():.4f}',
                'out_kd': f'{out_kd_loss.item():.4f}'
            })
            
            # Log to TensorBoard
            if batch_idx % self.config['logging']['log_interval'] == 0:
                step = epoch * len(self.train_loader) + batch_idx
                self.writer.add_scalar('train/task_loss', task_loss.item(), step)
                self.writer.add_scalar('train/feat_kd_loss', feat_kd_loss.item(), step)
                self.writer.add_scalar('train/out_kd_loss', out_kd_loss.item(), step)
                self.writer.add_scalar('train/total_loss', total_loss.item(), step)
        
        avg_task_loss = total_task_loss / len(self.train_loader)
        avg_feat_kd_loss = total_feat_kd_loss / len(self.train_loader)
        avg_out_kd_loss = total_out_kd_loss / len(self.train_loader)
        
        return avg_task_loss, avg_feat_kd_loss, avg_out_kd_loss
    
    def validate(self, epoch):
        """Validate the model"""
        self.student.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validation'):
                images = batch['image'].to(self.device)
                depths = batch['depth'].to(self.device)
                masks = batch['mask'].to(self.device)
                
                # Student forward pass
                student_depth = self.student(images)
                
                # Compute loss
                loss = self.task_criterion(student_depth, depths, masks)
                total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        
        # Log to TensorBoard
        self.writer.add_scalar('val/loss', avg_loss, epoch)
        
        # Visualize predictions
        if epoch % self.config['logging']['visualize_every'] == 0:
            self._visualize_predictions(images[:4], student_depth[:4], depths[:4])
        
        return avg_loss
    
    def _visualize_predictions(self, images, pred_depths, gt_depths):
        """Visualize depth predictions"""
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(3, len(images), figsize=(4 * len(images), 12))
        
        for i in range(len(images)):
            # Input image
            img = images[i].cpu().permute(1, 2, 0).numpy()
            axes[0, i].imshow(img)
            axes[0, i].set_title('Input Image')
            axes[0, i].axis('off')
            
            # Predicted depth
            pred = pred_depths[i, 0].cpu().numpy()
            axes[1, i].imshow(pred, cmap='plasma', vmin=0, vmax=1)
            axes[1, i].set_title('Predicted Depth')
            axes[1, i].axis('off')
            
            # Ground truth depth
            gt = gt_depths[i, 0].cpu().numpy()
            axes[2, i].imshow(gt, cmap='plasma', vmin=0, vmax=1)
            axes[2, i].set_title('Ground Truth')
            axes[2, i].axis('off')
        
        plt.tight_layout()
        self.writer.add_figure('validation/predictions', fig, global_step=self.writer._get_step())
        plt.close()
    
    def train(self):
        """Main training loop"""
        best_val_loss = float('inf')
        
        for epoch in range(self.config['stage2']['epochs']):
            # Train
            task_loss, feat_kd_loss, out_kd_loss = self.train_epoch(epoch)
            
            # Validate
            val_loss = self.validate(epoch)
            
            # Update scheduler
            self.scheduler.step()
            
            # Save checkpoint
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                checkpoint = {
                    'epoch': epoch,
                    'student_state_dict': self.student.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': val_loss,
                }
                checkpoint_path = os.path.join(
                    self.config['checkpoint']['checkpoint_dir'], 
                    'stage2_best.pth'
                )
                torch.save(checkpoint, checkpoint_path)
                print(f"Saved best checkpoint with val_loss: {val_loss:.4f}")
            
            # Log epoch results
            print(f"Epoch {epoch}: Task Loss: {task_loss:.4f}, "
                  f"Feat KD: {feat_kd_loss:.4f}, Out KD: {out_kd_loss:.4f}, "
                  f"Val Loss: {val_loss:.4f}")
            
            # Save checkpoint every N epochs
            if (epoch + 1) % self.config['checkpoint']['save_every'] == 0:
                checkpoint = {
                    'epoch': epoch,
                    'student_state_dict': self.student.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                }
                checkpoint_path = os.path.join(
                    self.config['checkpoint']['checkpoint_dir'], 
                    f'stage2_epoch_{epoch}.pth'
                )
                torch.save(checkpoint, checkpoint_path)
        
        self.writer.close()
        print("Stage 2 training completed!")


def main():
    # Load configuration
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create trainer and start training
    trainer = Stage2DistillationTrainer(config)
    trainer.train()


if __name__ == '__main__':
    main()