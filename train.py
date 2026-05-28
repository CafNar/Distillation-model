import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import yaml
import os
from tensorboard import SummaryWriter

from models.depth_anything_teacher import DepthAnythingV2Teacher
from models.ghost_decoder import GhostDecoder
from losses.relative_depth_loss import RelativeDepthLoss
from datasets.kitti_relative import KITTIRelativeDepthDataset


class Stage1AcclimateTrainer:
    """
    Stage 1: Acclimate teacher features with ghost decoder
    Only train Feature Acclimation Modules (FAM)
    """
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create directories
        os.makedirs(config['checkpoint']['checkpoint_dir'], exist_ok=True)
        os.makedirs(config['logging']['log_dir'], exist_ok=True)
        
        # TensorBoard writer
        self.writer = SummaryWriter(config['logging']['log_dir'])
        
        # Initialize teacher model (Depth Anything V2 Small)
        self.teacher = DepthAnythingV2Teacher(
            encoder=config['teacher']['encoder'],
            pretrained=config['teacher']['pretrained'],
            input_size=config['data']['height']
        ).to(self.device)
        
        # Freeze teacher backbone
        for param in self.teacher.model.parameters():
            param.requires_grad = False
        
        # Initialize ghost decoder (copy of student decoder architecture)
        self.ghost_decoder = GhostDecoder(
            feature_channels=self.teacher.feature_channels,
            num_features=config['student']['decoder_channels'],
            output_size=config['data']['height']
        ).to(self.device)
        
        # Freeze ghost decoder initially
        for param in self.ghost_decoder.parameters():
            param.requires_grad = False
        
        # Only FAM modules are trainable
        for param in self.teacher.fams.parameters():
            param.requires_grad = True
        
        # Count trainable parameters
        trainable_params = sum(p.numel() for p in self.teacher.fams.parameters())
        print(f"Stage 1: Training FAM modules")
        print(f"Trainable parameters: {trainable_params:,}")
        
        # Loss function for relative depth
        self.criterion = RelativeDepthLoss(
            silog_weight=config['loss']['silog_weight'],
            grad_weight=config['loss']['grad_weight']
        )
        
        # Optimizer for FAM only
        self.optimizer = AdamW(
            self.teacher.fams.parameters(),
            lr=config['stage1']['learning_rate'],
            weight_decay=config['stage1']['weight_decay']
        )
        
        # Scheduler
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config['stage1']['epochs']
        )
        
        # Data loaders
        self.train_loader, self.val_loader = self._create_dataloaders()
    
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
            batch_size=self.config['stage1']['batch_size'],
            shuffle=True,
            num_workers=self.config['data']['num_workers'],
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config['stage1']['batch_size'],
            shuffle=False,
            num_workers=self.config['data']['num_workers'],
            pin_memory=True
        )
        
        return train_loader, val_loader
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.teacher.train()
        total_loss = 0
        
        pbar = tqdm(self.train_loader, desc=f'Stage 1 Epoch {epoch}')
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            depths = batch['depth'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            # Forward pass through teacher with FAM
            adapted_features = self.teacher.get_adapted_features(images)
            
            # Ghost decoder forward
            pred_depths = self.ghost_decoder(adapted_features)
            
            # Compute loss
            loss = self.criterion(pred_depths, depths, masks)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.teacher.fams.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            
            # Update progress bar
            pbar.set_postfix({'loss': loss.item()})
            
            # Log to TensorBoard
            if batch_idx % self.config['logging']['log_interval'] == 0:
                step = epoch * len(self.train_loader) + batch_idx
                self.writer.add_scalar('train/loss', loss.item(), step)
        
        avg_loss = total_loss / len(self.train_loader)
        return avg_loss
    
    def validate(self, epoch):
        """Validate the model"""
        self.teacher.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Validation'):
                images = batch['image'].to(self.device)
                depths = batch['depth'].to(self.device)
                masks = batch['mask'].to(self.device)
                
                # Forward pass
                adapted_features = self.teacher.get_adapted_features(images)
                pred_depths = self.ghost_decoder(adapted_features)
                
                # Compute loss
                loss = self.criterion(pred_depths, depths, masks)
                total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        
        # Log to TensorBoard
        self.writer.add_scalar('val/loss', avg_loss, epoch)
        
        return avg_loss
    
    def train(self):
        """Main training loop"""
        best_val_loss = float('inf')
        
        for epoch in range(self.config['stage1']['epochs']):
            # Train
            train_loss = self.train_epoch(epoch)
            
            # Validate
            val_loss = self.validate(epoch)
            
            # Update scheduler
            self.scheduler.step()
            
            # Save checkpoint
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                checkpoint = {
                    'epoch': epoch,
                    'fams_state_dict': self.teacher.fams.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': val_loss,
                }
                checkpoint_path = os.path.join(
                    self.config['checkpoint']['checkpoint_dir'], 
                    'stage1_best.pth'
                )
                torch.save(checkpoint, checkpoint_path)
                print(f"Saved best checkpoint with val_loss: {val_loss:.4f}")
            
            # Log epoch results
            print(f"Epoch {epoch}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            # Save checkpoint every N epochs
            if (epoch + 1) % self.config['checkpoint']['save_every'] == 0:
                checkpoint = {
                    'epoch': epoch,
                    'fams_state_dict': self.teacher.fams.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                }
                checkpoint_path = os.path.join(
                    self.config['checkpoint']['checkpoint_dir'], 
                    f'stage1_epoch_{epoch}.pth'
                )
                torch.save(checkpoint, checkpoint_path)
        
        self.writer.close()
        print("Stage 1 training completed!")


def main():
    # Load configuration
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create trainer and start training
    trainer = Stage1AcclimateTrainer(config)
    trainer.train()


if __name__ == '__main__':
    main()