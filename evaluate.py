import torch
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import yaml
import os

from models.efficientnet_student import EfficientNetLite4Student
from datasets.kitti_relative import KITTIRelativeDepthDataset
from utils.metrics import compute_relative_depth_metrics


class Evaluator:
    """Evaluate relative depth estimation model"""
    
    def __init__(self, config, checkpoint_path):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load student model
        self.student = EfficientNetLite4Student(
            pretrained=False,
            output_size=config['data']['height']
        ).to(self.device)
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.student.load_state_dict(checkpoint['student_state_dict'])
        self.student.eval()
        
        # Create data loader
        self.test_loader = self._create_dataloader()
    
    def _create_dataloader(self):
        """Create test data loader"""
        test_dataset = KITTIRelativeDepthDataset(
            data_dir=self.config['data']['data_dir'],
            split='test',
            height=self.config['data']['height'],
            width=self.config['data']['width'],
            augmentation=False
        )
        
        return DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.config['data']['num_workers'],
            pin_memory=True
        )
    
    @torch.no_grad()
    def evaluate(self):
        """Evaluate model on test set"""
        all_preds = []
        all_gts = []
        
        for batch in tqdm(self.test_loader, desc='Evaluating'):
            images = batch['image'].to(self.device)
            depths = batch['depth'].to(self.device)
            
            # Forward pass
            pred_depth = self.student(images)
            
            all_preds.append(pred_depth.cpu())
            all_gts.append(depths.cpu())
        
        # Concatenate all predictions
        preds = torch.cat(all_preds, dim=0)
        gts = torch.cat(all_gts, dim=0)
        
        # Compute metrics
        metrics = compute_relative_depth_metrics(preds, gts)
        
        # Print results
        print("\n=== Evaluation Results ===")
        print(f"Absolute Relative Error: {metrics['abs_rel']:.4f}")
        print(f"Squared Relative Error: {metrics['sq_rel']:.4f}")
        print(f"RMSE: {metrics['rmse']:.4f}")
        print(f"RMSE Log: {metrics['rmse_log']:.4f}")
        print(f"Delta1: {metrics['delta1']:.4f}")
        print(f"Delta2: {metrics['delta2']:.4f}")
        print(f"Delta3: {metrics['delta3']:.4f}")
        
        return metrics


def main():
    # Load configuration
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Run evaluation
    evaluator = Evaluator(config, './checkpoints_disdepth/stage2_best.pth')
    evaluator.evaluate()


if __name__ == '__main__':
    main()