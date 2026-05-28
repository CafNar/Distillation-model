import torch
import torch.nn.functional as F
import cv2
import numpy as np
from PIL import Image
import argparse
import os

from models.efficientnet_student import EfficientNetLite4Student


class RelativeDepthInference:
    """Inference for relative depth estimation"""
    
    def __init__(self, checkpoint_path, device='cuda', input_size=256):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.input_size = input_size
        
        # Load student model
        self.model = EfficientNetLite4Student(
            pretrained=False,
            output_size=input_size
        ).to(self.device)
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['student_state_dict'])
        self.model.eval()
        
        print(f"Model loaded from {checkpoint_path}")
        print(f"Input size: {input_size}x{input_size}")
    
    def preprocess_image(self, image):
        """Preprocess input image"""
        # Resize to input size
        image_resized = cv2.resize(image, (self.input_size, self.input_size))
        
        # Convert to tensor
        image_tensor = torch.from_numpy(image_resized).float()
        image_tensor = image_tensor.permute(2, 0, 1) / 255.0
        image_tensor = image_tensor.unsqueeze(0)  # Add batch dimension
        
        return image_tensor.to(self.device)
    
    @torch.no_grad()
    def predict(self, image):
        """
        Predict relative depth from input image
        
        Args:
            image: numpy array [H, W, 3] in RGB format
        Returns:
            depth: numpy array [H, W] relative depth in [0, 1]
        """
        # Preprocess
        input_tensor = self.preprocess_image(image)
        
        # Forward pass
        depth_map = self.model(input_tensor)
        
        # Convert to numpy
        depth_np = depth_map[0, 0].cpu().numpy()
        
        # Resize back to original size if needed
        if depth_np.shape != image.shape[:2]:
            depth_np = cv2.resize(depth_np, (image.shape[1], image.shape[0]))
        
        return depth_np
    
    def predict_from_path(self, image_path):
        """Predict depth from image file path"""
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        depth = self.predict(image)
        
        return depth
    
    def visualize(self, image, depth, save_path=None):
        """Visualize image and depth prediction"""
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        
        # Input image
        axes[0].imshow(image)
        axes[0].set_title('Input Image')
        axes[0].axis('off')
        
        # Depth prediction
        im = axes[1].imshow(depth, cmap='plasma', vmin=0, vmax=1)
        axes[1].set_title('Relative Depth')
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved visualization to {save_path}")
        else:
            plt.show()


def main():
    parser = argparse.ArgumentParser(description='Relative Depth Inference')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--input', type=str, required=True, help='Input image path')
    parser.add_argument('--output', type=str, default=None, help='Output depth map path')
    parser.add_argument('--size', type=int, default=256, help='Input size')
    parser.add_argument('--device', type=str, default='cuda', help='Device')
    
    args = parser.parse_args()
    
    # Initialize inference
    inferencer = RelativeDepthInference(
        checkpoint_path=args.checkpoint,
        device=args.device,
        input_size=args.size
    )
    
    # Predict depth
    depth = inferencer.predict_from_path(args.input)
    
    # Save depth map if specified
    if args.output:
        # Normalize to 0-255 for saving
        depth_uint8 = (depth * 255).astype(np.uint8)
        cv2.imwrite(args.output, depth_uint8)
        print(f"Saved depth map to {args.output}")
    
    # Visualize
    image = cv2.imread(args.input)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    inferencer.visualize(image, depth)


if __name__ == '__main__':
    main()