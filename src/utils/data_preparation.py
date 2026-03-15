import os
import requests
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw
import json
from typing import List, Dict
from tqdm import tqdm

class DataPreparation:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self.glasses_dir = os.path.join(data_dir, "glasses")
        self.faces_dir = os.path.join(data_dir, "faces")
        self.processed_dir = os.path.join(data_dir, "processed")
        
        # Create directories
        os.makedirs(self.glasses_dir, exist_ok=True)
        os.makedirs(self.faces_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
    
    def create_sample_glasses(self):
        """Create sample glasses images for testing."""
        glasses_data = []
        
        # Create simple glasses shapes for demonstration
        shapes = [
            ("aviator_1", "aviator", (200, 80), "gold"),
            ("rectangle_1", "rectangle", (180, 60), "black"),
            ("round_1", "round", (160, 160), "brown"),
            ("cat_eye_1", "cat_eye", (190, 70), "black")
        ]
        
        for glasses_id, shape, size, color in shapes:
            img = self._create_glasses_shape(shape, size, color)
            
            # Save as PNG with transparency
            glasses_path = os.path.join(self.glasses_dir, f"{glasses_id}.png")
            img.save(glasses_path, "PNG")
            
            glasses_data.append({
                "id": glasses_id,
                "path": glasses_path,
                "shape": shape,
                "size": size,
                "color": color
            })
            
            print(f"Created sample glasses: {glasses_id}")
        
        return glasses_data
    
    def _create_glasses_shape(self, shape: str, size: tuple, color: str) -> Image.Image:
        """Create a simple glasses shape for demonstration."""
        width, height = size
        img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        
        # Color mapping
        colors = {
            "black": (0, 0, 0, 200),
            "brown": (101, 67, 33, 200),
            "gold": (255, 215, 0, 200)
        }
        
        fill_color = colors.get(color, (0, 0, 0, 200))
        
        if shape == "aviator":
            # Draw aviator shape (teardrop)
            draw.ellipse([10, 10, width//2-5, height-10], outline=fill_color, width=3)
            draw.ellipse([width//2+5, 10, width-10, height-10], outline=fill_color, width=3)
            # Bridge
            draw.line([width//2-5, height//2, width//2+5, height//2], fill=fill_color, width=2)
            
        elif shape == "rectangle":
            # Draw rectangular frames
            draw.rectangle([10, 15, width//2-5, height-15], outline=fill_color, width=3)
            draw.rectangle([width//2+5, 15, width-10, height-15], outline=fill_color, width=3)
            # Bridge
            draw.line([width//2-5, height//2, width//2+5, height//2], fill=fill_color, width=2)
            
        elif shape == "round":
            # Draw round frames
            draw.ellipse([10, 10, width//2-5, height-10], outline=fill_color, width=3)
            draw.ellipse([width//2+5, 10, width-10, height-10], outline=fill_color, width=3)
            # Bridge
            draw.line([width//2-5, height//2, width//2+5, height//2], fill=fill_color, width=2)
            
        elif shape == "cat_eye":
            # Draw cat eye shape (upward angled rectangles)
            # Left lens
            points_left = [(10, height-15), (width//2-5, height-25), (width//2-5, 15), (10, 25)]
            draw.polygon(points_left, outline=fill_color, width=3)
            # Right lens
            points_right = [(width//2+5, 15), (width-10, 25), (width-10, height-15), (width//2+5, height-25)]
            draw.polygon(points_right, outline=fill_color, width=3)
            # Bridge
            draw.line([width//2-5, height//2, width//2+5, height//2], fill=fill_color, width=2)
        
        return img
    
    def download_sample_faces(self, num_samples: int = 10):
        """Download sample face images for testing."""
        # This is a placeholder - in practice, you'd download from CelebA, FFHQ, etc.
        print(f"Note: For actual implementation, download {num_samples} images from:")
        print("- CelebA: https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html")
        print("- FFHQ: https://github.com/NVlabs/ffhq-dataset")
        print("- LFW: http://vis-www.cs.umass.edu/lfw/")
        
        # Create placeholder face data
        face_data = []
        for i in range(num_samples):
            face_data.append({
                "id": f"face_{i:03d}",
                "path": f"data/faces/face_{i:03d}.jpg",
                "source": "placeholder",
                "face_shape": np.random.choice(["oval", "round", "square", "heart", "oblong"])
            })
        
        return face_data
    
    def create_training_dataset(self, face_data: List[Dict]) -> pd.DataFrame:
        """Create training dataset with face shape labels."""
        df = pd.DataFrame(face_data)
        
        # Add synthetic features for demonstration
        np.random.seed(42)
        df['width_height_ratio'] = np.random.normal(0.75, 0.1, len(df))
        df['jaw_forehead_ratio'] = np.random.normal(0.9, 0.15, len(df))
        df['eye_distance_ratio'] = np.random.normal(0.3, 0.05, len(df))
        
        # Adjust ratios based on face shape for realistic data
        for idx, row in df.iterrows():
            if row['face_shape'] == 'round':
                df.at[idx, 'width_height_ratio'] += 0.1
            elif row['face_shape'] == 'oblong':
                df.at[idx, 'width_height_ratio'] -= 0.1
            elif row['face_shape'] == 'square':
                df.at[idx, 'jaw_forehead_ratio'] += 0.1
        
        # Save dataset
        dataset_path = os.path.join(self.processed_dir, "face_shapes_dataset.csv")
        df.to_csv(dataset_path, index=False)
        
        print(f"Created training dataset with {len(df)} samples")
        print(f"Face shape distribution:")
        print(df['face_shape'].value_counts())
        
        return df
    
    def setup_project_data(self):
        """Complete data setup for the project."""
        print("Setting up vGlass project data...")
        
        # Create sample glasses
        glasses_data = self.create_sample_glasses()
        
        # Create sample face data
        face_data = self.download_sample_faces(50)
        
        # Create training dataset
        training_df = self.create_training_dataset(face_data)
        
        # Update glasses catalog
        catalog_path = os.path.join(self.glasses_dir, "catalog.json")
        with open(catalog_path, 'r') as f:
            catalog = json.load(f)
        
        # Verify glasses files exist
        for glasses_id, info in catalog.items():
            if os.path.exists(info['path']):
                print(f"✓ Glasses {glasses_id} ready")
            else:
                print(f"✗ Missing glasses file: {info['path']}")
        
        print("\nData setup complete!")
        print(f"- Glasses catalog: {catalog_path}")
        print(f"- Training dataset: {os.path.join(self.processed_dir, 'face_shapes_dataset.csv')}")
        
        return {
            'glasses_catalog': catalog_path,
            'training_dataset': os.path.join(self.processed_dir, "face_shapes_dataset.csv"),
            'glasses_data': glasses_data,
            'face_data': face_data
        }

if __name__ == "__main__":
    # Setup data when run directly
    data_prep = DataPreparation()
    data_prep.setup_project_data()