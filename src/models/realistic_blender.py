import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from transformers import pipeline
from typing import Tuple, Optional
import torchvision.transforms as transforms

class RealisticBlender:
    def __init__(self, device: str = 'cpu'):
        self.device = device
        self.face_parser = None
        self.blending_model = None
        self._load_models()
    
    def _load_models(self):
        """Load pre-trained models for realistic blending."""
        try:
            # Only load if explicitly requested or available
            # For demo purposes, we'll skip heavy model loading
            print("Note: Using lightweight blending (heavy models disabled for demo)")
            self.face_parser = None
        except Exception as e:
            print(f"Warning: Could not load face parsing model: {e}")
            self.face_parser = None
    
    def enhance_blending(self, image: np.ndarray, glasses_overlay: np.ndarray, 
                        landmarks_data: dict) -> np.ndarray:
        """Apply realistic blending using face segmentation and advanced techniques."""
        
        # Method 1: Face segmentation-based blending
        if self.face_parser is not None:
            return self._segment_based_blending(image, glasses_overlay, landmarks_data)
        
        # Fallback: Advanced alpha blending with depth simulation
        return self._advanced_alpha_blending(image, glasses_overlay, landmarks_data)
    
    def _segment_based_blending(self, image: np.ndarray, glasses_overlay: np.ndarray,
                               landmarks_data: dict) -> np.ndarray:
        """Use face segmentation to create realistic occlusion effects."""
        try:
            # Convert to PIL for face parser
            from PIL import Image as PILImage
            pil_image = PILImage.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            
            # Get face segmentation
            segments = self.face_parser(pil_image)
            
            # Create masks for different face parts
            hair_mask = self._create_segment_mask(segments, ['hair'], image.shape[:2])
            skin_mask = self._create_segment_mask(segments, ['skin', 'nose'], image.shape[:2])
            
            # Apply glasses with proper occlusion
            result = self._apply_occlusion_blending(
                image, glasses_overlay, hair_mask, skin_mask, landmarks_data
            )
            
            return result
            
        except Exception as e:
            print(f"Segmentation blending failed: {e}")
            return self._advanced_alpha_blending(image, glasses_overlay, landmarks_data)
    
    def _create_segment_mask(self, segments: list, target_labels: list, 
                           image_shape: Tuple[int, int]) -> np.ndarray:
        """Create binary mask from segmentation results."""
        mask = np.zeros(image_shape, dtype=np.uint8)
        
        for segment in segments:
            if segment['label'].lower() in [label.lower() for label in target_labels]:
                # Convert PIL mask to numpy
                segment_mask = np.array(segment['mask'])
                mask = np.logical_or(mask, segment_mask)
        
        return mask.astype(np.uint8)
    
    def _apply_occlusion_blending(self, image: np.ndarray, glasses_overlay: np.ndarray,
                                 hair_mask: np.ndarray, skin_mask: np.ndarray,
                                 landmarks_data: dict) -> np.ndarray:
        """Apply glasses with realistic hair occlusion."""
        result = image.copy()
        
        # Calculate glasses position
        nose_x, nose_y = landmarks_data['nose_bridge']
        x_offset = nose_x - glasses_overlay.shape[1] // 2
        y_offset = nose_y - int(glasses_overlay.shape[0] * 0.4)
        
        # Ensure bounds
        y1, y2 = max(0, y_offset), min(image.shape[0], y_offset + glasses_overlay.shape[0])
        x1, x2 = max(0, x_offset), min(image.shape[1], x_offset + glasses_overlay.shape[1])
        
        gy1, gy2 = max(0, -y_offset), glasses_overlay.shape[0] - max(0, y_offset + glasses_overlay.shape[0] - image.shape[0])
        gx1, gx2 = max(0, -x_offset), glasses_overlay.shape[1] - max(0, x_offset + glasses_overlay.shape[1] - image.shape[1])
        
        if glasses_overlay.shape[2] == 4:
            glasses_region = glasses_overlay[gy1:gy2, gx1:gx2]
            alpha = glasses_region[:, :, 3] / 255.0
            
            # Get hair mask for this region
            hair_region = hair_mask[y1:y2, x1:x2]
            
            # Reduce alpha where hair is present (hair occludes glasses)
            alpha_adjusted = alpha * (1 - hair_region * 0.7)
            
            # Apply shadow effect on skin
            shadow_strength = 0.15
            skin_region = skin_mask[y1:y2, x1:x2]
            
            for c in range(3):
                # Apply glasses
                result[y1:y2, x1:x2, c] = (
                    glasses_region[:, :, c] * alpha_adjusted +
                    result[y1:y2, x1:x2, c] * (1 - alpha_adjusted)
                )
                
                # Apply subtle shadow on skin
                result[y1:y2, x1:x2, c] = result[y1:y2, x1:x2, c] * (
                    1 - skin_region * alpha * shadow_strength
                )
        
        return result
    
    def _advanced_alpha_blending(self, image: np.ndarray, glasses_overlay: np.ndarray,
                                landmarks_data: dict) -> np.ndarray:
        """Advanced alpha blending with depth simulation and lighting effects."""
        result = image.copy()
        
        # Calculate position
        nose_x, nose_y = landmarks_data['nose_bridge']
        x_offset = nose_x - glasses_overlay.shape[1] // 2
        y_offset = nose_y - int(glasses_overlay.shape[0] * 0.4)
        
        # Bounds checking
        y1, y2 = max(0, y_offset), min(image.shape[0], y_offset + glasses_overlay.shape[0])
        x1, x2 = max(0, x_offset), min(image.shape[1], x_offset + glasses_overlay.shape[1])
        
        gy1, gy2 = max(0, -y_offset), glasses_overlay.shape[0] - max(0, y_offset + glasses_overlay.shape[0] - image.shape[0])
        gx1, gx2 = max(0, -x_offset), glasses_overlay.shape[1] - max(0, x_offset + glasses_overlay.shape[1] - image.shape[1])
        
        if glasses_overlay.shape[2] == 4:
            glasses_region = glasses_overlay[gy1:gy2, gx1:gx2]
            alpha = glasses_region[:, :, 3] / 255.0
            
            # Create depth-based shadow
            shadow_mask = self._create_shadow_mask(alpha, glasses_region.shape[:2])
            
            # Apply Gaussian blur for smoother blending
            alpha_smooth = cv2.GaussianBlur(alpha, (5, 5), 0)
            shadow_smooth = cv2.GaussianBlur(shadow_mask, (7, 7), 0)
            
            for c in range(3):
                # Apply glasses with smooth alpha
                result[y1:y2, x1:x2, c] = (
                    glasses_region[:, :, c] * alpha_smooth +
                    result[y1:y2, x1:x2, c] * (1 - alpha_smooth)
                )
                
                # Apply shadow effect
                result[y1:y2, x1:x2, c] = result[y1:y2, x1:x2, c] * (1 - shadow_smooth * 0.1)
        
        return result
    
    def _create_shadow_mask(self, alpha: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
        """Create realistic shadow mask based on glasses alpha channel."""
        # Create shadow slightly offset and blurred
        shadow = np.zeros(shape, dtype=np.float32)
        
        # Offset shadow down and right slightly
        offset_y, offset_x = 3, 2
        
        if offset_y < shape[0] and offset_x < shape[1]:
            shadow[offset_y:, offset_x:] = alpha[:-offset_y, :-offset_x] * 0.3
        
        return shadow
    
    def add_reflections(self, image: np.ndarray, glasses_region: Tuple[int, int, int, int]) -> np.ndarray:
        """Add subtle reflections to glasses lenses."""
        result = image.copy()
        x1, y1, x2, y2 = glasses_region
        
        # Create simple reflection effect
        lens_region = result[y1:y2, x1:x2]
        
        # Add subtle highlight
        highlight = np.ones_like(lens_region, dtype=np.float32) * 0.1
        
        # Apply highlight with gradient
        for i in range(lens_region.shape[0]):
            for j in range(lens_region.shape[1]):
                distance_from_top_left = np.sqrt(i**2 + j**2)
                if distance_from_top_left < min(lens_region.shape) * 0.3:
                    factor = 1 - (distance_from_top_left / (min(lens_region.shape) * 0.3))
                    result[y1+i, x1+j] = np.clip(
                        result[y1+i, x1+j] + highlight[i, j] * factor * 255, 0, 255
                    )
        
        return result