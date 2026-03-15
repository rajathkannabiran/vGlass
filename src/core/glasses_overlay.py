import cv2
import numpy as np
from typing import Dict, Tuple
import json
import os
import sys

# Add config to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from config.alignment_config import (
    GLASSES_SCALE_MULTIPLIER,
    VERTICAL_OFFSET_RATIO,
    HORIZONTAL_CENTER_ADJUST,
    ALPHA_BLUR_KERNEL
)

class GlassesOverlay:
    def __init__(self, glasses_catalog_path: str):
        self.glasses_catalog = self._load_catalog(glasses_catalog_path)
    
    def _load_catalog(self, catalog_path: str) -> Dict:
        """Load glasses catalog with metadata."""
        if os.path.exists(catalog_path):
            with open(catalog_path, 'r') as f:
                return json.load(f)
        return {}
    
    def overlay_glasses(self, image: np.ndarray, glasses_id: str, landmarks_data: Dict) -> np.ndarray:
        """Apply glasses overlay with realistic positioning and blending."""
        if glasses_id not in self.glasses_catalog:
            raise ValueError(f"Glasses ID {glasses_id} not found in catalog")
        
        glasses_info = self.glasses_catalog[glasses_id]
        glasses = cv2.imread(glasses_info['path'], cv2.IMREAD_UNCHANGED)
        
        if glasses is None:
            raise ValueError(f"Could not load glasses image: {glasses_info['path']}")
        
        # Transform glasses to fit face (with adaptive scaling)
        transformed_glasses = self._transform_glasses(glasses, landmarks_data, glasses_info)
        
        # Calculate position (with per-glasses calibration)
        position = self._calculate_position(transformed_glasses, landmarks_data, glasses_info)
        
        # Apply advanced blending
        result = self._blend_glasses(image, transformed_glasses, position)
        
        return result
    
    def _transform_glasses(self, glasses: np.ndarray, landmarks_data: Dict, glasses_info: Dict) -> np.ndarray:
        """Scale and rotate glasses to match face orientation with adaptive scaling."""
        # Calculate adaptive scale based on face proportions and glasses style
        target_width = self._calculate_adaptive_scale(landmarks_data, glasses_info)
        scale = target_width / glasses.shape[1]
        glasses_scaled = cv2.resize(glasses, None, fx=scale, fy=scale)
        
        # Rotate to match face angle
        # NOTE: We negate the face_angle because:
        # - face_angle represents the tilt of the eye line
        # - We want glasses to align WITH the eye line, not rotate relative to it
        # - If right eye is higher (negative dy), face_angle is negative
        # - But we need positive rotation (counter-clockwise) to tilt glasses left
        center = (glasses_scaled.shape[1] // 2, glasses_scaled.shape[0] // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, -landmarks_data['face_angle'], 1.0)
        
        # Calculate new dimensions after rotation
        cos_angle = abs(rotation_matrix[0, 0])
        sin_angle = abs(rotation_matrix[0, 1])
        new_width = int((glasses_scaled.shape[0] * sin_angle) + (glasses_scaled.shape[1] * cos_angle))
        new_height = int((glasses_scaled.shape[0] * cos_angle) + (glasses_scaled.shape[1] * sin_angle))
        
        # Adjust rotation matrix for new center
        rotation_matrix[0, 2] += (new_width / 2) - center[0]
        rotation_matrix[1, 2] += (new_height / 2) - center[1]
        
        glasses_rotated = cv2.warpAffine(
            glasses_scaled, rotation_matrix, (new_width, new_height),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT
        )
        
        return glasses_rotated
    
    def _calculate_adaptive_scale(self, landmarks_data: Dict, glasses_info: Dict) -> float:
        """Calculate adaptive scale based on face proportions and glasses style."""
        eye_distance = landmarks_data['eye_distance']
        face_width = landmarks_data.get('face_width', eye_distance * 3.0)
        
        # Get per-glasses calibration or use default
        calibration = glasses_info.get('calibration', {})
        base_multiplier = calibration.get('scale_multiplier', GLASSES_SCALE_MULTIPLIER)
        
        # Calculate eye-to-face ratio for adaptive adjustment
        eye_to_face_ratio = eye_distance / face_width
        
        # More sophisticated adjustment based on face proportions
        # Typical ratio is 0.30-0.35, but can vary from 0.25 to 0.45
        if eye_to_face_ratio > 0.42:  # Very wide-set eyes
            multiplier = base_multiplier * 0.88  # Reduce significantly
        elif eye_to_face_ratio > 0.38:  # Wide-set eyes
            multiplier = base_multiplier * 0.92
        elif eye_to_face_ratio > 0.35:  # Slightly wide
            multiplier = base_multiplier * 0.96
        elif eye_to_face_ratio < 0.25:  # Very close-set eyes
            multiplier = base_multiplier * 1.12
        elif eye_to_face_ratio < 0.28:  # Close-set eyes
            multiplier = base_multiplier * 1.06
        else:  # Normal proportions (0.28-0.35)
            multiplier = base_multiplier
        
        # Adjust for face angle - tilted faces need different scaling
        face_angle = abs(landmarks_data.get('face_angle', 0))
        if face_angle > 15:  # Significant tilt
            # Reduce glasses width for tilted faces to avoid overhang
            angle_factor = 1.0 - (min(face_angle - 15, 15) / 100)  # Max 15% reduction
            multiplier *= angle_factor
        
        # Calculate perspective adjustment (faces closer to camera need slight adjustment)
        perspective_factor = self._calculate_perspective_factor(landmarks_data)
        multiplier *= perspective_factor
        
        return eye_distance * multiplier
    
    def _calculate_perspective_factor(self, landmarks_data: Dict) -> float:
        """Calculate perspective adjustment based on face size in image."""
        face_width = landmarks_data.get('face_width', 0)
        
        if face_width == 0:
            return 1.0
        
        # Expected face width at standard distance (empirically determined)
        expected_width = 250
        
        # Calculate distance factor
        distance_factor = face_width / expected_width
        
        # Apply subtle perspective correction
        # Closer faces (larger) get slightly smaller glasses
        # Further faces (smaller) get slightly larger glasses
        if distance_factor > 1.2:  # Very close
            return 0.95
        elif distance_factor < 0.8:  # Very far
            return 1.05
        else:
            return 1.0
    
    def _calculate_position(self, glasses: np.ndarray, landmarks_data: Dict, glasses_info: Dict) -> Tuple[int, int]:
        """Calculate optimal glasses position on face with per-glasses calibration."""
        # Use eye positions for accurate alignment
        left_eye = landmarks_data['left_eye']
        right_eye = landmarks_data['right_eye']
        
        # Calculate center point between eyes
        eye_center_x = (left_eye[0] + right_eye[0]) // 2
        eye_center_y = (left_eye[1] + right_eye[1]) // 2
        
        # Get per-glasses calibration or use defaults
        calibration = glasses_info.get('calibration', {})
        vertical_offset_ratio = calibration.get('vertical_offset', VERTICAL_OFFSET_RATIO)
        horizontal_adjust = calibration.get('horizontal_offset', HORIZONTAL_CENTER_ADJUST)
        
        # Adjust vertical position based on face angle
        # Tilted faces need glasses positioned slightly differently
        face_angle = abs(landmarks_data.get('face_angle', 0))
        if face_angle > 10:
            # For tilted faces, move glasses slightly up to compensate
            angle_adjustment = min(face_angle - 10, 20) * 0.01  # Max 20% adjustment
            vertical_offset_ratio += angle_adjustment
        
        # Position glasses centered on eye line
        x_offset = eye_center_x - glasses.shape[1] // 2 + horizontal_adjust
        y_offset = eye_center_y - int(glasses.shape[0] * vertical_offset_ratio)
        
        return (x_offset, y_offset)
    
    def _blend_glasses(self, image: np.ndarray, glasses: np.ndarray, position: Tuple[int, int]) -> np.ndarray:
        """Advanced blending with alpha channel and edge smoothing."""
        x_offset, y_offset = position
        result = image.copy()
        
        # Ensure glasses fit within image bounds
        y1, y2 = max(0, y_offset), min(image.shape[0], y_offset + glasses.shape[0])
        x1, x2 = max(0, x_offset), min(image.shape[1], x_offset + glasses.shape[1])
        
        # Adjust glasses region accordingly
        gy1, gy2 = max(0, -y_offset), glasses.shape[0] - max(0, y_offset + glasses.shape[0] - image.shape[0])
        gx1, gx2 = max(0, -x_offset), glasses.shape[1] - max(0, x_offset + glasses.shape[1] - image.shape[1])
        
        if glasses.shape[2] == 4:  # Has alpha channel
            glasses_region = glasses[gy1:gy2, gx1:gx2]
            alpha = glasses_region[:, :, 3] / 255.0
            
            # Apply Gaussian blur to alpha for smoother edges (using config)
            alpha_blurred = cv2.GaussianBlur(alpha, ALPHA_BLUR_KERNEL, 0)
            
            for c in range(3):
                result[y1:y2, x1:x2, c] = (
                    glasses_region[:, :, c] * alpha_blurred +
                    result[y1:y2, x1:x2, c] * (1 - alpha_blurred)
                )
        else:
            # Simple overlay without alpha
            result[y1:y2, x1:x2] = glasses[gy1:gy2, gx1:gx2, :3]
        
        return result