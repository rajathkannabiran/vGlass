"""
Face detection module with MediaPipe and OpenCV fallback.
"""

import cv2
import numpy as np
from typing import Dict, Tuple

# Try to import MediaPipe detector first
try:
    from src.core.mediapipe_detector import MediaPipeFaceDetector
    MEDIAPIPE_AVAILABLE = True
except Exception as e:
    MEDIAPIPE_AVAILABLE = False
    print(f"⚠️  MediaPipe not available: {e}")

class FaceDetector:
    """
    Face detector with automatic fallback from MediaPipe to OpenCV.
    MediaPipe provides 468 landmarks with high accuracy.
    OpenCV Haar Cascades is the fallback with lower accuracy.
    """
    
    def __init__(self, use_mediapipe: bool = True):
        """
        Initialize face detector.
        
        Args:
            use_mediapipe: If True, use MediaPipe (more accurate). 
                          If False or unavailable, fall back to OpenCV.
        """
        self.use_mediapipe = use_mediapipe and MEDIAPIPE_AVAILABLE
        
        # Always initialize OpenCV as fallback
        self._init_opencv_detector()
        
        if self.use_mediapipe:
            try:
                self.mediapipe_detector = MediaPipeFaceDetector()
                return
            except Exception as e:
                print(f"⚠️  MediaPipe initialization failed: {e}")
                print("⚠️  Falling back to OpenCV Haar Cascades (lower accuracy)")
                self.use_mediapipe = False
    
    def _init_opencv_detector(self):
        """Initialize OpenCV-based face detection as fallback."""
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
    
    def detect_landmarks(self, image: np.ndarray) -> Dict:
        """
        Extract facial landmarks and key measurements.
        
        Args:
            image: BGR image from OpenCV
            
        Returns:
            Dictionary with landmark data including eye positions
        """
        if self.use_mediapipe:
            try:
                return self.mediapipe_detector.detect_landmarks(image)
            except Exception as e:
                # MediaPipe failed on this specific image, try OpenCV fallback
                print(f"⚠️  MediaPipe detection failed: {e}")
                print("⚠️  Attempting OpenCV fallback...")
                return self._detect_opencv(image)
        else:
            return self._detect_opencv(image)
    
    def _detect_opencv(self, image: np.ndarray) -> Dict:
        """OpenCV-based detection (fallback method)."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        
        if len(faces) == 0:
            raise ValueError("No face detected")
        
        # Use the largest face
        face = max(faces, key=lambda x: x[2] * x[3])
        x, y, w, h = face
        
        # Detect eyes within face region
        face_roi = gray[y:y+h, x:x+w]
        eyes = self.eye_cascade.detectMultiScale(face_roi)
        
        if len(eyes) >= 2:
            # Sort eyes by x coordinate
            eyes = sorted(eyes, key=lambda e: e[0])
            left_eye = (x + eyes[0][0] + eyes[0][2]//2, y + eyes[0][1] + eyes[0][3]//2)
            right_eye = (x + eyes[1][0] + eyes[1][2]//2, y + eyes[1][1] + eyes[1][3]//2)
        else:
            # Estimate eye positions (less accurate)
            left_eye = (x + w//3, y + h//3)
            right_eye = (x + 2*w//3, y + h//3)
        
        nose_bridge = (x + w//2, y + h//2)
        eye_dist = np.linalg.norm(np.array(left_eye) - np.array(right_eye))
        angle = np.degrees(np.arctan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0]))
        
        # Create mock landmarks for compatibility
        mock_landmarks = type('MockLandmarks', (), {
            'landmark': [type('MockPoint', (), {'x': 0.5, 'y': 0.5})() for _ in range(500)]
        })()
        
        return {
            'left_eye': left_eye,
            'right_eye': right_eye,
            'nose_bridge': nose_bridge,
            'eye_distance': eye_dist,
            'face_angle': angle,
            'landmarks': mock_landmarks,
            'face_width': w,
            'face_height': h,
            'detection_method': 'opencv'
        }
