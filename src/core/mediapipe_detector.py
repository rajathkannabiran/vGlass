"""
MediaPipe-based face detection with 468 facial landmarks.
This provides much more accurate eye detection than OpenCV Haar Cascades.
"""

import cv2
import numpy as np
from typing import Dict, Tuple
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import urllib.request
import os

class MediaPipeFaceDetector:
    """High-quality face detection using MediaPipe Face Landmarker."""
    
    # MediaPipe Face Mesh landmark indices
    LEFT_EYE_INDICES = [33, 133, 160, 159, 158, 157, 173, 144]  # Left eye contour
    RIGHT_EYE_INDICES = [362, 263, 387, 386, 385, 384, 398, 373]  # Right eye contour
    LEFT_IRIS_CENTER = 468  # Left iris center (most accurate)
    RIGHT_IRIS_CENTER = 473  # Right iris center (most accurate)
    NOSE_TIP = 1
    NOSE_BRIDGE = 168
    
    def __init__(self, model_path: str = None):
        """
        Initialize MediaPipe Face Landmarker.
        
        Args:
            model_path: Path to face_landmarker.task model file.
                       If None, will download automatically.
        """
        if model_path is None:
            model_path = self._download_model()
        
        # Create Face Landmarker
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)
        print("✅ MediaPipe Face Landmarker initialized (468 landmarks)")
    
    def _download_model(self) -> str:
        """Download MediaPipe face landmarker model if not present."""
        model_dir = "models"
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, "face_landmarker.task")
        
        if os.path.exists(model_path):
            print(f"✅ Model found: {model_path}")
            return model_path
        
        print("📥 Downloading MediaPipe face landmarker model...")
        model_url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        
        try:
            import ssl
            import certifi
            
            # Create SSL context with certifi certificates
            ssl_context = ssl.create_default_context(cafile=certifi.where())
            
            # Download with SSL context
            with urllib.request.urlopen(model_url, context=ssl_context) as response:
                with open(model_path, 'wb') as out_file:
                    out_file.write(response.read())
            
            print(f"✅ Model downloaded: {model_path}")
            return model_path
        except Exception as e:
            # Fallback: try without SSL verification (not recommended for production)
            try:
                ssl_context = ssl._create_unverified_context()
                with urllib.request.urlopen(model_url, context=ssl_context) as response:
                    with open(model_path, 'wb') as out_file:
                        out_file.write(response.read())
                print(f"✅ Model downloaded: {model_path}")
                return model_path
            except Exception as e2:
                raise RuntimeError(f"Failed to download model: {e2}\n\nPlease download manually from:\n{model_url}\nand save to: {model_path}")
    
    def detect_landmarks(self, image: np.ndarray) -> Dict:
        """
        Detect facial landmarks using MediaPipe.
        
        Args:
            image: BGR image from OpenCV
            
        Returns:
            Dictionary with landmark data including accurate eye positions
        """
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        
        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        
        # Detect face landmarks
        detection_result = self.detector.detect(mp_image)
        
        if not detection_result.face_landmarks:
            raise ValueError("No face detected")
        
        # Get first face landmarks
        landmarks = detection_result.face_landmarks[0]
        
        # Use iris centers if available (landmarks 468-477 for iris)
        # Iris centers are more accurate than eye contour average
        if len(landmarks) >= 478:
            # Use precise iris centers
            left_eye = self._get_pixel_coords(landmarks[self.LEFT_IRIS_CENTER], width, height)
            right_eye = self._get_pixel_coords(landmarks[self.RIGHT_IRIS_CENTER], width, height)
        else:
            # Fall back to eye contour average
            left_eye = self._get_eye_center(landmarks, self.LEFT_EYE_INDICES, width, height)
            right_eye = self._get_eye_center(landmarks, self.RIGHT_EYE_INDICES, width, height)
        
        # Get nose bridge for reference
        nose_bridge = self._get_pixel_coords(landmarks[self.NOSE_BRIDGE], width, height)
        
        # Calculate measurements
        eye_distance = np.linalg.norm(np.array(left_eye) - np.array(right_eye))
        face_angle = np.degrees(np.arctan2(right_eye[1] - left_eye[1], 
                                           right_eye[0] - left_eye[0]))
        
        # Calculate face dimensions
        face_width = self._calculate_face_width(landmarks, width, height)
        face_height = self._calculate_face_height(landmarks, width, height)
        
        return {
            'left_eye': left_eye,
            'right_eye': right_eye,
            'nose_bridge': nose_bridge,
            'eye_distance': eye_distance,
            'face_angle': face_angle,
            'landmarks': landmarks,
            'face_width': face_width,
            'face_height': face_height,
            'detection_method': 'mediapipe'
        }
    
    def _get_eye_center(self, landmarks, eye_indices: list, width: int, height: int) -> Tuple[int, int]:
        """Calculate eye center from multiple eye contour points."""
        eye_points = [self._get_pixel_coords(landmarks[idx], width, height) 
                     for idx in eye_indices]
        
        # Calculate centroid
        center_x = int(np.mean([p[0] for p in eye_points]))
        center_y = int(np.mean([p[1] for p in eye_points]))
        
        return (center_x, center_y)
    
    def _get_pixel_coords(self, landmark, width: int, height: int) -> Tuple[int, int]:
        """Convert normalized landmark coordinates to pixel coordinates."""
        return (int(landmark.x * width), int(landmark.y * height))
    
    def _calculate_face_width(self, landmarks, width: int, height: int) -> float:
        """Calculate face width from cheekbone landmarks."""
        # Use cheekbone points for face width
        left_cheek = self._get_pixel_coords(landmarks[234], width, height)
        right_cheek = self._get_pixel_coords(landmarks[454], width, height)
        return np.linalg.norm(np.array(left_cheek) - np.array(right_cheek))
    
    def _calculate_face_height(self, landmarks, width: int, height: int) -> float:
        """Calculate face height from forehead to chin."""
        # Use forehead to chin for face height
        forehead = self._get_pixel_coords(landmarks[10], width, height)
        chin = self._get_pixel_coords(landmarks[152], width, height)
        return np.linalg.norm(np.array(forehead) - np.array(chin))
    
    def get_all_landmarks(self, image: np.ndarray) -> np.ndarray:
        """
        Get all 468 facial landmarks as pixel coordinates.
        Useful for visualization and debugging.
        
        Returns:
            Array of shape (468, 2) with (x, y) coordinates
        """
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width = image.shape[:2]
        
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        detection_result = self.detector.detect(mp_image)
        
        if not detection_result.face_landmarks:
            raise ValueError("No face detected")
        
        landmarks = detection_result.face_landmarks[0]
        
        # Convert all landmarks to pixel coordinates
        points = np.array([
            [int(lm.x * width), int(lm.y * height)]
            for lm in landmarks
        ])
        
        return points
