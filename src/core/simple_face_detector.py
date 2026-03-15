import cv2
import numpy as np
from typing import Dict, Tuple

class SimpleFaceDetector:
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        print("✅ Using OpenCV face detection")
    
    def detect_landmarks(self, image: np.ndarray) -> Dict:
        """Simple face detection using OpenCV."""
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
            # Estimate eye positions
            left_eye = (x + w//3, y + h//3)
            right_eye = (x + 2*w//3, y + h//3)
        
        nose_bridge = (x + w//2, y + int(h*0.6))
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
            'face_height': h
        }