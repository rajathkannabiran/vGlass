import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os
from typing import Dict, List, Tuple

class FaceShapeClassifier:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.shape_labels = ['oval', 'round', 'square', 'heart', 'oblong']
        
    def extract_features(self, landmarks_data: Dict) -> np.ndarray:
        """Extract geometric features from facial landmarks for shape classification."""
        face_width = landmarks_data['face_width']
        face_height = landmarks_data['face_height']
        eye_distance = landmarks_data['eye_distance']
        
        # Calculate ratios and geometric features
        features = [
            face_width / face_height,  # Width-to-height ratio
            eye_distance / face_width,  # Eye distance relative to face width
            face_width / eye_distance,  # Face width relative to eye distance
            abs(landmarks_data['face_angle']),  # Face tilt
        ]
        
        # Add more sophisticated geometric features
        landmarks = landmarks_data['landmarks']
        
        # Jaw width (lower face)
        jaw_left = self._get_landmark_coords(landmarks.landmark[172])
        jaw_right = self._get_landmark_coords(landmarks.landmark[397])
        jaw_width = np.linalg.norm(np.array(jaw_left) - np.array(jaw_right))
        
        # Forehead width (upper face)
        forehead_left = self._get_landmark_coords(landmarks.landmark[21])
        forehead_right = self._get_landmark_coords(landmarks.landmark[251])
        forehead_width = np.linalg.norm(np.array(forehead_left) - np.array(forehead_right))
        
        # Cheekbone width (middle face)
        cheek_left = self._get_landmark_coords(landmarks.landmark[234])
        cheek_right = self._get_landmark_coords(landmarks.landmark[454])
        cheek_width = np.linalg.norm(np.array(cheek_left) - np.array(cheek_right))
        
        # Add width ratios
        features.extend([
            jaw_width / face_height,
            forehead_width / face_height,
            cheek_width / face_height,
            jaw_width / forehead_width,
            cheek_width / jaw_width
        ])
        
        return np.array(features)
    
    def _get_landmark_coords(self, landmark) -> Tuple[float, float]:
        return (landmark.x, landmark.y)
    
    def train(self, training_data: List[Dict], labels: List[str]) -> Dict:
        """Train the face shape classifier."""
        # Extract features from training data
        X = np.array([self.extract_features(data) for data in training_data])
        y = np.array(labels)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train SVM classifier
        self.model = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True)
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)
        
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'test_predictions': y_pred,
            'test_labels': y_test
        }
    
    def predict(self, landmarks_data: Dict) -> Tuple[str, float]:
        """Predict face shape from landmarks."""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        features = self.extract_features(landmarks_data).reshape(1, -1)
        features_scaled = self.scaler.transform(features)
        
        prediction = self.model.predict(features_scaled)[0]
        confidence = self.model.predict_proba(features_scaled).max()
        
        return prediction, confidence
    
    def get_glasses_recommendations(self, face_shape: str) -> List[str]:
        """Get glasses recommendations based on face shape."""
        recommendations = {
            'oval': ['aviator', 'rectangle', 'round', 'cat_eye'],
            'round': ['rectangle', 'square', 'aviator'],
            'square': ['round', 'oval', 'cat_eye'],
            'heart': ['aviator', 'round', 'rectangle'],
            'oblong': ['round', 'oversized', 'cat_eye']
        }
        
        return recommendations.get(face_shape, ['aviator', 'rectangle'])
    
    def save_model(self, filepath: str):
        """Save trained model and scaler."""
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'shape_labels': self.shape_labels
        }
        joblib.dump(model_data, filepath)
    
    def load_model(self, filepath: str):
        """Load trained model and scaler."""
        if os.path.exists(filepath):
            model_data = joblib.load(filepath)
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.shape_labels = model_data['shape_labels']
        else:
            raise FileNotFoundError(f"Model file not found: {filepath}")