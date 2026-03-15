import cv2
import numpy as np
import os
import sys
from typing import Dict, Tuple, Optional

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from core.face_detection import FaceDetector
from core.glasses_overlay import GlassesOverlay
from models.face_shape_classifier import FaceShapeClassifier
from models.realistic_blender import RealisticBlender

class VGlassPipeline:
    def __init__(self, glasses_catalog_path: str, model_path: Optional[str] = None):
        try:
            self.face_detector = FaceDetector()
            print("✅ Face detector initialized")
        except Exception as e:
            print(f"⚠️ Face detector failed: {e}")
            self.face_detector = None
            
        try:
            self.glasses_overlay = GlassesOverlay(glasses_catalog_path)
            print("✅ Glasses overlay initialized")
        except Exception as e:
            print(f"❌ Glasses overlay failed: {e}")
            raise e
            
        self.face_classifier = FaceShapeClassifier()
        
        try:
            self.realistic_blender = RealisticBlender()
            print("✅ Realistic blender initialized")
        except Exception as e:
            print(f"⚠️ Realistic blender failed, using basic blending: {e}")
            self.realistic_blender = None
        
        # Load pre-trained face shape model if available
        if model_path and os.path.exists(model_path):
            try:
                self.face_classifier.load_model(model_path)
                print("✅ Face shape model loaded")
            except Exception as e:
                print(f"⚠️ Model loading failed: {e}")
    
    def process_image(self, image: np.ndarray, glasses_id: str, 
                     use_realistic_blending: bool = True) -> Dict:
        """Complete pipeline: detect face, overlay glasses, apply realistic blending."""
        try:
            # Step 1: Detect face and extract landmarks
            landmarks_data = self.face_detector.detect_landmarks(image)
            
            # Step 2: Classify face shape (if model is trained)
            face_shape = None
            shape_confidence = 0.0
            recommendations = []
            
            if self.face_classifier.model is not None:
                try:
                    face_shape, shape_confidence = self.face_classifier.predict(landmarks_data)
                    recommendations = self.face_classifier.get_glasses_recommendations(face_shape)
                except Exception as e:
                    print(f"Face shape classification failed: {e}")
            
            # Step 3: Apply glasses overlay
            glasses_applied = self.glasses_overlay.overlay_glasses(
                image, glasses_id, landmarks_data
            )
            
            # Step 4: Apply realistic blending
            if use_realistic_blending and self.realistic_blender is not None:
                try:
                    final_result = self.realistic_blender.enhance_blending(
                        image, glasses_applied, landmarks_data
                    )
                except Exception as e:
                    print(f"Realistic blending failed, using basic overlay: {e}")
                    final_result = glasses_applied
            else:
                final_result = glasses_applied
            
            return {
                'success': True,
                'result_image': final_result,
                'landmarks_data': landmarks_data,
                'face_shape': face_shape,
                'shape_confidence': shape_confidence,
                'recommendations': recommendations,
                'glasses_id': glasses_id
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'result_image': image
            }
    
    def batch_process(self, image_paths: list, glasses_id: str, 
                     output_dir: str) -> Dict:
        """Process multiple images in batch."""
        results = []
        
        os.makedirs(output_dir, exist_ok=True)
        
        for i, image_path in enumerate(image_paths):
            try:
                # Load image
                image = cv2.imread(image_path)
                if image is None:
                    results.append({'path': image_path, 'success': False, 'error': 'Could not load image'})
                    continue
                
                # Process image
                result = self.process_image(image, glasses_id)
                
                if result['success']:
                    # Save result
                    output_path = os.path.join(output_dir, f'result_{i}_{os.path.basename(image_path)}')
                    cv2.imwrite(output_path, result['result_image'])
                    result['output_path'] = output_path
                
                result['input_path'] = image_path
                results.append(result)
                
            except Exception as e:
                results.append({'path': image_path, 'success': False, 'error': str(e)})
        
        return {
            'total_processed': len(results),
            'successful': sum(1 for r in results if r.get('success', False)),
            'failed': sum(1 for r in results if not r.get('success', False)),
            'results': results
        }
    
    def evaluate_pipeline(self, test_images: list, ground_truth_shapes: list = None) -> Dict:
        """Evaluate pipeline performance on test dataset."""
        metrics = {
            'face_detection_success_rate': 0,
            'processing_times': [],
            'shape_classification_accuracy': 0,
            'total_images': len(test_images)
        }
        
        successful_detections = 0
        correct_shape_predictions = 0
        
        import time
        
        for i, image_path in enumerate(test_images):
            try:
                image = cv2.imread(image_path)
                if image is None:
                    continue
                
                start_time = time.time()
                
                # Test face detection
                try:
                    landmarks_data = self.face_detector.detect_landmarks(image)
                    successful_detections += 1
                    
                    # Test shape classification if ground truth available
                    if (ground_truth_shapes and i < len(ground_truth_shapes) and 
                        self.face_classifier.model is not None):
                        predicted_shape, _ = self.face_classifier.predict(landmarks_data)
                        if predicted_shape == ground_truth_shapes[i]:
                            correct_shape_predictions += 1
                
                except Exception:
                    pass
                
                processing_time = time.time() - start_time
                metrics['processing_times'].append(processing_time)
                
            except Exception:
                continue
        
        metrics['face_detection_success_rate'] = successful_detections / len(test_images)
        metrics['average_processing_time'] = np.mean(metrics['processing_times'])
        
        if ground_truth_shapes and self.face_classifier.model is not None:
            metrics['shape_classification_accuracy'] = correct_shape_predictions / min(len(test_images), len(ground_truth_shapes))
        
        return metrics