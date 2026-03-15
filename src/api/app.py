from flask import Flask, request, jsonify
import base64
import cv2
import numpy as np
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from core.pipeline import VGlassPipeline

app = Flask(__name__)

# Initialize pipeline
GLASSES_CATALOG_PATH = "../data/glasses/catalog.json"
MODEL_PATH = "../experiments/face_shape_model.pkl"

try:
    pipeline = VGlassPipeline(GLASSES_CATALOG_PATH, MODEL_PATH)
    print("Pipeline initialized successfully!")
except Exception as e:
    print(f"Warning: Pipeline initialization failed: {e}")
    pipeline = None

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'pipeline_ready': pipeline is not None,
        'available_glasses': list(pipeline.glasses_overlay.glasses_catalog.keys()) if pipeline else []
    })

@app.route('/glasses', methods=['GET'])
def get_glasses_catalog():
    """Get available glasses catalog."""
    if not pipeline:
        return jsonify({'error': 'Pipeline not initialized'}), 500
    
    return jsonify({
        'glasses': pipeline.glasses_overlay.glasses_catalog
    })

@app.route('/try_on', methods=['POST'])
def try_on_glasses():
    """Main endpoint for virtual glasses try-on."""
    if not pipeline:
        return jsonify({'error': 'Pipeline not initialized'}), 500
    
    try:
        data = request.json
        
        # Validate input
        if 'image' not in data or 'glasses_id' not in data:
            return jsonify({'error': 'Missing image or glasses_id'}), 400
        
        user_image_base64 = data['image']
        glasses_id = data['glasses_id']
        use_realistic_blending = data.get('realistic_blending', True)
        
        # Decode image
        try:
            image_data = base64.b64decode(user_image_base64)
            nparr = np.frombuffer(image_data, np.uint8)
            user_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if user_image is None:
                return jsonify({'error': 'Invalid image data'}), 400
                
        except Exception as e:
            return jsonify({'error': f'Image decoding failed: {str(e)}'}), 400
        
        # Process image
        result = pipeline.process_image(user_image, glasses_id, use_realistic_blending)
        
        if not result['success']:
            return jsonify({'error': result['error']}), 400
        
        # Encode result image
        _, buffer = cv2.imencode('.jpg', result['result_image'])
        result_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'success': True,
            'result_image': result_base64,
            'face_shape': result.get('face_shape'),
            'shape_confidence': result.get('shape_confidence'),
            'recommendations': result.get('recommendations', []),
            'glasses_id': glasses_id
        })
        
    except Exception as e:
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500

@app.route('/batch_process', methods=['POST'])
def batch_process():
    """Batch processing endpoint."""
    if not pipeline:
        return jsonify({'error': 'Pipeline not initialized'}), 500
    
    try:
        data = request.json
        images = data.get('images', [])
        glasses_id = data.get('glasses_id')
        
        if not images or not glasses_id:
            return jsonify({'error': 'Missing images or glasses_id'}), 400
        
        results = []
        
        for i, image_base64 in enumerate(images):
            try:
                # Decode image
                image_data = base64.b64decode(image_base64)
                nparr = np.frombuffer(image_data, np.uint8)
                user_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                # Process
                result = pipeline.process_image(user_image, glasses_id)
                
                if result['success']:
                    _, buffer = cv2.imencode('.jpg', result['result_image'])
                    result_base64 = base64.b64encode(buffer).decode('utf-8')
                    
                    results.append({
                        'index': i,
                        'success': True,
                        'result_image': result_base64,
                        'face_shape': result.get('face_shape'),
                        'shape_confidence': result.get('shape_confidence')
                    })
                else:
                    results.append({
                        'index': i,
                        'success': False,
                        'error': result['error']
                    })
                    
            except Exception as e:
                results.append({
                    'index': i,
                    'success': False,
                    'error': str(e)
                })
        
        return jsonify({
            'total_processed': len(results),
            'successful': sum(1 for r in results if r['success']),
            'results': results
        })
        
    except Exception as e:
        return jsonify({'error': f'Batch processing failed: {str(e)}'}), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    print("Starting vGlass API server...")
    print("Available endpoints:")
    print("- GET  /health - Health check")
    print("- GET  /glasses - Get glasses catalog")
    print("- POST /try_on - Virtual try-on")
    print("- POST /batch_process - Batch processing")
    
    app.run(debug=True, host='0.0.0.0', port=5000)