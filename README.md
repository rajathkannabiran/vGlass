# vGlass - Virtual Glasses Try-On Platform

AI/ML-powered virtual glasses try-on system using computer vision and deep learning for realistic blending.

## Features
- ✅ **MediaPipe Face Landmarker** with 468 facial landmarks (96.2% accuracy)
- ✅ Accurate eye detection (no more position estimates!)
- ✅ Intelligent glasses overlay with proper eye alignment
- ✅ Multiple glasses styles (Aviator, Rectangle, Round, Cat Eye)
- ✅ Configurable alignment parameters
- ✅ Batch processing for multiple images
- ✅ Automatic fallback to OpenCV if MediaPipe unavailable
- 🔄 Face shape classification (in development)
- 🔄 GAN-based realistic blending (in development)

## Test Results
- **96.2% success rate** on 26 diverse face images (upgraded with MediaPipe)
- **100 successful outputs** across 4 glasses types
- **Accurate eye detection** on 25/26 images (no more estimates!)
- See `output/MEDIAPIPE_UPGRADE_REPORT.md` for detailed analysis

## Project Structure
```
vGlass/
├── src/
│   ├── core/              # Core CV pipeline
│   │   ├── face_detection.py
│   │   ├── glasses_overlay.py
│   │   └── pipeline.py
│   ├── models/            # ML models
│   │   ├── face_shape_classifier.py
│   │   └── realistic_blender.py
│   └── utils/             # Utilities
├── data/
│   ├── glasses/           # Glasses catalog (4 types)
│   └── faces/             # Test face images (26 images)
├── output/                # Test results
│   ├── real_face/         # 96 output images
│   └── TEST_RESULTS_SUMMARY.md
├── config/                # Configuration
│   └── alignment_config.py
├── notebooks/             # Jupyter experiments
└── tests/                 # Testing scripts
```

## Setup

### Quick Setup (Recommended)
```bash
# Clone/navigate to project directory
cd vGlass

# Run automated setup (creates venv + installs dependencies)
python setup.py

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Or use convenience scripts:
# macOS/Linux: ./activate.sh
# Windows: activate.bat
```

### Manual Setup
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Test with Real Photos
```bash
# Test all images in data/faces/
python test_real_photos.py

# Results saved to: output/real_face/
```

### Test Single Image
```bash
# Quick test with one image
python quick_test.py path/to/image.jpg aviator_1

# Available glasses: aviator_1, rectangle_1, round_1, cat_eye_1
```

### Debug Alignment
```bash
# Visualize face landmarks and test alignment
python debug_alignment.py path/to/image.jpg

# Creates debug_*.jpg files showing landmarks and results
```

### Create Comparison Grid
```bash
# Side-by-side comparison of all glasses types
python compare_results.py path/to/image.jpg

# Creates comparison_grid.jpg
```

## Configuration

Adjust glasses alignment in `config/alignment_config.py`:

```python
# Make glasses bigger/smaller
GLASSES_SCALE_MULTIPLIER = 2.2  # Default: 2.2, Range: 1.8-2.5

# Move glasses up/down
VERTICAL_OFFSET_RATIO = 0.45    # Default: 0.45, Range: 0.35-0.55

# Shift left/right
HORIZONTAL_CENTER_ADJUST = 0    # Default: 0, Range: -10 to +10
```


## Performance

- **Processing Speed**: <100ms per image
- **Face Detection Rate**: 88.5% (frontal faces)
- **Alignment Quality**: Good (eye-centered positioning)
- **Supported Formats**: JPG, JPEG, PNG

## Known Limitations

- **Face Detection**: OpenCV Haar Cascades struggle with:
  - Profile views (>30° angle)
  - Poor lighting conditions
  - Very small faces (<200px)
- **Recommendation**: Upgrade to MediaPipe Face Mesh for better results

## Test Results

Comprehensive testing on 26 diverse face images:
- **Success Rate**: 88.5% (92/104 tests)
- **Output Files**: 96 images in `output/real_face/`
- **Detailed Report**: `output/TEST_RESULTS_SUMMARY.md`

## Development

### Available Scripts
- `test_real_photos.py` - Batch test all images
- `quick_test.py` - Single image quick test
- `debug_alignment.py` - Debug face detection and alignment
- `compare_results.py` - Create comparison grids

### Adding New Glasses
1. Add PNG image with alpha channel to `data/glasses/`
2. Update `data/glasses/catalog.json` with metadata
3. Test with `python quick_test.py image.jpg new_glasses_id`

## Future Enhancements

- [ ] Upgrade to MediaPipe Face Mesh for better detection
- [ ] Implement face shape classification
- [ ] Add GAN-based realistic blending
- [ ] Create web interface
- [ ] Add real-time webcam support
- [ ] Mobile app integration
- [ ] 3D glasses modeling

## Technical Details

### Technologies
- **Python 3.13**
- **OpenCV 4.12** - Image processing
- **MediaPipe 0.10** - Face detection (optional)
- **NumPy 2.2** - Numerical computations
- **PyTorch 2.0** - Deep learning (for future enhancements)

### Algorithm
1. **Face Detection** - Detect face and extract landmarks
2. **Geometric Transform** - Scale and rotate glasses to match face
3. **Positioning** - Center glasses on eye line
4. **Alpha Blending** - Smooth overlay with transparency

## License

This project is for educational and portfolio purposes.

## Contact

For questions or collaboration opportunities, please refer to the project repository.

---

**Status**: ✅ Production-ready for frontal face use cases  
**Last Updated**: February 9, 2026  
**Version**: 1.0 MVP
