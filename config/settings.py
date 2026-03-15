# vGlass Configuration

# Data paths
DATA_DIR = "data"
GLASSES_DIR = "data/glasses"
FACES_DIR = "data/faces"
PROCESSED_DIR = "data/processed"

# Model paths
MODELS_DIR = "experiments"
FACE_SHAPE_MODEL = "experiments/face_shape_model.pkl"

# Glasses catalog
GLASSES_CATALOG = "data/glasses/catalog.json"

# Processing settings
DEFAULT_IMAGE_SIZE = (640, 480)
MAX_FACE_COUNT = 1
DETECTION_CONFIDENCE = 0.5

# Face shape classification
FACE_SHAPES = ["oval", "round", "square", "heart", "oblong"]
FEATURE_NAMES = [
    "width_height_ratio",
    "jaw_forehead_ratio", 
    "eye_distance_ratio",
    "face_angle",
    "jaw_width_ratio",
    "forehead_width_ratio",
    "cheek_width_ratio"
]

# Glasses overlay settings
GLASSES_SCALE_FACTOR = 1.15
BRIDGE_OFFSET_RATIO = 0.4
ALPHA_BLUR_KERNEL = (5, 5)
SHADOW_STRENGTH = 0.15

# API settings
API_HOST = "0.0.0.0"
API_PORT = 5000
MAX_IMAGE_SIZE = 5 * 1024 * 1024  # 5MB
ALLOWED_EXTENSIONS = ['.jpg', '.jpeg', '.png']

# Performance settings
BATCH_SIZE = 10
PROCESSING_TIMEOUT = 30  # seconds