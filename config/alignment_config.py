"""
Configuration for glasses alignment and positioning.
Adjust these values to fine-tune how glasses are positioned on faces.
"""

# Scaling configuration
GLASSES_SCALE_MULTIPLIER = 2.2  # How wide glasses should be relative to eye distance
                                 # Increase for larger glasses, decrease for smaller
                                 # Typical range: 1.8 - 2.5

# Vertical positioning
VERTICAL_OFFSET_RATIO = 0.45    # How high glasses sit (0.0 = at eye level, 0.5 = above eyes)
                                # Increase to move glasses up, decrease to move down
                                # Typical range: 0.35 - 0.55

# Horizontal positioning  
HORIZONTAL_CENTER_ADJUST = 0    # Pixels to shift left (-) or right (+)
                                # Use if glasses consistently off-center
                                # Typical range: -10 to +10

# Detection sensitivity
MIN_EYE_DISTANCE = 30           # Minimum eye distance in pixels (filters out false detections)
MAX_EYE_DISTANCE = 300          # Maximum eye distance in pixels

# Blending
ALPHA_BLUR_KERNEL = (5, 5)      # Gaussian blur for smooth edges (width, height)
                                # Larger = softer edges, smaller = sharper edges
SHADOW_STRENGTH = 0.1           # Shadow intensity (0.0 - 0.3)
