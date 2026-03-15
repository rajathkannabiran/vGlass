"""
Run real glasses overlay on real face images.
Combines every face in data/faces/ with a sample of glasses from data/realglass/
and saves results to output/real_glass/
"""
import cv2
import numpy as np
import os
import sys
import glob
import random

sys.path.insert(0, os.path.dirname(__file__))
from src.core.mediapipe_detector import MediaPipeFaceDetector
from config.alignment_config import (
    GLASSES_SCALE_MULTIPLIER,
    VERTICAL_OFFSET_RATIO,
    HORIZONTAL_CENTER_ADJUST,
    ALPHA_BLUR_KERNEL,
)

FACES_DIR = "data/faces"
GLASSES_DIR = "data/realglass"
OUTPUT_DIR = "output/real_glass"
GLASSES_PER_FACE = 5  # random glasses per face

os.makedirs(OUTPUT_DIR, exist_ok=True)

detector = MediaPipeFaceDetector(model_path="models/face_landmarker.task")


def crop_transparent_padding(img):
    """Crop away fully-transparent border pixels so content is tight."""
    if img.shape[2] != 4:
        return img, 0, 0
    alpha = img[:, :, 3]
    rows = np.any(alpha > 10, axis=1)
    cols = np.any(alpha > 10, axis=0)
    if not rows.any() or not cols.any():
        return img, 0, 0
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    cropped = img[rmin:rmax+1, cmin:cmax+1]
    return cropped, cmin, rmin


def overlay_glasses_on_face(face_img, glasses_img, landmarks):
    """Position, scale, rotate and blend a glasses PNG onto a face."""
    left_eye = landmarks['left_eye']
    right_eye = landmarks['right_eye']
    eye_distance = landmarks['eye_distance']
    face_angle = landmarks['face_angle']
    face_width = landmarks.get('face_width', eye_distance * 3.0)
    nose_bridge = landmarks.get('nose_bridge')

    # --- Step 1: crop transparent padding (fixes rotation artifacts) ---
    g, _, _ = crop_transparent_padding(glasses_img)
    content_h, content_w = g.shape[:2]
    aspect = content_w / max(content_h, 1)

    # --- Step 2: adaptive scale based on face width, not just eye distance ---
    # Use face_width as primary reference — glasses should span ~85-95% of face
    base_target = face_width * 0.88

    # For very wide/thin glasses (high aspect ratio), boost width so lenses cover eyes
    if aspect > 3.0:
        base_target *= 1.15
    elif aspect > 2.5:
        base_target *= 1.05

    # Fine-tune based on eye-to-face ratio
    eye_to_face = eye_distance / face_width
    if eye_to_face > 0.42:
        base_target *= 0.92
    elif eye_to_face < 0.25:
        base_target *= 1.08

    scale = base_target / content_w
    g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    # --- Step 3: rotate to match face tilt (only if significant) ---
    if abs(face_angle) > 0.5:
        cy, cx = g.shape[0] // 2, g.shape[1] // 2
        M = cv2.getRotationMatrix2D((cx, cy), -face_angle, 1.0)
        cos_a, sin_a = abs(M[0, 0]), abs(M[0, 1])
        nw = int(g.shape[0] * sin_a + g.shape[1] * cos_a)
        nh = int(g.shape[0] * cos_a + g.shape[1] * sin_a)
        M[0, 2] += nw / 2 - cx
        M[1, 2] += nh / 2 - cy
        g = cv2.warpAffine(g, M, (nw, nh), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_TRANSPARENT)

    # --- Step 4: position using nose bridge as vertical anchor ---
    ecx = (left_eye[0] + right_eye[0]) // 2
    ecy = (left_eye[1] + right_eye[1]) // 2

    # Horizontal: center on midpoint between eyes
    x_off = ecx - g.shape[1] // 2 + HORIZONTAL_CENTER_ADJUST

    # Vertical: anchor so glasses bridge sits at nose bridge level
    # The "bridge" of the glasses is roughly at vertical center of the content
    if nose_bridge is not None:
        # Place vertical center of glasses at a point between eye center and nose bridge
        anchor_y = int(ecy * 0.55 + nose_bridge[1] * 0.45)
    else:
        anchor_y = ecy
    y_off = anchor_y - g.shape[0] // 2

    # --- Step 5: blend ---
    result = face_img.copy()
    y1 = max(0, y_off)
    y2 = min(face_img.shape[0], y_off + g.shape[0])
    x1 = max(0, x_off)
    x2 = min(face_img.shape[1], x_off + g.shape[1])
    gy1 = max(0, -y_off)
    gy2 = g.shape[0] - max(0, y_off + g.shape[0] - face_img.shape[0])
    gx1 = max(0, -x_off)
    gx2 = g.shape[1] - max(0, x_off + g.shape[1] - face_img.shape[1])

    if y2 <= y1 or x2 <= x1:
        return result

    region = g[gy1:gy2, gx1:gx2]
    if region.shape[2] == 4:
        alpha = cv2.GaussianBlur(region[:, :, 3] / 255.0, ALPHA_BLUR_KERNEL, 0)
        for c in range(3):
            result[y1:y2, x1:x2, c] = (
                region[:, :, c] * alpha +
                result[y1:y2, x1:x2, c] * (1 - alpha)
            ).astype(np.uint8)
    else:
        result[y1:y2, x1:x2] = region[:, :, :3]
    return result


def _run():
    face_paths = sorted(glob.glob(os.path.join(FACES_DIR, "*.jpg")))
    glass_paths = sorted(glob.glob(os.path.join(GLASSES_DIR, "*.png")))

    print(f"Faces: {len(face_paths)}  |  Glasses: {len(glass_paths)}")
    print(f"Output: {OUTPUT_DIR}/")
    print("=" * 60)

    success, fail = 0, 0

    for fi, fpath in enumerate(face_paths):
        face_name = os.path.splitext(os.path.basename(fpath))[0]
        face_img = cv2.imread(fpath)
        if face_img is None:
            print(f"  ❌ Could not load face: {fpath}")
            fail += 1
            continue

        try:
            landmarks = detector.detect_landmarks(face_img)
        except Exception as e:
            print(f"  ❌ No face detected in {face_name}: {e}")
            fail += 1
            continue

        chosen = random.sample(glass_paths, min(GLASSES_PER_FACE, len(glass_paths)))

        for gpath in chosen:
            glass_name = os.path.splitext(os.path.basename(gpath))[0]
            glasses_img = cv2.imread(gpath, cv2.IMREAD_UNCHANGED)
            if glasses_img is None:
                print(f"  ⚠️  Could not load glasses: {gpath}")
                continue

            try:
                result = overlay_glasses_on_face(face_img, glasses_img, landmarks)
                out_name = f"{face_name}__{glass_name}.jpg"
                cv2.imwrite(os.path.join(OUTPUT_DIR, out_name), result)
                success += 1
            except Exception as e:
                print(f"  ⚠️  Failed {face_name} + {glass_name}: {e}")
                fail += 1

        print(f"  ✅ [{fi+1}/{len(face_paths)}] {face_name} — {len(chosen)} combos")

    print("=" * 60)
    print(f"Done! {success} images saved to {OUTPUT_DIR}/")
    if fail:
        print(f"  ({fail} failures)")


if __name__ == "__main__":
    _run()
