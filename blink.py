#!/usr/bin/env python3
"""
Eye Blink Animation Generator
Animates natural eye blinking on a static portrait image using
MediaPipe Face Mesh landmarks + thin-plate spline warping.
No driving video needed. Outputs .mp4.

Usage:
    python blink.py input.jpg              # outputs input_blink.mp4
    python blink.py input.jpg -o out.mp4   # custom output path
    python blink.py input.jpg --blinks 3   # number of blinks
    python blink.py input.jpg --fps 30     # frames per second
"""

import argparse
import sys
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from scipy.interpolate import RBFInterpolator

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
MODEL_PATH = Path(__file__).parent / "face_landmarker.task"


UPPER_EYELID_LEFT = [246, 161, 160, 159, 158, 157, 173]
LOWER_EYELID_LEFT = [33, 7, 163, 144, 145, 153, 154, 155, 133]
UPPER_EYELID_RIGHT = [466, 388, 387, 386, 385, 384, 398]
LOWER_EYELID_RIGHT = [263, 249, 390, 373, 374, 380, 381, 382, 362]

LEFT_EYE_ALL = [
    33, 7, 163, 144, 145, 153, 154, 155, 133,
    246, 161, 160, 159, 158, 157, 173,
    130, 25, 110, 24, 23, 22, 26, 112, 243,
]
RIGHT_EYE_ALL = [
    263, 249, 390, 373, 374, 380, 381, 382, 362,
    466, 388, 387, 386, 385, 384, 398,
    359, 255, 339, 254, 253, 252, 256, 341, 463,
]

AROUND_LEFT_EYE = [
    70, 63, 105, 66, 107, 55, 65, 52, 53, 46,
    124, 35, 111, 117, 118, 119, 120, 121, 128, 245,
    193, 56, 189, 190, 173, 157, 158, 159, 160, 161, 246,
]
AROUND_RIGHT_EYE = [
    300, 293, 334, 296, 336, 285, 295, 282, 283, 276,
    353, 265, 340, 346, 347, 348, 349, 350, 357, 465,
    417, 286, 413, 414, 398, 384, 385, 386, 387, 388, 466,
]


def get_blink_curve(num_frames, blink_duration_frames):
    """Generate a smooth blink curve (0=open, 1=fully closed)."""
    curve = np.zeros(num_frames)
    if blink_duration_frames > num_frames:
        blink_duration_frames = num_frames

    start = (num_frames - blink_duration_frames) // 2
    for i in range(blink_duration_frames):
        t = i / (blink_duration_frames - 1)
        curve[start + i] = np.sin(t * np.pi) ** 2

    return curve


def get_multi_blink_curve(total_frames, num_blinks, fps):
    """Generate curve for multiple blinks with natural timing."""
    curve = np.zeros(total_frames)
    blink_dur_frames = max(int(fps * 0.15), 4)

    if num_blinks == 1:
        positions = [total_frames // 2]
    else:
        spacing = total_frames // (num_blinks + 1)
        positions = [(i + 1) * spacing for i in range(num_blinks)]

    for center in positions:
        half = blink_dur_frames // 2
        start = max(0, center - half)
        end = min(total_frames, center + half + 1)
        seg_len = end - start
        for i in range(seg_len):
            t = i / (seg_len - 1) if seg_len > 1 else 0.5
            val = np.sin(t * np.pi) ** 1.5
            curve[start + i] = max(curve[start + i], val)

    return curve


def ensure_model():
    """Download the face landmarker model if not present."""
    if not MODEL_PATH.exists():
        print(f"Downloading face landmarker model...")
        urllib.request.urlretrieve(MODEL_URL, str(MODEL_PATH))
        print(f"Model saved to {MODEL_PATH}")


def detect_landmarks(image):
    """Detect face mesh landmarks using MediaPipe Tasks API."""
    ensure_model()

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    landmarker = FaceLandmarker.create_from_options(options)

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)
    landmarker.close()

    if not result.face_landmarks:
        print("ERROR: No face detected in the image.", file=sys.stderr)
        sys.exit(1)

    face = result.face_landmarks[0]
    h, w = image.shape[:2]
    pts = np.array([(lm.x * w, lm.y * h) for lm in face])
    return pts


def compute_displacement(landmarks, blink_amount):
    """Compute displacement vectors for upper eyelid landmarks."""
    src_points = []
    dst_points = []

    for upper_ids, lower_ids in [
        (UPPER_EYELID_LEFT, LOWER_EYELID_LEFT),
        (UPPER_EYELID_RIGHT, LOWER_EYELID_RIGHT),
    ]:
        upper_pts = landmarks[upper_ids]
        lower_pts = landmarks[lower_ids]

        lower_center_y = np.mean(lower_pts[:, 1])
        upper_center_y = np.mean(upper_pts[:, 1])
        eye_height = lower_center_y - upper_center_y

        for idx in upper_ids:
            src = landmarks[idx].copy()
            dst = src.copy()
            dist_to_lower = lower_center_y - src[1]
            move = dist_to_lower * blink_amount * 0.85
            dst[1] += move
            src_points.append(src)
            dst_points.append(dst)

    return np.array(src_points), np.array(dst_points)


def warp_image_rbf(image, landmarks, blink_amount, pad=60):
    """Warp the eye region using RBF interpolation for smooth deformation."""
    if blink_amount < 0.01:
        return image.copy()

    h, w = image.shape[:2]
    result = image.copy()

    src_ctrl, dst_ctrl = compute_displacement(landmarks, blink_amount)

    all_eye_indices = list(set(LEFT_EYE_ALL + RIGHT_EYE_ALL + AROUND_LEFT_EYE + AROUND_RIGHT_EYE))
    eye_pts = landmarks[all_eye_indices]
    x_min = max(0, int(eye_pts[:, 0].min()) - pad)
    x_max = min(w, int(eye_pts[:, 0].max()) + pad)
    y_min = max(0, int(eye_pts[:, 1].min()) - pad)
    y_max = min(h, int(eye_pts[:, 1].max()) + pad)

    corners = np.array([
        [x_min, y_min], [x_max, y_min], [x_min, y_max], [x_max, y_max],
        [(x_min + x_max) / 2, y_min], [(x_min + x_max) / 2, y_max],
        [x_min, (y_min + y_max) / 2], [x_max, (y_min + y_max) / 2],
    ])
    anchor_src = corners.copy()
    anchor_dst = corners.copy()

    all_src = np.vstack([src_ctrl, anchor_src])
    all_dst = np.vstack([dst_ctrl, anchor_dst])
    displacements = all_dst - all_src

    rbf_x = RBFInterpolator(all_src, displacements[:, 0], kernel='thin_plate_spline', smoothing=1.0)
    rbf_y = RBFInterpolator(all_src, displacements[:, 1], kernel='thin_plate_spline', smoothing=1.0)

    yy, xx = np.mgrid[y_min:y_max, x_min:x_max]
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])

    dx = rbf_x(grid_points).reshape(yy.shape)
    dy = rbf_y(grid_points).reshape(yy.shape)

    map_x = (xx - dx).astype(np.float32)
    map_y = (yy - dy).astype(np.float32)

    roi = image[y_min:y_max, x_min:x_max]
    warped_roi = cv2.remap(roi, map_x - x_min, map_y - y_min, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    mask = np.zeros((y_max - y_min, x_max - x_min), dtype=np.float32)
    inner_pad = pad // 2
    if inner_pad > 0:
        mask[inner_pad:-inner_pad, inner_pad:-inner_pad] = 1.0
        mask = cv2.GaussianBlur(mask, (pad | 1, pad | 1), 0)
    else:
        mask[:] = 1.0

    mask_3ch = mask[:, :, np.newaxis]
    blended = (warped_roi * mask_3ch + roi * (1 - mask_3ch)).astype(np.uint8)
    result[y_min:y_max, x_min:x_max] = blended

    return result


def generate_blink_video(input_path, output_path, num_blinks=2, fps=30, duration=2.0):
    """Generate eye blink animation video from a static image."""
    image = cv2.imread(input_path)
    if image is None:
        print(f"ERROR: Could not read image: {input_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Image loaded: {image.shape[1]}x{image.shape[0]}")
    print("Detecting face landmarks...")
    landmarks = detect_landmarks(image)
    print(f"Face detected with {len(landmarks)} landmarks")

    total_frames = int(fps * duration)
    blink_curve = get_multi_blink_curve(total_frames, num_blinks, fps)

    h, w = image.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

    if not writer.isOpened():
        print("ERROR: Could not create video writer.", file=sys.stderr)
        sys.exit(1)

    print(f"Generating {total_frames} frames ({duration}s at {fps}fps, {num_blinks} blink(s))...")
    for i in range(total_frames):
        blink_val = blink_curve[i]
        if blink_val < 0.01:
            frame = image.copy()
        else:
            frame = warp_image_rbf(image, landmarks, blink_val)

        writer.write(frame)

        if (i + 1) % 10 == 0 or i == total_frames - 1:
            pct = (i + 1) / total_frames * 100
            print(f"  Frame {i+1}/{total_frames} ({pct:.0f}%)", end='\r')

    writer.release()
    print(f"\nSaved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate eye blink animation from a static portrait image.")
    parser.add_argument("input", help="Path to input image (jpg/png)")
    parser.add_argument("-o", "--output", help="Output video path (default: <input>_blink.mp4)")
    parser.add_argument("--blinks", type=int, default=2, help="Number of blinks (default: 2)")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second (default: 30)")
    parser.add_argument("--duration", type=float, default=2.0, help="Video duration in seconds (default: 2.0)")

    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    if args.output:
        output_path = Path(args.output)
    else:
        output_path = input_path.with_name(f"{input_path.stem}_blink.mp4")

    generate_blink_video(
        str(input_path),
        str(output_path),
        num_blinks=args.blinks,
        fps=args.fps,
        duration=args.duration,
    )


if __name__ == "__main__":
    main()
