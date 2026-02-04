import os
import pickle
import cv2
import numpy as np
import argparse
import logging
from pathlib import Path
from tqdm import tqdm
import concurrent.futures
import multiprocessing

import mediapipe as mp

# Configure logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

RESIZE_DIM = 96
mp_face_mesh = mp.solutions.face_mesh

def process_frame(frame_path, face_mesh, resize_dim=RESIZE_DIM):
    image = cv2.imread(frame_path)
    if image is None:
        logger.error(f"Cannot load image: {frame_path}")
        return np.array([]), None

    # Convert BGR image to RGB as required by MediaPipe
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(image_rgb)

    if not results.multi_face_landmarks:
        logger.info(f"No face detected in image: {frame_path}")
        return np.array([]), None

    # Process only the first detected face
    face_landmarks = results.multi_face_landmarks[0]

    h, w, _ = image.shape
    landmarks = []
    for lm in face_landmarks.landmark:
        landmarks.append([lm.x * w, lm.y * h])
    landmarks = np.array(landmarks)

    # Compute bounding box from landmarks
    x_min = int(np.min(landmarks[:, 0]))
    x_max = int(np.max(landmarks[:, 0]))
    y_min = int(np.min(landmarks[:, 1]))
    y_max = int(np.max(landmarks[:, 1]))

    # Add a margin
    margin = 10
    x_min = max(x_min - margin, 0)
    y_min = max(y_min - margin, 0)
    x_max = min(x_max + margin, w)
    y_max = min(y_max + margin, h)

    if x_max - x_min < 1 or y_max - y_min < 1:
        logger.warning(f"Invalid bounding box in image: {frame_path}")
        return np.array([]), landmarks

    # Crop and resize the face
    face_crop = image[y_min:y_max, x_min:x_max]
    face_crop_resized = cv2.resize(face_crop, (resize_dim, resize_dim),
                                     interpolation=cv2.INTER_CUBIC)

    # Adjust landmarks relative to the cropped face
    crop_w = x_max - x_min
    crop_h = y_max - y_min
    scale_x = resize_dim / crop_w
    scale_y = resize_dim / crop_h

    landmarks_adjusted = landmarks.copy()
    landmarks_adjusted[:, 0] = (landmarks_adjusted[:, 0] - x_min) * scale_x
    landmarks_adjusted[:, 1] = (landmarks_adjusted[:, 1] - y_min) * scale_y

    return face_crop_resized, landmarks_adjusted

def process_utterance(utterance_dir, resize_dim=RESIZE_DIM):
    image_files = sorted([f for f in os.listdir(utterance_dir) if f.endswith('.png')])
    if not image_files:
        logger.warning(f"No image frames found in {utterance_dir}")
        return

    # Create a new FaceMesh instance specific for this process.
    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5) as face_mesh:

        for img_file in image_files:
            frame_path = os.path.join(utterance_dir, img_file)
            face_crop, landmarks = process_frame(frame_path, face_mesh, resize_dim=resize_dim)
            # Save the results as a pickle file (e.g., frame_0.pckl)
            pckl_filename = os.path.splitext(img_file)[0] + '.pckl'
            pckl_path = os.path.join(utterance_dir, pckl_filename)
            try:
                with open(pckl_path, 'wb') as pf:
                    pickle.dump([face_crop, landmarks], pf, protocol=pickle.HIGHEST_PROTOCOL)
                logger.info(f"Saved: {pckl_path}")
            except Exception as e:
                logger.error(f"Error saving pickle file {pckl_path}: {e}")

def get_all_utterance_dirs(frames_dir, dataset_type):
    dataset_path = os.path.join(frames_dir, dataset_type)
    if not os.path.exists(dataset_path):
        logger.error(f"Dataset folder not found: {dataset_path}")
        return []
    
    utterance_dirs = []
    for video in os.listdir(dataset_path):
        video_path = os.path.join(dataset_path, video)
        if not os.path.isdir(video_path):
            continue
        for utt in os.listdir(video_path):
            utt_path = os.path.join(video_path, utt)
            if os.path.isdir(utt_path):
                utterance_dirs.append(utt_path)
    return utterance_dirs

# Define a top-level wrapper function for executor.map
def process_utterance_wrapper(utterance_dir):
    process_utterance(utterance_dir, resize_dim=RESIZE_DIM)

def process_dataset_parallel(frames_dir, dataset_type, workers):
    utterance_dirs = get_all_utterance_dirs(frames_dir, dataset_type)
    logger.info(f"Found {len(utterance_dirs)} utterance directories to process.")
    
    if workers is None or workers < 1:
        workers = multiprocessing.cpu_count()
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        list(tqdm(executor.map(process_utterance_wrapper, utterance_dirs),
                  total=len(utterance_dirs), desc="Parallel processing utterances"))

def process_dataset(frames_dir, dataset_type, workers=None):
    process_dataset_parallel(frames_dir, dataset_type, workers)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Face detection using MediaPipe Face Mesh for creating face crop and landmark data."
    )
    parser.add_argument("--dataset_type", type=str, default="train",
                        choices=["train", "validation", "test"],
                        help="Dataset type (train/validation/test)")
    parser.add_argument("--frames_dir", type=str, default="data/frames",
                        help="Directory that contains frame images organized by dataset type")
    parser.add_argument("--workers", type=int, default=None,
                        help="Number of worker processes for parallel utterance processing (default: all available cores)")
    args = parser.parse_args()

    process_dataset(args.frames_dir, args.dataset_type, args.workers)