#!/usr/bin/env python3

import os
import pickle
import argparse
import numpy as np
from tqdm import tqdm

# Standard facial points (64 points)
STANDARD_INDICES = [
    # Eyes
    33, 133, 160, 159, 158, 144, 153, 362, 385, 387, 263, 373,
    # Eyebrows
    70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
    # Nose
    1, 2, 3, 4, 5, 6, 168, 197, 195,
    # Mouth
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    # Jaw
    172, 136, 150, 176, 152, 377, 400, 379, 365
]

# Enhanced facial points (120 points)
ENHANCED_INDICES = [
    # Eyes
    33, 133, 160, 159, 158, 157, 173, 144, 145, 153, 154, 155,
    362, 385, 386, 387, 388, 263, 373, 374, 380, 381, 382, 398,
    # Eyebrows
    70, 63, 53, 52, 65, 105, 66, 107,
    336, 296, 283, 282, 295, 300,
    # Nose
    1, 2, 3, 4, 5, 6, 168, 197, 195, 4, 5, 6, 189, 196, 419,
    # Mouth
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    14, 87, 178, 88, 95,
    # Jaw
    172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 323,
    # Cheeks
    # Left cheek
    203, 123, 50, 101, 31, 35, 143, 213, 122, 205, 36, 142, 126,
    # Right cheek
    423, 351, 280, 330, 261, 265, 372, 433, 350, 425, 266, 371, 356
]

# Marker for using all landmarks
ALL_LANDMARKS = "all"

def reduce_landmarks(landmarks_array, key_indices):
    if key_indices == ALL_LANDMARKS:
        print(f"Keeping all {landmarks_array.shape[2]} landmarks")
        return landmarks_array

    print(f"Reducing landmarks from shape {landmarks_array.shape} to {len(key_indices)} key points")
    return landmarks_array[:, :, key_indices, :]

def convert_to_float16(array):
    original_dtype = array.dtype
    print(f"Converting array from {original_dtype} to float16")
    return array.astype(np.float16)

def create_chunks(data_arrays, chunk_size):
    total_samples = data_arrays[0].shape[0]
    chunks = []

    for i in range(0, total_samples, chunk_size):
        end_idx = min(i + chunk_size, total_samples)
        chunk_data = tuple(arr[i:end_idx] for arr in data_arrays)
        chunks.append(chunk_data)

    return chunks

def visualize_landmark_reduction(landmarks, key_indices, output_dir, dataset_name, landmark_set_name):
    try:
        import matplotlib.pyplot as plt

        # Get sample face data
        sample_landmarks = landmarks[0, 0]

        # Create figure
        plt.figure(figsize=(12, 8))

        # Plot all landmarks
        plt.subplot(1, 2, 1)
        plt.scatter(sample_landmarks[:, 0], -sample_landmarks[:, 1], s=1, c='blue', alpha=0.5)
        plt.title(f'All Landmarks (478 points)')
        plt.axis('equal')

        # Plot reduced landmarks
        plt.subplot(1, 2, 2)
        if key_indices == ALL_LANDMARKS:
            reduced_landmarks = sample_landmarks
        else:
            reduced_landmarks = sample_landmarks[key_indices]

        plt.scatter(reduced_landmarks[:, 0], -reduced_landmarks[:, 1], s=5, c='red')
        num_points = 478 if key_indices == ALL_LANDMARKS else len(key_indices)
        plt.title(f'{landmark_set_name.capitalize()} Landmarks ({num_points} points)')
        plt.axis('equal')

        # Save figure
        viz_path = os.path.join(output_dir, f"{dataset_name}_{landmark_set_name}_landmarks.png")
        plt.tight_layout()
        plt.savefig(viz_path)
        plt.close()
        print(f"Saved landmark visualization to {viz_path}")
    except ImportError:
        print("Matplotlib not available - skipping visualization")
    except Exception as e:
        print(f"Error creating visualization: {e}")

def process_landmark_set(data, dataset_name, base_output_dir, chunk_size,
                         landmark_set_name, landmark_indices, to_float16=False):
    # Create output directory
    output_dir = os.path.join(base_output_dir, dataset_name, landmark_set_name)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n=== Processing {dataset_name} dataset with {landmark_set_name} landmarks ===")

    # Check if test set
    is_test = len(data) == 4

    if is_test:
        crops_array, landmarks_array, groups_array, folders_list = data

        # Visualize before reduction
        visualize_landmark_reduction(landmarks_array, landmark_indices, output_dir,
                                     dataset_name, landmark_set_name)

        # Apply landmark reduction
        landmarks_array = reduce_landmarks(landmarks_array, landmark_indices)

        # Apply float16 conversion
        if to_float16:
            landmarks_array = convert_to_float16(landmarks_array)

        # Create optimized data tuple for test set
        optimized_arrays = (
            landmarks_array,
            groups_array,
            folders_list
        )
    else:
        crops_array, landmarks_array, arousal_array, valence_array, emotion_array, groups_array, folders_list = data

        # Visualize before reduction
        visualize_landmark_reduction(landmarks_array, landmark_indices, output_dir,
                                     dataset_name, landmark_set_name)

        # Apply landmark reduction
        landmarks_array = reduce_landmarks(landmarks_array, landmark_indices)

        # Apply float16 conversion
        if to_float16:
            landmarks_array = convert_to_float16(landmarks_array)

        # Create optimized data tuple for train/validation set
        optimized_arrays = (
            landmarks_array,
            arousal_array,
            valence_array,
            emotion_array,
            groups_array,
            folders_list
        )

    # Prepare metadata
    metadata = {
        'original_shape': data[1].shape,
        'optimized_shape': optimized_arrays[0].shape,
        'num_samples': optimized_arrays[0].shape[0],
        'key_indices': landmark_indices if landmark_indices != ALL_LANDMARKS else ALL_LANDMARKS,
        'data_type': 'float16' if to_float16 else 'original',
        'is_test': is_test,
        'landmark_set': landmark_set_name
    }

    # Save metadata file
    metadata_file = os.path.join(output_dir, f"{dataset_name}_landmarks_metadata.pckl")
    with open(metadata_file, 'wb') as f:
        pickle.dump(metadata, f)
    print(f"Saved metadata to {metadata_file}")

    # Save full optimized dataset
    output_file = os.path.join(output_dir, f"{dataset_name}_landmarks_optimized.pckl")
    with open(output_file, 'wb') as f:
        pickle.dump(optimized_arrays, f)
    print(f"Saved optimized dataset to {output_file}")

    # Create and save chunks if enabled
    if chunk_size > 0:
        chunks = create_chunks(optimized_arrays, chunk_size)

        for i, chunk in enumerate(tqdm(chunks, desc="Saving chunks")):
            chunk_file = os.path.join(output_dir, f"{dataset_name}_landmarks_chunk_{i}.pckl")
            with open(chunk_file, 'wb') as f:
                pickle.dump(chunk, f)

        # Save chunk info
        chunk_info = {
            'num_chunks': len(chunks),
            'chunk_size': chunk_size,
            'total_samples': optimized_arrays[0].shape[0]
        }
        chunk_info_file = os.path.join(output_dir, f"{dataset_name}_landmarks_chunks_info.pckl")
        with open(chunk_info_file, 'wb') as f:
            pickle.dump(chunk_info, f)

        print(f"Saved {len(chunks)} chunks to {output_dir}")

    # Calculate size reduction
    original_size = data[1].nbytes + data[0].nbytes # landmarks + crops
    optimized_size = optimized_arrays[0].nbytes
    reduction_pct = (1 - optimized_size / original_size) * 100

    print(f"\nOptimization complete for {landmark_set_name} landmarks!")
    print(f"Original data size: {original_size / (1024*1024):.2f} MB")
    print(f"Optimized data size: {optimized_size / (1024*1024):.2f} MB")
    print(f"Size reduction: {reduction_pct:.2f}%")

    num_landmarks = 478 if landmark_indices == ALL_LANDMARKS else len(landmark_indices)
    print(f"Landmark points: {num_landmarks} (from original {data[1].shape[2]})")

    if to_float16:
        print(f"Data type converted: {data[1].dtype} → {optimized_arrays[0].dtype}")

    return optimized_size

def optimize_dataset(dataset_name, base_output_dir, chunk_size, landmark_sets, to_float16=False):
    # Input file path
    input_file = f"data/features/{dataset_name}_face_data.pckl"

    print(f"Loading {input_file}...")
    with open(input_file, 'rb') as f:
        data = pickle.load(f)

    # Define landmark configurations
    landmark_configs = {
        'standard': STANDARD_INDICES,
        'enhanced': ENHANCED_INDICES,
        'full': ALL_LANDMARKS
    }

    # Process each requested landmark set
    results = {}
    for landmark_set in landmark_sets:
        if landmark_set not in landmark_configs:
            print(f"Warning: Unknown landmark set '{landmark_set}'. Skipping.")
            continue

        size = process_landmark_set(
            data,
            dataset_name,
            base_output_dir,
            chunk_size,
            landmark_set,
            landmark_configs[landmark_set],
            to_float16
        )
        results[landmark_set] = size

    # Print summary
    print("\n=== Optimization Summary ===")
    print(f"Dataset: {dataset_name}")
    for landmark_set, size in results.items():
        print(f"{landmark_set.capitalize()} landmarks: {size / (1024*1024):.2f} MB")

def main():
    parser = argparse.ArgumentParser(description="Optimize OMG dataset by creating multiple landmark versions")
    parser.add_argument("--dataset", required=True, choices=["train", "validation", "test"],
                        help="Dataset to optimize (train, validation, or test)")
    parser.add_argument("--output_dir", default="data/features/optimized",
                        help="Base directory to save optimized data")
    parser.add_argument("--chunk_size", type=int, default=200,
                        help="Number of sequences per chunk (0 to disable chunking)")
    parser.add_argument("--landmark_sets", nargs='+',
                        choices=["standard", "enhanced", "full"],
                        default=["standard", "enhanced", "full"],
                        help="Landmark sets to create (standard=64, enhanced=120, full=478)")
    parser.add_argument("--to_float16", action="store_true",
                        help="Convert landmarks to float16 to save memory")

    args = parser.parse_args()

    optimize_dataset(
        args.dataset,
        args.output_dir,
        args.chunk_size,
        args.landmark_sets,
        args.to_float16
    )

if __name__ == "__main__":
    main()