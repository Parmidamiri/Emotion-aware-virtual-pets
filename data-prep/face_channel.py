import os
import pickle
import numpy as np
import cv2
import argparse
import logging
import csv
import pandas as pd
from tqdm import tqdm
from pathlib import Path
import concurrent.futures
import multiprocessing

# Configure logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Define constants
RESIZE_DIM = 96
OPT_FRAMES_PER_SEC = 30
OPT_N_FRAMES = 60

def is_valid_face_crop(face_crop):
    # Check for None input
    if face_crop is None:
        return False
    
    # Check for empty numpy array
    if isinstance(face_crop, np.ndarray) and face_crop.size == 0:
        return False
    
    # Ensure array is 3D (image format)
    if not isinstance(face_crop, np.ndarray) or face_crop.ndim != 3:
        return False
    
    # Check for non-zero dimensions
    if face_crop.shape[0] == 0 or face_crop.shape[1] == 0:
        return False
    
    return True

def safely_load_pickle(pckl_path):
    # Attempt to load pickle file, handle errors
    try:
        with open(pckl_path, 'rb') as pf:
            data = pickle.load(pf)
        return data, None
    except EOFError as e:
        return None, "Ran out of input"
    except Exception as e:
        return None, str(e)

def get_valid_frame_data(utterance_path, crop_test_func=is_valid_face_crop):
    # List relevant .pckl files in directory (excluding annotations)
    pckl_files = [f for f in os.listdir(utterance_path) 
                  if f.endswith('.pckl') and not f.endswith('annotations.gt')]
    
    if not pckl_files:
        return [], {'total': 0, 'valid': 0, 'invalid': 0, 'errors': 0}

    # Sort files based on frame number extracted from filename
    try:
        sorted_files = sorted(pckl_files,
                              key=lambda x: int(os.path.splitext(x)[0].split("_")[-1]))
    except Exception as e:
        logger.error(f"Error sorting pickle files in {utterance_path}: {e}")
        return [], {'total': len(pckl_files), 'valid': 0, 'invalid': 0, 'errors': len(pckl_files)}
    
    valid_frames = []
    # Initialize frame statistics
    stats = {
        'total': len(sorted_files),
        'valid': 0,
        'invalid': 0,
        'errors': 0
    }
    
    # Load and validate each frame's data
    for fname in sorted_files:
        frame_num = int(os.path.splitext(fname)[0].split("_")[-1])
        pckl_path = os.path.join(utterance_path, fname)
        
        # Load data from pickle file
        data, error = safely_load_pickle(pckl_path)
        if data is None:
            stats['errors'] += 1
            if error:
                logger.warning(f"Error loading file {pckl_path}: {error}")
            continue
        
        # Unpack face crop and landmark data
        try:
            face_crop, landmarks = data
        except:
            stats['errors'] += 1
            logger.warning(f"{pckl_path}: Unexpected pickle format")
            continue
        
        # Validate the loaded face crop
        if crop_test_func(face_crop):
            valid_frames.append((frame_num, face_crop, landmarks))
            stats['valid'] += 1
        else:
            stats['invalid'] += 1
            logger.debug(f"{pckl_path}: Invalid face crop")
    
    logger.debug(f"Utterance {utterance_path}: {stats['valid']}/{stats['total']} valid frames")
    return valid_frames, stats

def sample_frames_from_valid(valid_frames, n_frames, best_effort=False):
    if not valid_frames:
        return []
    
    total_frames = len(valid_frames)
    
    # Standard sampling if enough frames exist
    if total_frames >= n_frames:
        indices = np.linspace(0, total_frames - 1, num=n_frames, dtype=int)
        return [valid_frames[i] for i in indices]
    
    # Pad with last frame if best_effort and insufficient frames
    elif best_effort:
        result = valid_frames[:]
        while len(result) < n_frames:
            result.append(valid_frames[-1])
        return result[:n_frames]
    
    return []

def load_annotation(utterance_path):
    # Load annotation data if present
    annotation_file = os.path.join(utterance_path, 'annotations.gt')
    if not os.path.exists(annotation_file):
        return None
    
    try:
        with open(annotation_file, 'rb') as af:
            annotations = pickle.load(af)
        return annotations
    except Exception as e:
        logger.warning(f"Error loading annotation file {annotation_file}: {e}")
        return None

def process_utterance(args):
    # Process data for a single utterance
    utt_path, video_folder, utt, vid_idx, dataset_type, min_valid_frames, best_effort = args
    
    # Initialize dictionary to store processing results for this utterance
    result = {
        'video_id': video_folder,
        'utterance_id': utt,
        'status': 'skipped',
        'reason': '',
        'valid_frames': 0,
        'invalid_frames': 0,
        'total_frames': 0,
        'frames_used': 0,
        'data': None
    }
    
    # Retrieve valid frame data and frame-level stats
    valid_frames, frame_stats = get_valid_frame_data(utt_path)
    # Update result dict with frame counts
    result.update({
        'valid_frames': frame_stats['valid'],
        'invalid_frames': frame_stats['invalid'],
        'total_frames': frame_stats['total'],
        'errors': frame_stats['errors']
    })
    
    # Skip processing if no valid frames were found
    if not valid_frames:
        result['status'] = 'failed'
        result['reason'] = 'no_valid_face_data'
        return result
    
    # Load annotations for train/validation sets
    annotations = None
    if dataset_type in ["train", "validation"]:
        annotations = load_annotation(utt_path)
        if annotations is None:
            result['status'] = 'failed'
            result['reason'] = 'missing_annotation'
            return result
    
    # Sample the required number of frames from the valid ones
    sampled_frames = sample_frames_from_valid(
        valid_frames, 
        min_valid_frames if min_valid_frames > 0 else OPT_N_FRAMES,
        best_effort
    )
    
    # Skip if frame sampling yielded no results (e.g., insufficient frames without best_effort)
    if not sampled_frames:
        result['status'] = 'failed'
        result['reason'] = 'insufficient_valid_frames'
        return result
    
    # Extract crop and landmark sequences from sampled frames
    result['frames_used'] = len(sampled_frames)
    sequence_crops = [frame[1] for frame in sampled_frames]
    sequence_kpts = [frame[2] for frame in sampled_frames]
    
    # Finalize successful result dictionary
    result['status'] = 'success'
    result['reason'] = 'processed_successfully'
    
    # Prepare the data payload
    data = {
        'crops': sequence_crops,
        'kpts': sequence_kpts,
        'group': vid_idx,
        'folder': f"{video_folder}, {utt}"
    }
    
    # Add annotation labels if applicable (train/validation set)
    if dataset_type in ["train", "validation"] and annotations is not None:
        data['arousal'] = annotations.get('arousal', None)
        data['valence'] = annotations.get('valence', None)
        
        # Check alternative keys for emotion annotation due to potential inconsistencies
        emotion = annotations.get('emotion', None)
        if emotion is None:
            for key in ['EmotionMaxVote', 'emotionMaxVote']:
                if key in annotations:
                    emotion = annotations[key]
                    break
        data['emotion'] = emotion
    
    # Attach data payload to the result
    result['data'] = data
    return result

def aggregate_face_channel_data(frames_dir, output_file, results_csv, dataset_type="train", 
                                min_valid_frames=OPT_N_FRAMES, best_effort=False, workers=None):
    # Aggregate data across all utterances using parallel processing

    # Ensure output directory exists
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # List subdirectories (video folders) in frames directory
    if not os.path.exists(frames_dir):
        logger.error(f"Frames directory not found: {frames_dir}")
        return
        
    video_list = [d for d in os.listdir(frames_dir) if os.path.isdir(os.path.join(frames_dir, d))]
    
    # Determine number of worker processes (default to CPU count)
    if workers is None or workers < 1:
        workers = multiprocessing.cpu_count()
    logger.info(f"Using {workers} worker processes for parallel processing")
    
    # Prepare list of tasks (utterance arguments) for parallel execution
    utterance_tasks = []
    for vid_idx, video_folder in enumerate(video_list):
        video_path = os.path.join(frames_dir, video_folder)
        
        # List and sort utterance subdirectories numerically based on trailing number
        utterances_list = sorted([u for u in os.listdir(video_path) 
                                  if os.path.isdir(os.path.join(video_path, u))],
                                 key=lambda x: int(x.split("_")[-1]) if x.split("_")[-1].isdigit() else 0)
        
        for utt in utterances_list:
            utt_path = os.path.join(video_path, utt)
            # Create tuple of arguments for process_utterance function
            utterance_tasks.append((
                utt_path, video_folder, utt, vid_idx, 
                dataset_type, min_valid_frames, best_effort
            ))
    
    # Initialize lists for results and overall stats
    results_data = []
    successful_results = []
    
    # Initialize statistics dictionary
    stats = {
        'total_videos': len(video_list),
        'total_utterances': len(utterance_tasks),
        'successful_utterances': 0,
        'utterances_skipped_insufficient_frames': 0,
        'utterances_skipped_no_face_data': 0,
        'utterances_skipped_no_annotation': 0,
        'frames_used': 0,
    }
    
    # Execute utterance processing in parallel using ProcessPoolExecutor
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
        # Use tqdm for progress bar
        for result in tqdm(
            executor.map(process_utterance, utterance_tasks),
            total=len(utterance_tasks),
            desc=f"Processing {dataset_type} utterances"
        ):
            # Store status and stats for the report (exclude large data payload)
            csv_entry = {k: v for k, v in result.items() if k != 'data'}
            results_data.append(csv_entry)
            
            # Collect data from successful results
            if result['status'] == 'success':
                successful_results.append(result['data'])
                stats['successful_utterances'] += 1
                stats['frames_used'] += result['frames_used']
            # Update failure counts based on reason
            elif result['reason'] == 'insufficient_valid_frames':
                stats['utterances_skipped_insufficient_frames'] += 1
            elif result['reason'] == 'no_valid_face_data':
                stats['utterances_skipped_no_face_data'] += 1
            elif result['reason'] == 'missing_annotation':
                stats['utterances_skipped_no_annotation'] += 1
    
    # Handle case where no utterances were processed successfully
    if len(successful_results) == 0:
        logger.error("No valid sequences found. Aggregated data file will not be saved.")
        # Write CSV report even if data saving is skipped
        if results_data:
             try:
                with open(results_csv, 'w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=results_data[0].keys()) 
                    writer.writeheader()
                    writer.writerows(results_data)
                logger.info(f"Saved processing results (no successful data) to {results_csv}")
             except Exception as e:
                logger.error(f"Error saving results CSV: {e}")
        return

    # Prepare lists for aggregated data from successful results
    crops_list = [data['crops'] for data in successful_results]
    kpts_list = [data['kpts'] for data in successful_results]
    groups_list = [data['group'] for data in successful_results]
    folder_list = [data['folder'] for data in successful_results]
    
    # Prepare lists for aggregated labels (train/val only)
    if dataset_type in ["train", "validation"]:
        arousal_list = [data.get('arousal', None) for data in successful_results]
        valence_list = [data.get('valence', None) for data in successful_results]
        emotion_list = [data.get('emotion', None) for data in successful_results]
    
    # Convert collected lists to numpy arrays (use dtype=object for lists of arrays/varying shapes)
    crops_array = np.array(crops_list, dtype=object) 
    kpts_array = np.array(kpts_list, dtype=object) 
    groups_array = np.array(groups_list)
    
    # Save aggregated data to output pickle file
    try:
        if dataset_type in ["train", "validation"]:
            # Save format includes labels
            with open(output_file, 'wb') as out_f:
                pickle.dump([crops_array, kpts_array,
                             np.array(arousal_list),
                             np.array(valence_list),
                             np.array(emotion_list),
                             groups_array, folder_list],
                            out_f, protocol=pickle.HIGHEST_PROTOCOL)
        else: 
            with open(output_file, 'wb') as out_f:
                pickle.dump([crops_array, kpts_array, groups_array, folder_list],
                            out_f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info(f"Saved {len(crops_array)} sequences to {output_file}")
    except Exception as e:
        logger.error(f"Error saving aggregated data to {output_file}: {e}")
    
    # Save processing statistics to CSV file
    if results_data:
        try:
            with open(results_csv, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=results_data[0].keys()) 
                writer.writeheader()
                writer.writerows(results_data)
            logger.info(f"Saved processing results to {results_csv}")
        except Exception as e:
            logger.error(f"Error saving results CSV: {e}")
    
    # Log summary statistics
    logger.info("Final processing statistics:")
    for k, v in stats.items():
        logger.info(f"  {k}: {v}")
    
    # Calculate and log overall success rate
    if stats['total_utterances'] > 0:
        success_rate = (stats['successful_utterances'] / stats['total_utterances']) * 100
        logger.info(f"  Success rate: {success_rate:.2f}%")
    
    return stats

if __name__ == "__main__":
    # Set up command-line argument parser
    parser = argparse.ArgumentParser(
        description="Aggregate face channel data with error handling and parallel processing.")
    parser.add_argument("--dataset_type", type=str, default="train",
                        choices=["train", "validation", "test"],
                        help="Dataset split to process (train/validation/test)")
    parser.add_argument("--frames_dir", type=str, default=None,
                        help="Input directory containing extracted frames (default: data/frames/<dataset_type>)")
    parser.add_argument("--output_file", type=str, default=None,
                        help="Output file path for aggregated data (default: data/features/<dataset_type>_face_data.pckl)")
    parser.add_argument("--results_csv", type=str, default=None,
                        help="Output file path for processing results CSV (default: data/features/<dataset_type>_face_results.csv)")
    parser.add_argument("--min_valid_frames", type=int, default=OPT_N_FRAMES,
                        help=f"Minimum valid frames required per utterance (default: {OPT_N_FRAMES})")
    parser.add_argument("--best_effort", action='store_true', default=True,
                        help="Enable best effort mode (use available frames, repeating last if needed to reach target)")
    parser.add_argument("--workers", type=int, default=None,
                        help="Number of parallel worker processes (default: number of CPU cores)")
    
    args = parser.parse_args()
    
    # Determine default paths if not provided via arguments
    if args.frames_dir is None:
        args.frames_dir = os.path.join("data", "frames", args.dataset_type)
    
    if args.output_file is None:
        os.makedirs(os.path.join("data", "features"), exist_ok=True)
        args.output_file = os.path.join("data", "features", f"{args.dataset_type}_face_data.pckl")
    
    if args.results_csv is None:
        os.makedirs(os.path.join("data", "features"), exist_ok=True)
        args.results_csv = os.path.join("data", "features", f"{args.dataset_type}_face_results.csv")
    
    # Start the aggregation process with configured arguments
    aggregate_face_channel_data(
        args.frames_dir,
        args.output_file,
        args.results_csv,
        args.dataset_type,
        args.min_valid_frames,
        args.best_effort,
        args.workers
    )