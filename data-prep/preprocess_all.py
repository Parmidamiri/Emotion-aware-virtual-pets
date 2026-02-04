import sys
import io
# Force stdout and stderr to use UTF-8 with error replacement
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import os
import argparse
import subprocess
import logging
import time
from pathlib import Path

# Configure logging to file and standard output
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("preprocessing.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def run_preprocessing(dataset_type, download_videos=False, workers=1, force=False, use_xpu=True, partial=False):
    start_time = time.time()

    # Create required directories
    data_dir = Path("data")
    videos_dir = data_dir / "videos"
    frames_dir = data_dir / "frames"
    features_dir = data_dir / "features"
    for directory in [videos_dir, frames_dir, features_dir]:
        directory.mkdir(exist_ok=True, parents=True)

    # Define file paths and label requirements based on dataset type
    dataset_config = {
        "train": {
            "csv_file": "data/omg_TrainVideos.csv",
            "has_labels": True
        },
        "validation": {
            "csv_file": "data/omg_ValidationVideos.csv",
            "has_labels": True
        },
        "test": {
            "csv_file": "data/omg_TestVideos_WithoutLabels.csv",
            "has_labels": False
        }
    }

    if dataset_type not in dataset_config:
        raise ValueError(f"Unknown dataset type: {dataset_type}. Choose from: {list(dataset_config.keys())}")

    config = dataset_config[dataset_type]
    csv_file = config["csv_file"]
    has_labels = config["has_labels"]

    # Define subdirectories for videos and frames based on dataset type
    videos_path = videos_dir / dataset_type
    frames_path = frames_dir / dataset_type
    # Feature files are handled later by aggregation scripts

    # Track step completion count and total steps
    steps_completed = 0
    total_steps = 5 if download_videos else 4

    try:
        # 1. Download videos if requested
        if download_videos:
            logger.info(f"Step 1/{total_steps}: Downloading {dataset_type} videos...")
            result = subprocess.run(
                [sys.executable, "data-prep/prepare_data.py",
                 "--split-file", csv_file,
                 "--target-dir", str(videos_path)],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace"
            )
            logger.info(result.stdout)
            if result.stderr:
                logger.warning(result.stderr)
            steps_completed += 1

        # 2. Convert videos to frames
        logger.info(f"Step {steps_completed + 1}/{total_steps}: Converting {dataset_type} videos to frames...")
        cmd = [sys.executable, "data-prep/video2frames.py",
               "--videos_dir", str(videos_path),
               "--frames_dir", str(frames_path)]
        if force:
            cmd.append("--force")
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace"
        )
        logger.info(result.stdout)
        if result.stderr:
            logger.warning(result.stderr)
        steps_completed += 1

        # 3. Add annotations to frames
        logger.info(f"Step {steps_completed + 1}/{total_steps}: Adding annotations to {dataset_type} frames...")
        cmd = [sys.executable, "data-prep/get_annotations.py",
               "--csv_file", csv_file,
               "--frames_dir", str(frames_path)]
        if not has_labels:
            cmd.append("--no_labels")
        if force:
            cmd.append("--overwrite")
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace"
        )
        logger.info(result.stdout)
        if result.stderr:
            logger.warning(result.stderr)
        steps_completed += 1

        # 4. Detect faces and landmarks
        logger.info(f"Step {steps_completed + 1}/{total_steps}: Detecting faces in {dataset_type} frames...")
        cmd = [sys.executable, "data-prep/face_detection.py",
               "--dataset_type", dataset_type]
        if use_xpu:
            cmd.append("--use-xpu")
        if force:
            cmd.append("--force")
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace"
        )
        logger.info(result.stdout)
        if result.stderr:
            logger.warning(result.stderr)
        steps_completed += 1

        # Stop before aggregation if partial run requested
        if partial:
            logger.info("Partial run requested; stopping before face channel aggregation.")
            return

        # 5. Prepare face channel data
        logger.info(f"Step {steps_completed + 1}/{total_steps}: Preparing face channel data for {dataset_type}...")
        result = subprocess.run(
            [sys.executable, "data-prep/face_channel.py",
             "--dataset_type", dataset_type],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace"
        )
        logger.info(result.stdout)
        if result.stderr:
            logger.warning(result.stderr)

        elapsed_time = time.time() - start_time
        logger.info(f"All preprocessing steps completed for {dataset_type}!")
        logger.info(f"Total processing time: {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)")

    except subprocess.CalledProcessError as e:
        logger.error(f"Error during step {steps_completed + 1}: {e}")
        logger.error(f"Command output: {e.stdout}")
        logger.error(f"Command error: {e.stderr}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error during preprocessing: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run all preprocessing steps')
    parser.add_argument('--dataset', type=str, default='train',
                        choices=['train', 'validation', 'test'],
                        help='Dataset type to process')
    parser.add_argument('--download', action='store_true',
                        help='Download videos using prepare_data.py')
    parser.add_argument('--workers', type=int, default=1,
                        help='Number of worker threads for face detection (unused in updated interface)')
    parser.add_argument('--force', action='store_true',
                        help='Force reprocessing of existing files')
    parser.add_argument('--use-xpu', action='store_true',
                        help='Use Intel XPU for face detection if available (ignored in this update)')
    parser.add_argument('--partial', action='store_true',
                        help='Run preprocessing only up to face detection (skip face channel aggregation)')

    args = parser.parse_args()

    run_preprocessing(args.dataset, args.download, args.workers, args.force, args.use_xpu, args.partial)