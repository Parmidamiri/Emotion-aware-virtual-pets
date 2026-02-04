import os
import cv2
import argparse
from tqdm import tqdm
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def convert_videos_to_frames(videos_dir, frames_dir, skip_existing=True):
    # Create output directory if it doesn't exist
    os.makedirs(frames_dir, exist_ok=True)

    # Get sorted list of video directories
    videos_list = sorted([d for d in os.listdir(videos_dir)
                          if os.path.isdir(os.path.join(videos_dir, d))])

    total_frames = 0
    total_videos = 0

    # Process each video directory
    for video in tqdm(videos_list, desc="Processing videos"):
        utterances_dir = os.path.join(videos_dir, video)

        # Skip non-directories
        if not os.path.isdir(utterances_dir):
            continue

        # Get all MP4 files in the directory
        utterances_list = sorted([u for u in os.listdir(utterances_dir) if u.endswith('.mp4')])

        for utterance in tqdm(utterances_list, desc=f"Processing {video}", leave=False):
            utterance_path = os.path.join(utterances_dir, utterance)
            utterance_name = os.path.splitext(utterance)[0]

            # Create directory for frames
            output_dir = os.path.join(frames_dir, video, utterance_name)
            os.makedirs(output_dir, exist_ok=True)

            # Skip if already processed
            if skip_existing and os.listdir(output_dir):
                logger.info(f"Skipping {utterance} - frames already exist")
                continue

            # Extract frames using OpenCV
            vidcap = cv2.VideoCapture(utterance_path)
            if not vidcap.isOpened():
                logger.error(f"Could not open video file: {utterance_path}")
                continue

            frame_count = 0
            success, image = vidcap.read()

            while success:
                frame_path = os.path.join(output_dir, f"frame_{frame_count}.png")
                cv2.imwrite(frame_path, image)
                success, image = vidcap.read()
                frame_count += 1

            vidcap.release()
            total_frames += frame_count
            total_videos += 1

            logger.info(f"Extracted {frame_count} frames from {utterance}")

    logger.info(f"Processing complete: {total_videos} videos processed, {total_frames} frames extracted")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Convert videos to frames')
    parser.add_argument('--videos_dir', type=str, required=True, help='Directory containing videos')
    parser.add_argument('--frames_dir', type=str, required=True, help='Directory to save frames')
    parser.add_argument('--force', action='store_true', help='Process videos even if frames already exist')

    args = parser.parse_args()

    convert_videos_to_frames(args.videos_dir, args.frames_dir, not args.force)