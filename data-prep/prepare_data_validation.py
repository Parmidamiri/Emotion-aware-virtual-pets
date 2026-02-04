#!/usr/bin/env python3

import os
import sys
import csv
import cv2
import argparse
from collections import defaultdict
import pandas as pd
import datetime
import matplotlib.pyplot as plt
import numpy as np

def get_video_info(filepath):
    try:
        if not os.path.exists(filepath) or os.path.getsize(filepath) == 0:
            return None

        # Open the video file
        cap = cv2.VideoCapture(filepath)
        if not cap.isOpened():
            return None

        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Calculate duration
        duration = frame_count / fps if fps > 0 else 0

        # Check if we can read at least one frame
        ret, frame = cap.read()
        can_read_frame = ret

        # Release the video
        cap.release()

        return {
            'fps': fps,
            'frame_count': frame_count,
            'width': width,
            'height': height,
            'duration': duration,
            'can_read_frame': can_read_frame,
            'filesize': os.path.getsize(filepath) / (1024 * 1024)
        }
    except Exception as e:
        print(f"Error analyzing {filepath}: {str(e)}")
        return None

def read_metadata(csv_path):
    expected_videos = {}
    try:
        with open(csv_path, 'r') as f:
            reader = csv.reader(f)
            # Skip header
            header = next(reader)

            for row in reader:
                if len(row) >= 5:
                    link, start, end, video, utterance = row[:5]
                    expected_duration = float(end) - float(start)
                    video_key = f"{video}/{utterance}"
                    expected_videos[video_key] = {
                        'video_id': video,
                        'utterance': utterance,
                        'expected_duration': expected_duration,
                        'link': link,
                        'start': float(start),
                        'end': float(end)
                    }
    except Exception as e:
        print(f"Error reading metadata file {csv_path}: {str(e)}")

    return expected_videos

def validate_videos(videos_dir, metadata_file, output_dir=None, tolerance=0.5):
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(videos_dir), "validation_reports")

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"Reading metadata from {metadata_file}...")
    expected_videos = read_metadata(metadata_file)
    print(f"Found {len(expected_videos)} expected videos in metadata")

    # Initialize counters and results storage
    total_expected = len(expected_videos)
    found_videos = 0
    missing_videos = []
    empty_dirs = []
    corrupted_videos = []
    duration_mismatch = []
    valid_videos = []
    video_stats = []

    # Check if download report exists to compare
    download_report_path = os.path.join(videos_dir, "download_report.csv")
    download_report = {}
    if os.path.exists(download_report_path):
        print(f"Found download report: {download_report_path}")
        with open(download_report_path, 'r') as f:
            reader = csv.reader(f)
            # Skip header
            header = next(reader)
            for row in reader:
                if len(row) >= 4:
                    status, video, utterance, link = row[:4]
                    download_report[f"{video}/{utterance}"] = {
                        'status': status,
                        'link': link
                    }

    # Scan all video directories
    print(f"Scanning videos directory: {videos_dir}...")
    video_dirs = [d for d in os.listdir(videos_dir) if os.path.isdir(os.path.join(videos_dir, d))]

    for video_dir in video_dirs:
        dir_path = os.path.join(videos_dir, video_dir)
        files = [f for f in os.listdir(dir_path) if f.endswith('.mp4')]

        if not files:
            empty_dirs.append(video_dir)
            continue

        for video_file in files:
            file_path = os.path.join(dir_path, video_file)
            video_key = f"{video_dir}/{video_file}"

            # Check if this file is expected
            expected_data = expected_videos.get(video_key)
            if not expected_data:
                print(f"Unexpected video file: {video_key}")
                continue

            found_videos += 1

            # Get video info
            video_info = get_video_info(file_path)

            if video_info is None:
                corrupted_videos.append({
                    'video_id': video_dir,
                    'utterance': video_file,
                    'filepath': file_path,
                    'reason': 'Cannot open or read file'
                })
                continue

            # Check duration against expected (with tolerance)
            expected_duration = expected_data['expected_duration']
            actual_duration = video_info['duration']
            duration_diff = abs(actual_duration - expected_duration)

            video_stats.append({
                'video_id': video_dir,
                'utterance': video_file,
                'expected_duration': expected_duration,
                'actual_duration': actual_duration,
                'duration_diff': duration_diff,
                'fps': video_info['fps'],
                'resolution': f"{video_info['width']}x{video_info['height']}",
                'filesize_mb': video_info['filesize']
            })

            if duration_diff > tolerance:
                duration_mismatch.append({
                    'video_id': video_dir,
                    'utterance': video_file,
                    'expected_duration': expected_duration,
                    'actual_duration': actual_duration,
                    'diff': duration_diff
                })
                continue

            # If we get here, the video is valid
            valid_videos.append(video_key)

    # Find missing videos (expected but not found)
    for video_key in expected_videos:
        if video_key not in [v.replace('\\', '/') for v in valid_videos]:
            video_id, utterance = video_key.split('/')

            # Check if it was reported as failed in download report
            download_status = "Unknown"
            if video_key in download_report:
                download_status = download_report[video_key]['status']

            missing_videos.append({
                'video_id': video_id,
                'utterance': utterance,
                'download_status': download_status
            })

    # Generate reports
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    # Summary report
    summary = {
        'total_expected': total_expected,
        'videos_found': found_videos,
        'valid_videos': len(valid_videos),
        'missing_videos': len(missing_videos),
        'corrupted_videos': len(corrupted_videos),
        'duration_mismatch': len(duration_mismatch),
        'empty_directories': len(empty_dirs),
        'success_rate': len(valid_videos) / total_expected if total_expected > 0 else 0
    }

    # Save reports as CSV
    if video_stats:
        pd.DataFrame(video_stats).to_csv(
            os.path.join(output_dir, f"video_stats_{timestamp}.csv"), index=False)

    if missing_videos:
        pd.DataFrame(missing_videos).to_csv(
            os.path.join(output_dir, f"missing_videos_{timestamp}.csv"), index=False)

    if corrupted_videos:
        pd.DataFrame(corrupted_videos).to_csv(
            os.path.join(output_dir, f"corrupted_videos_{timestamp}.csv"), index=False)

    if duration_mismatch:
        pd.DataFrame(duration_mismatch).to_csv(
            os.path.join(output_dir, f"duration_mismatch_{timestamp}.csv"), index=False)

    if empty_dirs:
        pd.DataFrame({'directory': empty_dirs}).to_csv(
            os.path.join(output_dir, f"empty_dirs_{timestamp}.csv"), index=False)

    # Save summary
    pd.DataFrame([summary]).to_csv(
        os.path.join(output_dir, f"summary_{timestamp}.csv"), index=False)

    # Create some visualizations
    if video_stats:
        stats_df = pd.DataFrame(video_stats)

        # Create visualizations directory
        viz_dir = os.path.join(output_dir, "visualizations")
        if not os.path.exists(viz_dir):
            os.makedirs(viz_dir)

        # Plot duration difference histogram
        plt.figure(figsize=(10, 6))
        plt.hist(stats_df['duration_diff'], bins=20)
        plt.title('Histogram of Duration Differences')
        plt.xlabel('Duration Difference (seconds)')
        plt.ylabel('Count')
        plt.savefig(os.path.join(viz_dir, f"duration_diff_hist_{timestamp}.png"))

        # Plot resolution distribution
        resolution_counts = stats_df['resolution'].value_counts()
        plt.figure(figsize=(10, 6))
        resolution_counts.plot(kind='bar')
        plt.title('Video Resolution Distribution')
        plt.xlabel('Resolution')
        plt.ylabel('Count')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(viz_dir, f"resolution_dist_{timestamp}.png"))

        # Plot FPS distribution
        plt.figure(figsize=(10, 6))
        plt.hist(stats_df['fps'], bins=10)
        plt.title('FPS Distribution')
        plt.xlabel('Frames Per Second')
        plt.ylabel('Count')
        plt.savefig(os.path.join(viz_dir, f"fps_dist_{timestamp}.png"))

    # Print summary to console
    print("\n==== VALIDATION SUMMARY ====")
    print(f"Total expected videos: {total_expected}")
    print(f"Videos found: {found_videos}")
    print(f"Valid videos: {len(valid_videos)}")
    print(f"Videos with duration mismatch: {len(duration_mismatch)}")
    print(f"Corrupted videos: {len(corrupted_videos)}")
    print(f"Missing videos: {len(missing_videos)}")
    print(f"Empty directories: {len(empty_dirs)}")
    print(f"Success rate: {len(valid_videos) / total_expected * 100:.2f}%")
    print(f"\nDetailed reports saved to: {output_dir}")

    return summary

def check_empty_directories(videos_dir, metadata_file, sample_size=5):
    # Read metadata
    expected_videos = read_metadata(metadata_file)

    # Find empty directories
    empty_dirs = []
    for d in os.listdir(videos_dir):
        dir_path = os.path.join(videos_dir, d)
        if os.path.isdir(dir_path) and not os.listdir(dir_path):
            empty_dirs.append(d)

    print(f"Found {len(empty_dirs)} empty directories")

    # Find all expected videos for these directories
    empty_dir_videos = {}
    for video_key, data in expected_videos.items():
        video_id = data['video_id']
        if video_id in empty_dirs:
            if video_id not in empty_dir_videos:
                empty_dir_videos[video_id] = []
            empty_dir_videos[video_id].append(data)

    print(f"These directories should contain {sum(len(v) for v in empty_dir_videos.values())} videos")

    # Select a sample of videos to try downloading
    import random
    sample_dirs = random.sample(list(empty_dir_videos.keys()), min(sample_size, len(empty_dir_videos)))

    # Try to download one utterance from each sampled directory
    results = []

    for video_id in sample_dirs:
        # Get the first utterance
        utterance_data = empty_dir_videos[video_id][0]
        link = utterance_data['link']
        utterance = utterance_data['utterance']
        start = utterance_data['start']
        end = utterance_data['end']

        print(f"\nAttempting to download {video_id}/{utterance} from {link}")

        # Create temp directory
        temp_dir = os.path.join(videos_dir, "temp_validation")
        if not os.path.exists(temp_dir):
            os.makedirs(temp_dir)

        # Download the full video
        import subprocess
        target_file = os.path.join(temp_dir, f"{video_id}.mp4")
        try:
            print("Trying to download full video...")
            p = subprocess.Popen([
                "yt-dlp",
                "--merge-output-format", "mp4",
                "--restrict-filenames",
                "--socket-timeout", "20",
                "-iwc",
                "--no-check-certificate",
                "--ignore-errors",
                link,
                '-o', target_file
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)

            out, err = p.communicate(timeout=180)
            download_successful = os.path.exists(target_file) and os.path.getsize(target_file) > 0

            if not download_successful:
                error_message = err.decode('utf-8', errors='replace')
                results.append({
                    'video_id': video_id,
                    'utterance': utterance,
                    'download_successful': False,
                    'extract_successful': False,
                    'error': f"Download failed: {error_message[:200]}..."
                })
                print(f"Download failed: {error_message[:200]}...")
                continue

            # Extract segment
            print(f"Extracting segment from {start} to {end}...")
            result_filename = os.path.join(temp_dir, utterance)

            # Format time for ffmpeg
            def get_formatted_time(seconds):
                return str(datetime.timedelta(seconds=float(seconds)))

            extract_command = [
                "ffmpeg",
                "-y",
                "-i", target_file,
                "-ss", get_formatted_time(start),
                "-c:v", "libx264", "-preset", "superfast",
                "-f", "mp4",
                "-c:a", "aac",
                "-to", get_formatted_time(end),
                '-strict', '-2',
                result_filename
            ]

            extract_result = subprocess.call(extract_command)
            extract_successful = os.path.exists(result_filename) and os.path.getsize(result_filename) > 0

            results.append({
                'video_id': video_id,
                'utterance': utterance,
                'download_successful': True,
                'extract_successful': extract_successful,
                'error': None if extract_successful else f"Extraction failed with code {extract_result}"
            })

            if extract_successful:
                print("Download and extraction successful!")
            else:
                print(f"Extraction failed with code {extract_result}")

        except Exception as e:
            results.append({
                'video_id': video_id,
                'utterance': utterance,
                'download_successful': False,
                'extract_successful': False,
                'error': str(e)
            })
            print(f"Error: {str(e)}")

        # Clean up
        try:
            if os.path.exists(target_file):
                os.remove(target_file)
            if os.path.exists(result_filename):
                os.remove(result_filename)
        except Exception as e:
            print(f"Error cleaning up: {str(e)}")

    # Remove temp directory
    try:
        if os.path.exists(temp_dir):
            import shutil
            shutil.rmtree(temp_dir)
    except Exception as e:
        print(f"Error removing temp directory: {str(e)}")

    # Print summary
    print("\n===== EMPTY DIRECTORIES TEST RESULTS =====")
    successful = sum(1 for r in results if r['download_successful'] and r['extract_successful'])
    print(f"Attempted: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {len(results) - successful}")

    for i, result in enumerate(results):
        print(f"\nTest {i+1}: {result['video_id']}/{result['utterance']}")
        print(f"  Download: {'✓' if result['download_successful'] else '✗'}")
        print(f"  Extract: {'✓' if result['extract_successful'] else '✗'}")
        if result['error']:
            print(f"  Error: {result['error']}")

    # Calculate how many empty directories match missing videos
    missing_video_ids = set()

    # Get all existing video files
    existing_videos = set()
    for root, dirs, files in os.walk(videos_dir):
        for file in files:
            if file.endswith('.mp4'):
                video_id = os.path.basename(root)
                utterance = file
                existing_videos.add(f"{video_id}/{utterance}")

    # Find missing video IDs
    for video_key in expected_videos:
        if video_key not in existing_videos:
            video_id = video_key.split('/')[0]
            missing_video_ids.add(video_id)

    empty_dir_set = set(empty_dirs)
    matching = empty_dir_set.intersection(missing_video_ids)

    print(f"\nOf {len(empty_dirs)} empty directories:")
    print(f"  {len(matching)} match directories of missing videos")
    print(f"  {len(empty_dir_set) - len(matching)} do not match missing videos (potential issues)")

    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate downloaded videos for OMG Emotion Dataset")
    parser.add_argument("--videos-dir", default="data/videos/train",
                        help="Directory containing the downloaded videos")
    parser.add_argument("--metadata-file", default="data/omg_TrainVideos.csv",
                        help="CSV file with video metadata")
    parser.add_argument("--output-dir", default=None,
                        help="Directory to save validation reports")
    parser.add_argument("--duration-tolerance", type=float, default=0.5,
                        help="Tolerance for duration differences (seconds)")
    parser.add_argument("--check-empty", action="store_true",
                        help="Check empty directories by attempting to download samples")
    parser.add_argument("--sample-size", type=int, default=5,
                        help="Number of empty directories to sample for download testing")

    args = parser.parse_args()

    summary = validate_videos(
        args.videos_dir,
        args.metadata_file,
        args.output_dir,
        args.duration_tolerance
    )

    # Check empty directories if requested
    if args.check_empty:
        print("\nChecking empty directories...")
        check_empty_directories(args.videos_dir, args.metadata_file, args.sample_size)
    else:
        print("\nTo check empty directories, run with --check-empty flag")