from __future__ import print_function
import argparse
import os
import sys
import subprocess
import datetime
import csv
import time
from collections import defaultdict

def get_formatted_time(seconds):
    return str(datetime.timedelta(seconds=seconds))

def dl_youtube(link, target_file):
    try:
        print(f"Trying to download: {link}")
        # Using yt-dlp instead of youtube-dl
        p = subprocess.Popen([
            "yt-dlp",
            "-f", "best",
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

        if os.path.exists(target_file):
            print(f"Successfully downloaded {target_file}")
            return True
        else:
            print(f"Failed to download {link}")
            return False
    except Exception as e:
        print(f"Error downloading {link}: {e}")
        return False

def extract_segment(target_file, start, end, result_filename):
    try:
        print(f"Extracting segment from {float(start)} to {float(end)}")
        subprocess.call([
            "ffmpeg",
            "-y",
            "-i", target_file,
            "-ss", get_formatted_time(float(start)),
            "-c:v", "libx264", "-preset", "superfast",
            "-f", "mp4",
            "-c:a", "aac",
            "-to", get_formatted_time(float(end)),
            '-strict', '-2',
            result_filename
        ])

        if os.path.exists(result_filename) and os.path.getsize(result_filename) > 0:
            print(f"Successfully extracted: {result_filename}")
            return True
        else:
            print(f"Failed to extract: {result_filename}")
            return False
    except Exception as e:
        print(f"Error extracting segment: {e}")
        return False

def prepare_data(file, target_dir, max_videos=None, start_from=0):
    temp_directory = os.path.abspath(os.path.join(target_dir, "temp"))
    if not os.path.exists(temp_directory):
        os.makedirs(temp_directory)

    # Group utterances by video ID to process efficiently
    video_utterances = defaultdict(list)

    # Read CSV file and group by video ID
    with open(file) as f:
        reader = csv.reader(f)
        # Skip header
        header = next(reader)

        for idx, row in enumerate(reader):
            if idx < start_from:
                continue

            if max_videos is not None and len(video_utterances) >= max_videos:
                break

            if len(row) >= 5:
                link, start, end, video, utterance = row[:5]
                video_utterances[video].append((link, start, end, utterance, idx))

    # Track results
    successful = []
    failed = []

    # Process videos one by one
    for video_idx, (video, utterances) in enumerate(video_utterances.items()):
        print(f"\nProcessing video {video_idx+1}/{len(video_utterances)}: {video} with {len(utterances)} utterances")

        # All utterances in one video should have the same link
        link = utterances[0][0]

        # Create video directory
        video_dir = os.path.join(target_dir, video)
        if not os.path.exists(video_dir):
            os.makedirs(video_dir)

        # Download the full video once
        target_file = os.path.abspath(os.path.join(temp_directory, f"{video}.mp4"))
        download_needed = True

        # Check if we have already downloaded this video
        if os.path.exists(target_file) and os.path.getsize(target_file) > 0:
            print(f"Video already downloaded: {target_file}")
            download_needed = False

        # Download if needed
        if download_needed:
            download_success = dl_youtube(link, target_file)
            if not download_success:
                # Mark all utterances as failed
                for _, start, end, utterance, idx in utterances:
                    failed.append((video, utterance, link, "Download failed"))
                continue

        # Process all utterances from this video
        for _, start, end, utterance, idx in utterances:
            result_filename = os.path.abspath(os.path.join(video_dir, utterance))

            # Skip if already processed
            if os.path.exists(result_filename) and os.path.getsize(result_filename) > 0:
                print(f"Utterance already exists: {result_filename}")
                successful.append((video, utterance, link, "Already exists"))
                continue

            # Extract segment
            extract_success = extract_segment(target_file, start, end, result_filename)

            if extract_success:
                successful.append((video, utterance, link, "Success"))
            else:
                failed.append((video, utterance, link, "Extraction failed"))

        # Delete the full video after processing all utterances
        try:
            if os.path.exists(target_file):
                os.remove(target_file)
                print(f"Deleted temporary file: {target_file}")
        except Exception as e:
            print(f"Error deleting temporary file: {e}")

    # Clean up temp directory if it's empty
    try:
        if len(os.listdir(temp_directory)) == 0:
            os.rmdir(temp_directory)
    except:
        pass

    # Write report
    report_path = os.path.join(target_dir, "download_report.csv")

    # Append to existing report if we're resuming
    mode = "a" if start_from > 0 and os.path.exists(report_path) else "w"

    with open(report_path, mode) as f:
        # Write header only for new files
        if mode == "w":
            f.write("Status,Video,Utterance,Link,Reason\n")

        for video, utterance, link, reason in successful:
            f.write(f"Success,{video},{utterance},{link},{reason}\n")
        for video, utterance, link, reason in failed:
            f.write(f"Failed,{video},{utterance},{link},{reason}\n")

    print(f"\nDownload report:")
    print(f"Total videos processed: {len(video_utterances)}")
    print(f"Total utterances: {len(successful) + len(failed)}")
    print(f"Successful utterances: {len(successful)}")
    print(f"Failed utterances: {len(failed)}")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-file", help="Metadata file")
    parser.add_argument("--target-dir", help="Output directory")
    parser.add_argument("--max-videos", type=int, help="Maximum number of videos to process (for testing)")
    parser.add_argument("--start-from", type=int, default=0, help="Skip this many entries (for resuming)")

    opt = parser.parse_args()
    if not os.path.exists(opt.split_file):
        print("Cannot find split file")
        sys.exit(-1)
    if not os.path.exists(opt.target_dir):
        os.makedirs(opt.target_dir)
    else:
        print("Target dir already exists.")

    prepare_data(opt.split_file, opt.target_dir, opt.max_videos, opt.start_from)