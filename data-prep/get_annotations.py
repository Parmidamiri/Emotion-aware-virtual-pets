import os
import pickle
import pandas as pd
import argparse
from tqdm import tqdm
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_annotation_files(csv_file, frames_dir, has_labels=True, overwrite=False):
    # Read CSV/TSV file based on file extension
    file_ext = os.path.splitext(csv_file)[1].lower()
    delimiter = '\t' if file_ext == '.tsv' else ','
    
    try:
        df = pd.read_csv(csv_file, sep=delimiter)
    except Exception as e:
        logger.error(f"Error reading {csv_file}: {e}")
        return
    
    # Validate required columns
    required_cols = ['start', 'end', 'video', 'utterance']
    if not all(col in df.columns for col in required_cols):
        missing = [col for col in required_cols if col not in df.columns]
        logger.error(f"Missing required columns: {missing}")
        return
    
    # Check for label columns if needed
    if has_labels:
        if 'arousal' not in df.columns or 'valence' not in df.columns:
            logger.error("Missing arousal or valence columns in labeled data")
            return
            
        # Check for emotion column (different naming conventions)
        emotion_cols = ['EmotionMaxVote', 'emotionMaxVote', 'emotion']
        emotion_col = next((col for col in emotion_cols if col in df.columns), None)
        if emotion_col:
            logger.info(f"Found emotion column: {emotion_col}")
        else:
            logger.warning("No emotion category column found")
    
    # Statistics counters
    stats = {
        'total': len(df),
        'created': 0,
        'skipped': 0,
        'missing_dirs': 0
    }
    
    # Process each entry
    for idx, row in tqdm(df.iterrows(), desc="Creating annotation files", total=len(df)):
        # Clean utterance name (remove extension if present)
        utterance_name = row['utterance'].split('.')[0]
        
        # Build annotation dictionary
        if has_labels:
            annotations = {
                'start': row['start'],
                'end': row['end'],
                'arousal': row['arousal'],
                'valence': row['valence']
            }
            # Add emotion if available
            if emotion_col and not pd.isna(row[emotion_col]):
                annotations['emotion'] = row[emotion_col]
        else:
            annotations = {
                'start': row['start'],
                'end': row['end']
            }
        
        # Path to save annotation file
        annotation_dir = os.path.join(frames_dir, row['video'], utterance_name)
        annotation_file = os.path.join(annotation_dir, 'annotations.gt')
        
        # Skip if file exists and not overwriting
        if not overwrite and os.path.exists(annotation_file):
            stats['skipped'] += 1
            continue
        
        # Check if directory exists
        if not os.path.isdir(annotation_dir):
            stats['missing_dirs'] += 1
            continue
        
        # Save annotation file
        try:
            with open(annotation_file, 'wb') as f:
                pickle.dump(annotations, f, protocol=2)
            stats['created'] += 1
        except Exception as e:
            logger.error(f"Error saving annotation to {annotation_file}: {e}")
    
    # Log summary
    logger.info(f"Annotation processing complete:")
    logger.info(f"  Total entries: {stats['total']}")
    logger.info(f"  Annotations created: {stats['created']}")
    logger.info(f"  Entries skipped (already exist): {stats['skipped']}")
    logger.info(f"  Missing directories: {stats['missing_dirs']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Create annotation files for frames')
    parser.add_argument('--csv_file', type=str, required=True, help='Path to CSV/TSV file with annotations')
    parser.add_argument('--frames_dir', type=str, required=True, help='Directory containing frames')
    parser.add_argument('--no_labels', action='store_true', help='Indicate if CSV has no emotion labels')
    parser.add_argument('--overwrite', action='store_true', help='Overwrite existing annotation files')
    
    args = parser.parse_args()
    
    create_annotation_files(args.csv_file, args.frames_dir, not args.no_labels, args.overwrite)