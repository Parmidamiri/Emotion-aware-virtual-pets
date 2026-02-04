#!/usr/bin/env python3

# Referened from the following repositories:
# Referened https://stackoverflow.com/questions/61549401/cnn-vs-svm-for-smile-intensity-detection-training, https://github.com/UPC-AIDL-MER/multimodal_emotion_recognition
# https://stackoverflow.com/questions/77281991/i-am-using-whisper-to-transcribe-and-i-am-getting-the-below-error-unable-to-fig

import os
import sys
import cv2
import torch
import numpy as np
import argparse
import logging
import json
import time
from pathlib import Path
from collections import deque
import tempfile
import subprocess

import mediapipe as mp
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import whisper

import torch.nn as nn
import torch.nn.functional as F
import math

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Define emotion categories
EMOTION_CATEGORIES = ["Anger", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
NUM_EMOTIONS = len(EMOTION_CATEGORIES)

# Predefined landmark indices (enhanced) and constants
ENHANCED_INDICES_ORIGINAL = [
    33, 133, 160, 159, 158, 157, 173, 144, 145, 153, 154, 155, 362, 385, 386, 387, 388, 263, 373, 374, 380, 381, 382, 398,
    70, 63, 53, 52, 65, 105, 66, 107, 336, 296, 283, 282, 295, 300,
    1, 2, 3, 4, 5, 6, 168, 197, 195, 4, 5, 6, 189, 196, 419,
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 14, 87, 178, 88, 95,
    172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 323,
    203, 123, 50, 101, 31, 35, 143, 213, 122, 205, 36, 142, 126, 423, 351, 280, 330, 261, 265, 372, 433, 350, 425, 266, 371, 356
]
UNIQUE_ENHANCED_INDICES = sorted(list(set(ENHANCED_INDICES_ORIGINAL)))
NUM_UNIQUE_LANDMARKS = len(UNIQUE_ENHANCED_INDICES)
RAW_INPUT_DIM = NUM_UNIQUE_LANDMARKS * 2 

# Extract facial landmark features
class FeatureExtractor(nn.Module):
    def __init__(self, input_dim, use_derived_features=True, seq_len=60):
        super(FeatureExtractor, self).__init__()
        self.input_dim = input_dim
        self.use_derived_features = use_derived_features
        self.seq_len = seq_len
        self.num_landmarks = input_dim // 2
        # Landmark indices for geometric features
        self.eye_indices = {'left_w': [33, 133], 'left_h_top': [159, 145], 'left_h_bottom': [158, 153],
                            'right_w': [362, 263], 'right_h_top': [386, 374], 'right_h_bottom': [385, 380]}
        self.mouth_indices = {'width': [61, 291], 'height_top': [0, 13], 'height_bottom': [0, 14],
                              'inner_height': [13, 14], 'outer_height': [0, 17]}
        self.can_calc_eyes = self.num_landmarks >= 389
        self.can_calc_mouth = self.num_landmarks >= 292

    def _compute_distance(self, landmarks, p1_idx, p2_idx):
        # Compute Euclidean distance between two landmark points
        p1 = landmarks[:, :, p1_idx, :]
        p2 = landmarks[:, :, p2_idx, :]
        return torch.norm(p1 - p2, dim=2)

    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        if not self.use_derived_features:
            return x
        all_features = [x]
        landmarks = x.reshape(batch_size, seq_len, self.num_landmarks, 2)
        # Normalize landmarks relative to face center and size
        face_center = landmarks.mean(dim=2, keepdim=True)
        landmarks_centered = landmarks - face_center
        if self.can_calc_eyes:
            scale_dist = self._compute_distance(landmarks, self.eye_indices['left_w'][1], self.eye_indices['right_w'][0])
            face_size = scale_dist.unsqueeze(-1).unsqueeze(-1)
        else:
            face_size = torch.sqrt((landmarks_centered ** 2).sum(dim=3, keepdim=True)).max(dim=2, keepdim=True)[0]
        landmarks_normalized = landmarks_centered / (face_size + 1e-8)
        all_features.append(landmarks_normalized.reshape(batch_size, seq_len, -1))
        # Add temporal differences (velocity and acceleration)
        if seq_len > 1:
            velocities = landmarks_normalized[:, 1:] - landmarks_normalized[:, :-1]
            padding_vel = torch.zeros((batch_size, 1, self.num_landmarks, 2), device=x.device, dtype=x.dtype)
            velocities_padded = torch.cat([padding_vel, velocities], dim=1)
            all_features.append(velocities_padded.reshape(batch_size, seq_len, -1))
            if seq_len > 2:
                accelerations = velocities_padded[:, 1:] - velocities_padded[:, :-1]
                padding_accel = torch.zeros((batch_size, 1, self.num_landmarks, 2), device=x.device, dtype=x.dtype)
                accelerations_padded = torch.cat([padding_accel, accelerations], dim=1)
                all_features.append(accelerations_padded.reshape(batch_size, seq_len, -1))
            else:
                all_features.append(torch.zeros_like(velocities_padded).reshape(batch_size, seq_len, -1))
        else:
            all_features.append(torch.zeros_like(landmarks_normalized).reshape(batch_size, seq_len, -1))
            all_features.append(torch.zeros_like(landmarks_normalized).reshape(batch_size, seq_len, -1))
        # Append geometric features if available
        geometric = []
        if self.can_calc_eyes:
            le_h = self._compute_distance(landmarks_normalized, self.eye_indices['left_h_top'][0], self.eye_indices['left_h_bottom'][0])
            le_w = self._compute_distance(landmarks_normalized, self.eye_indices['left_w'][0], self.eye_indices['left_w'][1])
            geometric.append((le_h / (le_w + 1e-8)).unsqueeze(-1))
            re_h = self._compute_distance(landmarks_normalized, self.eye_indices['right_h_top'][0], self.eye_indices['right_h_bottom'][0])
            re_w = self._compute_distance(landmarks_normalized, self.eye_indices['right_w'][0], self.eye_indices['right_w'][1])
            geometric.append((re_h / (re_w + 1e-8)).unsqueeze(-1))
        if self.can_calc_mouth:
            mouth_h = self._compute_distance(landmarks_normalized, self.mouth_indices['inner_height'][0], self.mouth_indices['inner_height'][1])
            mouth_w = self._compute_distance(landmarks_normalized, self.mouth_indices['width'][0], self.mouth_indices['width'][1])
            geometric.append((mouth_h / (mouth_w + 1e-8)).unsqueeze(-1))
        if geometric:
            all_features.append(torch.cat(geometric, dim=2))
        return torch.cat(all_features, dim=2)

# Apply multi-scale CNN processing to extracted features
class MultiScaleCNN(nn.Module):
    def __init__(self, input_dim, hidden_dim=348, dropout=0.3):
        super(MultiScaleCNN, self).__init__()
        assert hidden_dim % 3 == 0, "hidden_dim must be divisible by 3"
        branch_dim = hidden_dim // 3
        self.branch1 = nn.Sequential(nn.Conv1d(input_dim, branch_dim, 1, 0), nn.GELU(), nn.Dropout(dropout))
        self.branch3 = nn.Sequential(nn.Conv1d(input_dim, branch_dim, 3, 1), nn.GELU(), nn.Dropout(dropout))
        self.branch5 = nn.Sequential(nn.Conv1d(input_dim, branch_dim, 5, 2), nn.GELU(), nn.Dropout(dropout))
        self.norm1 = nn.LayerNorm(branch_dim)
        self.norm3 = nn.LayerNorm(branch_dim)
        self.norm5 = nn.LayerNorm(branch_dim)
        self.projection = nn.Identity() if input_dim == hidden_dim else nn.Linear(input_dim, hidden_dim)
        self.norm_res = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        residual = self.projection(x)
        x_transposed = x.transpose(1, 2)
        out1 = self.branch1(x_transposed)
        out3 = self.branch3(x_transposed)
        out5 = self.branch5(x_transposed)
        out1_norm = self.norm1(out1.transpose(1,2)).transpose(1,2)
        out3_norm = self.norm3(out3.transpose(1,2)).transpose(1,2)
        out5_norm = self.norm5(out5.transpose(1,2)).transpose(1,2)
        out_concat = torch.cat([out1_norm, out3_norm, out5_norm], dim=1)
        return self.norm_res(out_concat.transpose(1, 2) + residual)

# Temporal attention to weight LSTM outputs
class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim):
        super(TemporalAttention, self).__init__()
        self.attention_net = nn.Sequential(nn.Linear(hidden_dim, 128), nn.Tanh(), nn.Linear(128, 1))
    def forward(self, lstm_output):
        scores = self.attention_net(lstm_output)
        weights = F.softmax(scores, dim=1)
        context = torch.sum(weights * lstm_output, dim=1)
        return context, weights.squeeze(-1)

# Main emotion recognition model combining CNN, LSTM, and attention
class EmotionRecognitionModel_V2_Refined(nn.Module):
    def __init__(self, raw_input_dim, seq_len=60, use_derived_features=True, cnn_hidden_dim=348, lstm_hidden=348, lstm_layers=2, dropout=0.4, num_emotions=NUM_EMOTIONS):
        super(EmotionRecognitionModel_V2_Refined, self).__init__()
        self.feature_extractor = FeatureExtractor(raw_input_dim, use_derived_features, seq_len)
        feature_dim = self.feature_extractor.get_output_dim()
        self.cnn_feature_extractor = MultiScaleCNN(feature_dim, cnn_hidden_dim, dropout)
        self.lstm = nn.LSTM(cnn_hidden_dim, lstm_hidden, lstm_layers, batch_first=True, dropout=dropout if lstm_layers>1 else 0, bidirectional=True)
        lstm_output_dim = lstm_hidden * 2
        self.temporal_attention = TemporalAttention(lstm_output_dim)
        self.arousal_head = nn.Sequential(nn.Linear(lstm_output_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1))
        self.valence_head = nn.Sequential(nn.Linear(lstm_output_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1))
        self.emotion_head = nn.Sequential(nn.Linear(lstm_output_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, num_emotions))
    def forward(self, x):
        features = self.feature_extractor(x)
        cnn_out = self.cnn_feature_extractor(features)
        lstm_out, _ = self.lstm(cnn_out)
        context, temporal = self.temporal_attention(lstm_out)
        arousal = self.arousal_head(context)
        valence = self.valence_head(context)
        emotion_logits = self.emotion_head(context)
        return arousal, valence, emotion_logits, {'temporal': temporal}

# Add method to compute output dimension for the feature extractor
def get_output_dim(self):
    dim = self.input_dim
    if not self.use_derived_features:
        return dim
    dim += self.input_dim * 3  # Normalized, Velocity, Acceleration
    if self.can_calc_eyes:
        dim += 2
    if self.can_calc_mouth:
        dim += 1
    return dim
FeatureExtractor.get_output_dim = get_output_dim

# Get the appropriate device for computation
def get_device():
    if torch.cuda.is_available():
        logger.info("Using CUDA device")
        return torch.device("cuda")
    try:
        import intel_extension_for_pytorch
        if torch.xpu.is_available():
            logger.info("Using Intel XPU device")
            return torch.device("xpu")
    except:
        pass
    logger.info("Using CPU device")
    return torch.device("cpu")

# Normalize fusion weights for modalities
def normalize_weights(weights):
    total = sum(weights.values())
    if total <= 0:
        num = len(weights)
        return {k: 1.0/num for k in weights} if num > 0 else {}
    return {k: v/total for k, v in weights.items()}

# Ensure probabilities sum to one and are in range [0,1]
def verify_probabilities(probs):
    result = {cat: max(0.0, min(1.0, probs.get(cat, 0.0))) for cat in EMOTION_CATEGORIES}
    total = sum(result.values())
    if total > 1e-6:
        result = {cat: p/total for cat, p in result.items()}
    else:
        logger.warning("Probability sum near zero, defaulting to Neutral.")
        result = {cat: 0.0 for cat in EMOTION_CATEGORIES}
        result["Neutral"] = 1.0
    return result

# Extract audio from a video using ffmpeg
def extract_audio_subprocess(video_path, audio_path):
    logger.info(f"Extracting audio from {video_path}")
    cmd = ['ffmpeg', '-y', '-i', str(video_path), '-vn', '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1', str(audio_path)]
    try:
        retcode = subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if retcode == 0 and os.path.exists(audio_path) and os.path.getsize(audio_path) > 100:
            logger.info("Audio extraction successful.")
            return True
        else:
            logger.error(f"ffmpeg failed (retcode {retcode}) or invalid output: {audio_path}")
            return False
    except FileNotFoundError:
        logger.error("ffmpeg not found. Check installation.")
        return False
    except Exception as e:
        logger.error(f"Audio extraction error: {e}")
        return False

# Transcribe extracted audio using Whisper
def transcribe_audio(audio_path, model_size="base.en"):
    logger.info(f"Transcribing audio using Whisper model '{model_size}'")
    try:
        model = whisper.load_model(model_size)
        result = model.transcribe(audio_path)
        logger.info("Transcription successful.")
        return result['text']
    except Exception as e:
        logger.error(f"Whisper transcription failed: {e}")
        return None

# Model to handle facial landmark based emotion recognition
class FacialSignalModel:
    def __init__(self, model_path, landmark_indices=UNIQUE_ENHANCED_INDICES, seq_len=9):
        self.device = get_device()
        self.landmark_indices = landmark_indices
        self.seq_len = seq_len
        self.num_landmarks = len(landmark_indices)
        self.raw_input_dim = self.num_landmarks * 2
        if self.raw_input_dim != RAW_INPUT_DIM:
            logger.warning(f"Model dim mismatch: {self.raw_input_dim} vs {RAW_INPUT_DIM}")
        try:
            self.model = self.load_model(model_path, self.raw_input_dim)
            logger.info(f"Loaded facial model from {model_path}")
        except Exception as e:
            logger.error(f"Facial model load failed: {e}")
            self.model = None

    def load_model(self, model_path, current_raw_input_dim):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"File not found: {model_path}")
        model = EmotionRecognitionModel_V2_Refined(
            raw_input_dim=current_raw_input_dim, seq_len=self.seq_len, use_derived_features=True,
            cnn_hidden_dim=348, lstm_hidden=348, lstm_layers=2, dropout=0.4, num_emotions=NUM_EMOTIONS
        )
        state_dict = torch.load(model_path, map_location='cpu')
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        return model

    def extract_landmarks_from_video(self, video_path, max_frames=9):
        mp_face_mesh = mp.solutions.face_mesh
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            logger.error(f"Cannot open video: {video_path}")
            return None
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames < 1:
            logger.warning("Video has no frames.")
            cap.release()
            return None
        indices_to_sample = np.linspace(0, total_frames-1, max_frames, dtype=int) if total_frames > max_frames else list(range(total_frames))
        sampled_landmarks = []
        processed_count = 0
        with mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5) as face_mesh:
            frame_num = -1
            while cap.isOpened() and processed_count < len(indices_to_sample):
                frame_num += 1
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_num == indices_to_sample[processed_count]:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = face_mesh.process(rgb_frame)
                    frame_landmarks = []
                    if results.multi_face_landmarks:
                        lmks = results.multi_face_landmarks[0].landmark
                        for idx in self.landmark_indices:
                            frame_landmarks.append([lmks[idx].x, lmks[idx].y] if idx < len(lmks) else [0.0, 0.0])
                        if len(frame_landmarks) != self.num_landmarks:
                            frame_landmarks = (frame_landmarks + [[0.0, 0.0]] * self.num_landmarks)[:self.num_landmarks]
                    else:
                        frame_landmarks = [[0.0, 0.0] for _ in range(self.num_landmarks)]
                    sampled_landmarks.append(frame_landmarks)
                    processed_count += 1
        cap.release()
        if not sampled_landmarks:
            logger.error("No landmarks extracted.")
            return None
        num_collected = len(sampled_landmarks)
        if num_collected < max_frames:
            padding_item = sampled_landmarks[-1] if num_collected > 0 else [[0.0, 0.0] for _ in range(self.num_landmarks)]
            sampled_landmarks.extend([padding_item] * (max_frames - num_collected))
        landmarks_array = np.array(sampled_landmarks[:max_frames], dtype=np.float32)
        if landmarks_array.shape != (self.seq_len, self.num_landmarks, 2):
            logger.error(f"Landmark shape {landmarks_array.shape} != expected ({self.seq_len}, {self.num_landmarks}, 2)")
            return None
        return landmarks_array

    def predict(self, landmarks_array):
        if self.model is None:
            logger.error("Facial model not loaded.")
            return None
        if landmarks_array is None:
            logger.warning("No landmarks for prediction.")
            return None
        if landmarks_array.shape != (self.seq_len, self.num_landmarks, 2):
            logger.warning(f"Input shape {landmarks_array.shape} != expected ({self.seq_len}, {self.num_landmarks}, 2)")
            return None
        try:
            landmarks_flat = landmarks_array.reshape(self.seq_len, -1)
            tensor_input = torch.tensor(landmarks_flat, dtype=torch.float32).unsqueeze(0).to(self.device)
            with torch.no_grad():
                _, _, emotion_logits, _ = self.model(tensor_input)
                emotion_probs = torch.softmax(emotion_logits, dim=1).squeeze(0)
            return {cat: emotion_probs[i].item() for i, cat in enumerate(EMOTION_CATEGORIES)}
        except Exception as e:
            logger.exception(f"Facial prediction error: {e}")
            return None

# Model for text-based emotion recognition using a Hugging Face model
class TextSignalModel:
    def __init__(self, model_name="j-hartmann/emotion-english-distilroberta-base"):
        self.device = get_device()
        self.model_name = model_name
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
            self.model.eval()
            self.emotion_mapping = {"anger": "Anger", "disgust": "Disgust", "fear": "Fear", "joy": "Happy", "neutral": "Neutral", "sadness": "Sad", "surprise": "Surprise"}
            logger.info(f"Loaded text model '{model_name}'")
        except Exception as e:
            logger.error(f"Text model '{model_name}' load failed: {e}")
            self.model = None

    def preprocess(self, text):
        return text.lower().strip() if isinstance(text, str) else ""

    def predict(self, text):
        if not self.model or not self.tokenizer:
            logger.error("Text model not loaded.")
            return None
        processed_text = self.preprocess(text)
        if not processed_text:
            logger.warning("Empty text for prediction.")
            return None
        try:
            inputs = self.tokenizer(processed_text, return_tensors="pt", truncation=True, max_length=512).to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
                probabilities = F.softmax(outputs.logits, dim=1).squeeze(0)
            result = {cat: 0.0 for cat in EMOTION_CATEGORIES}
            model_id2label = self.model.config.id2label
            for i, prob in enumerate(probabilities):
                model_emotion = model_id2label[i]
                mapped_emotion = self.emotion_mapping.get(model_emotion)
                if mapped_emotion:
                    result[mapped_emotion] += prob.item()
            return result
        except Exception as e:
            logger.exception(f"Text prediction error: {e}")
            return None

# Temporal smoother using exponential decay
class TemporalSmoother:
    def __init__(self, window_size=5, decay=0.7):
        self.window_size = max(1, window_size)
        self.decay = decay
        self.history = deque(maxlen=self.window_size)
    def update(self, probs_dict):
        if isinstance(probs_dict, dict):
            vector = np.array([probs_dict.get(cat, 0.0) for cat in EMOTION_CATEGORIES])
            self.history.appendleft(vector)
    def get_smoothed(self):
        if not self.history:
            return None
        current_size = len(self.history)
        weights = np.array([self.decay ** i for i in range(current_size)])
        weights /= np.sum(weights)
        history_array = np.array(list(self.history))
        smoothed = np.sum(history_array * weights[:, np.newaxis], axis=0)
        return {cat: smoothed[i] for i, cat in enumerate(EMOTION_CATEGORIES)}

# Fusion model combining facial and text modalities
class SocialSignalFusionModel:
    def __init__(self, face_model_path=None, text_model_name="j-hartmann/emotion-english-distilroberta-base", whisper_model_size="base.en", use_temporal=True, fusion_weights={"face": 0.25, "text": 0.75}):
        self.device = get_device()
        self.whisper_model_size = whisper_model_size
        self.face_model = FacialSignalModel(face_model_path, landmark_indices=UNIQUE_ENHANCED_INDICES) if face_model_path else None
        self.text_model = TextSignalModel(text_model_name)
        self.weights = normalize_weights(fusion_weights)
        if self.face_model is None or self.face_model.model is None:
            logger.warning("Face modality disabled.")
            self.weights['face'] = 0.0
        if self.text_model.model is None:
            logger.warning("Text modality disabled.")
            self.weights['text'] = 0.0
        self.weights = normalize_weights(self.weights)
        self.use_temporal = use_temporal
        self.smoother = TemporalSmoother() if use_temporal else None
        logger.info(f"Fusion Model - Face: {'On' if self.weights.get('face',0)>0 else 'Off'}, Text: {'On' if self.weights.get('text',0)>0 else 'Off'}, Weights: {self.weights}, Smoothing: {self.use_temporal}")

    def predict_from_video(self, video_path):
        start = time.time()
        video_path = Path(video_path)
        if not video_path.is_file():
            logger.error(f"Video file not found: {video_path}")
            return {"error": "Video file not found"}
        text_input = None
        face_input = None
        transcribed_text = "N/A"
        # Process text modality using audio transcription
        if self.weights.get("text", 0.0) > 0 and self.text_model.model:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_audio:
                audio_path = tmp_audio.name
            try:
                if extract_audio_subprocess(video_path, audio_path):
                    transcribed_text = transcribe_audio(audio_path, model_size=self.whisper_model_size)
                    text_input = transcribed_text if transcribed_text else None
                else:
                    logger.error("Audio extraction failed.")
            finally:
                if os.path.exists(audio_path):
                    os.remove(audio_path)
        # Process face modality using landmark extraction
        if self.weights.get("face", 0.0) > 0 and self.face_model and self.face_model.model:
            face_input = self.face_model.extract_landmarks_from_video(video_path)
        result = self.predict(face_input=face_input, text_input=text_input)
        result["processing_time_seconds"] = round(time.time() - start, 2)
        result["video_path"] = str(video_path)
        result["transcribed_text"] = transcribed_text
        return result

    def predict(self, face_input=None, text_input=None):
        face_probs = None
        text_probs = None
        if face_input is not None and self.face_model and self.face_model.model and self.weights.get("face",0) > 0:
            face_probs = self.face_model.predict(face_input)
        if text_input is not None and self.text_model and self.text_model.model and self.weights.get("text",0) > 0:
            text_probs = self.text_model.predict(text_input)
        combined = {cat: 0.0 for cat in EMOTION_CATEGORIES}
        active_weights = {}
        sources = []
        if face_probs:
            face_w = self.weights.get("face", 0)
            active_weights["face"] = face_w
            sources.append("face")
            for e, p in face_probs.items():
                combined[e] += p * face_w
        if text_probs:
            text_w = self.weights.get("text", 0)
            active_weights["text"] = text_w
            sources.append("text")
            for e, p in text_probs.items():
                combined[e] += p * text_w
        if not sources:
            logger.warning("No valid modalities.")
            combined = {cat: 1.0 if cat=="Neutral" else 0.0 for cat in EMOTION_CATEGORIES}
            source = "none"
        else:
            active_weight_sum = sum(active_weights.values())
            if active_weight_sum > 1e-6:
                combined = {e: p / active_weight_sum for e, p in combined.items()}
            else:
                combined = {cat: 1.0 if cat=="Neutral" else 0.0 for cat in EMOTION_CATEGORIES}
            combined = verify_probabilities(combined)
            source = "_".join(sources) if len(sources) > 1 else sources[0] + "_only"
        final_result = {}
        current_emotion = max(combined.items(), key=lambda item: item[1])[0]
        final_result["current_prediction"] = {"emotion": current_emotion, "probabilities": combined}
        final_result["source"] = source
        if self.use_temporal and self.smoother:
            self.smoother.update(combined)
            smoothed = self.smoother.get_smoothed()
            if smoothed:
                smoothed_emotion = max(smoothed.items(), key=lambda item: item[1])[0]
                final_result["smoothed_prediction"] = {"emotion": smoothed_emotion, "probabilities": verify_probabilities(smoothed)}
        if face_probs:
            final_result["diagnostics_face_prediction"] = verify_probabilities(face_probs)
        if text_probs:
            final_result["diagnostics_text_prediction"] = verify_probabilities(text_probs)
        return final_result

# Main execution for prediction
def main():
    parser = argparse.ArgumentParser(description="Multimodal Emotion Recognition (Face+Text)")
    parser.add_argument("video_path", type=str, help="Path to input video file")
    args = parser.parse_args()
    default_face_model_path = "trained_models/model_enhanced_final_best.pth"
    default_text_model_name = "j-hartmann/emotion-english-distilroberta-base"
    default_whisper_model = "base.en"
    fixed_fusion_weights = {"face": 0.25, "text": 0.75}
    use_temporal_smoothing = True
    logger.info(f"Face Model: {default_face_model_path} | Text Model: {default_text_model_name} | Whisper: {default_whisper_model} | Weights: {fixed_fusion_weights} | Smoothing: {use_temporal_smoothing}")
    model = SocialSignalFusionModel(
        face_model_path=default_face_model_path,
        text_model_name=default_text_model_name,
        whisper_model_size=default_whisper_model,
        use_temporal=use_temporal_smoothing,
        fusion_weights=fixed_fusion_weights
    )
    if model.weights.get("face", 0.0) <= 0 and model.weights.get("text", 0.0) <= 0:
        logger.error("No active modalities.")
        sys.exit(1)
    result = model.predict_from_video(args.video_path)
    print(json.dumps(result, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
