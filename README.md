# Emotion-Aware Virtual Companions: Multimodal Interaction with Personality-Driven Pets

## About This Project
This repository contains a **university group project** completed for CMPT 419.  
The project explores multimodal emotion recognition and personality-driven virtual companions.

**My contributions included:**
- Data preprocessing and optimization for the OMG-Emotion dataset
- Facial landmark–based emotion recognition using MediaPipe
- Model training, evaluation, and analysis in PyTorch
- Implementation of social signal recognition pipelines in Python


## Dataset used

Our emotion recognition models were trained and evaluated using two primary datasets:

1. **OMG-Emotion Dataset**: This publicly available dataset provided approximately 400+ videos, which were processed into 1,671 utterance segments. Each segment includes annotations for valence, arousal, and categorical emotions.

2. **Custom 20-Video Dataset**: We created a supplementary dataset consisting of 20 videos of team members expressing 7 classes of emotions. This dataset was primarily used for validation and fine-tuning.


## Challenges and Limitations

A significant challenge was addressing the missing data in the OMG-Emotion dataset. Out of the 2,442 expected videos, only 1,700 (69.62%) were successfully downloaded and processed. The remaining videos were either missing (742) or had empty directories (88), likely due to videos being removed from their original hosting platforms or regional access restrictions.

For model training and validation, we followed the established train/validation split provided with the OMG dataset. Our preprocessing pipeline resulted in sequences of 9-60 frames per utterance, each represented by its corresponding landmark set. The confusion matrices from our validation process revealed that all our models struggled with distinguishing between certain emotion pairs, neutral expressions and other subtle emotional cues.

## Branches
- `main`: Stable version
- `dev`: Development work (current active branch)

## Commit Message Format
- `fix:` Bug fix
- `docs:` Documentation changes
- `refact:` Code refactoring
- `chore:` Regular additions to the code

## Project Overview
Our team built emotionally intelligent virtual pets that react in real time to users' nonverbal cues. We started with plans to use full image data and voice analysis, but quickly realized this would need over 21GB of storage. We switched to using facial landmarks instead, which worked much better. Our final system combines facial emotion recognition (using MediaPipe Face Mesh) with text-based emotion analysis (using OpenAI Whisper and Emotion English DistilRoBERTa-base) to control personality-specific pet animations in Unity 3D. This approach cut down data storage needs while still capturing the emotional signals needed for good interactions. We created three distinct virtual pets: a shy cat, an enthusiastic dog, and a crazy penguin, each with unique personality traits that respond differently to detected user emotions.

## Folder Structure
The repository is organized as follows:

```
project-cmpt419
├── .gitignore
├── data-prep
│   ├── face_channel.py
│   ├── face_detection.py
│   ├── get_annotations.py
│   ├── optimize_omg_dataset.py
│   ├── prepare_data.py
│   ├── prepare_data_validation.py
│   ├── preprocess_all.py
│   └── video2frames.py
├── preprocessing.log
├── README.md
├── requirements.txt
├── social_signal_recognition.py
├── trained_models
│   ├── model_enhanced_final_best.pth
│   ├── model_full_final_best.pth
│   └── model_standard_final_best.pth
└── video_model_2.0.ipynb
```

- `data-prep/`: Scripts for downloading, processing, annotating, and optimizing the dataset
- `trained_models/`: Model checkpoints for enhanced, full, and standard configurations
- `social_signal_recognition.py` & `video_model_2.0.ipynb`: Main scripts for model training and evaluation

## Design Decisions and Tradeoffs
The most significant design tradeoff involved replacing full-frame image processing with facial landmark representations, reducing storage requirements by over 96% while preserving essential emotional cues.


### Comparison to Original Proposal
Our final implementation successfully achieved many of the core objectives outlined in our initial proposal, though with several pragmatic adjustments:

#### Objectives Achieved:

- We implemented real-time social signal detection through facial expression recognition using MediaPipe
- We integrated voice tone analysis through OpenAI Whisper for speech-to-text conversion
- We developed a multimodal fusion approach combining facial and text-based emotional cues
- We created distinct virtual pet personalities that respond differently to detected emotions

Key Changes and Adaptations:

- Data Processing Approach: We initially planned to use full image data alongside voice signals, but the massive storage requirements (21GB+) forced us to pivot to facial landmarks. This proved to be a crucial optimization, reducing storage needs by 96% while still capturing essential emotional information.
- Pet Personalities: We implemented three of the four originally proposed pet personalities (enthusiastic dog, shy cat, and added a crazy penguin instead of the curious fox and grumpy hedgehog). Based on our user testing, this provided sufficient diversity to evaluate our core hypothesis about personality-driven interactions.
- Classification Strategy: Our original plan focused on four discrete emotion classes for both face and voice. In practice, we expanded this to seven classes (anger, disgust, fear, joy, neutral, sadness, and surprise) based on the OMG Dataset and challenge guidelines,
- Fusion Weighting: Rather than the balanced approach initially envisioned, we discovered that text-based emotion recognition was significantly more reliable, leading us to implement a 75% (text) / 25% (facial) weighted fusion approach for optimal performance.

## Dependencies and Requirements
- Python 3.10 or above
- PyTorch (with optional Intel Extension for PyTorch - IPEX)
- MediaPipe
- Transformers (Hugging Face)
- OpenAI Whisper
- Matplotlib, Pandas, NumPy, tqdm, Seaborn, Scikit-learn
- yt-dlp
- jupyterlab
- opencv-python
- librosa

Install everything with:
```bash
pip install -r requirements.txt
```

## How to Run the Code

### Data Preparation
Run the scripts in the data-prep folder in order (or just use preprocess_all.py) to download videos, convert them to frames, annotate, and optimize the dataset. Make sure your environment has access to external tools like ffmpeg and yt-dlp. Optimize script is not part of the preprocess_all.

### Training and Evaluation
Run video_model_2.0.ipynb to train and evaluate the emotion recognition models. Trained models will be saved in the trained_models folder.

## External Resources
The following assets are hosted externally due to size constraints:

- Demo Video: [Watch Demo Video](https://drive.google.com/file/d/1jt0dJq5jNcn00VPb-3LYxMC1HE_M-UQg/view)
- Custom 20-Video Dataset (for model creation): [Access 20-Video Dataset](https://drive.google.com/drive/folders/1sgeRAs7iZkfBR7UNrSUZ8fqmmFNFGsDT)
- Processed OMG-Emotion Dataset: [Access Processed OMG-Emotion Data](https://drive.google.com/drive/folders/1kFpTlS8Qvi5MWQc5hPmFrTq7civgVUnX?usp=sharing)
- 3D Assets: [3D Assets](https://drive.google.com/drive/folders/1aHS_F11yNiBI9cBp5PLPHlQMW2tH7Lt7)

## Final Thoughts and Future Directions

Our implementation demonstrates the feasibility and effectiveness of combining multimodal emotion recognition with personality-driven virtual pet interactions. We’re disappointed with the facial landmark model’s lower performance, achieving only 34–38% accuracy, and plan to invest more effort in improving it, potentially by revisiting the fusion approach with optimized image data. This project highlighted the complexity of social signal processing; it’s a challenging task that can’t be easily tackled, and our results, show that more research and development are needed to make emotionally intelligent systems truly effective.
