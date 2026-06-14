# EEG-Based Music Emotion Recognition

Multi-architecture study of emotion recognition from EEG signals recorded while
participants listened to music, using the [MUSIN-G dataset](https://openneuro.org/datasets/ds003774)
(OpenNeuro ds003774). Four complementary models are developed and evaluated under
both stratified and Leave-One-Subject-Out (LOSO) cross-validation to test
subject-independent generalization.

This repository accompanies the paper *"EEG-Based Music Emotion Recognition Through
Contrastive Learning, Multimodal Fusion, and Graph Attention Networks"*.

## Dataset

- **Source:** OpenNeuro ds003774 (MUSIN-G — Music Listening, Genre)
- **Participants:** 20 (16 male, 4 female), age 25.3 ± 3.38 years
- **Stimuli:** 12 songs spanning Carnatic classical, Hindustani classical, Indian
  folk, soft jazz, Goth Rock, and progressive rock
- **Labels:** Self-reported familiarity/enjoyment (1–5), mapped to three emotion
  classes — Happy (1–2), Neutral (3), Sad (4–5)
- **Preprocessing (common to all models):** band-pass filtering (1–50 Hz),
  ICA-based artifact removal, average re-referencing, 4-second sliding windows
  with 2-second overlap

## Models

### 1. CNN-BiLSTM (baseline)
Hand-crafted spectral and Hjorth features (1935-dim per epoch) → 1D residual CNN
→ Bidirectional LSTM → classification head. Evaluated on 12-class music session
classification.

- **Result:** 49.78% test accuracy (vs. 8.33% chance baseline)

### 2. FBCL-Net (Frequency-Band Contrastive Learning Network)
Four-branch architecture (band attention, stats/ratio encoder, Hjorth encoder,
temporal CNN-BiLSTM with attention pooling), trained with a combined
cross-entropy + supervised contrastive loss to reduce cross-subject variability.

- **Result:** Markedly improved embedding separability — t-SNE shows tight,
  well-separated per-song clusters after contrastive training, compared to
  heavy overlap beforehand.

### 3. Multimodal EEG-Audio Fusion Network
Combines hand-crafted EEG features (PSD, differential entropy, FAA, sample
entropy, theta/beta ratio) with `facebook/wav2vec2-base` audio embeddings and an
EEG-audio alignment score, classified with Random Forest / XGBoost / KNN / SVM /
MLP. SHAP analysis identifies the most influential neural biomarkers.

- **Result:** Gamma/beta-band differential entropy and PSD (notably channel 77)
  were consistently the most important features across all three emotion classes.

### 4. MuSE-GAT (Music-EEG Graph Attention Network)
Builds electrode-level brain graphs from Differential Entropy and Phase Locking
Value, combining a static spectral GCN with a learned dynamic graph attention
branch, fused via cross-graph gated attention. Multi-task learner predicting
emotion class, valence/arousal/enjoyment/familiarity, with a DANN branch for
subject-invariance and a music-aware contrastive loss.

- **Result:** 54.8% three-class emotion accuracy under 20-fold LOSO — the
  best-performing subject-independent model — plus interpretable functional
  connectivity biomarkers (top-20 inter-electrode connections).

## Results Summary

| Model | Task | Key Innovation | Headline Result |
|---|---|---|---|
| CNN-BiLSTM | 12-song classification | Spatial-temporal EEG modeling | 49.78% accuracy |
| FBCL-Net | 12-song classification | Band attention + supervised contrastive learning | Markedly improved embedding separation |
| Multimodal EEG-Audio Fusion | Emotion recognition | Wav2Vec2 audio fusion + SHAP | Gamma/beta-band biomarker discovery |
| MuSE-GAT | Emotion recognition | Spectral GCN + Dynamic GAT + multi-task learning | 54.8% accuracy (LOSO) + connectivity biomarkers |

## Repository Structure

```
.
├── CNN-BiLSTM_songClassification.ipynb   # Model 1: CNN-BiLSTM baseline
├── FBCL-NET_songClassification.ipynb     # Model 2: Frequency-Band Contrastive Learning Network
├── Multimodal_EEGAudio_Fusion.ipynb       # Data preprocessing + Multimodal EEG-Audio Fusion (Model 3)
├── MuSE-GAT_EmotionRecognition.ipynb      # Model 4: Music-EEG Graph Attention Network
├── paper/                                  # Full report (PDF)
└── README.md
```

> **Note:** Notebooks were developed and run on Google Colab / Kaggle with
> Drive-mounted data. Update the `DATASET_DIR` / data path variables at the top
> of each notebook to point to your local copy of the MUSIN-G dataset before
> running.

## Setup

```bash
pip install mne scikit-learn matplotlib seaborn scipy tqdm \
            imbalanced-learn librosa torchvision Pillow psutil \
            torch transformers
```

## Authors

Kavya Penikalapati, Akshaya Giri Guduru, Nagadeep Reddy, Adithya S,
Rushik Rohan Chitta — Department of Artificial Intelligence and Data Science,
Amrita Vishwa Vidyapeetham, Amritapuri.

## Future Work

- Validation on additional datasets (DEAP, DREAMER)
- Continuous emotion annotation for finer temporal alignment
- Subject-personalized fine-tuning (e.g., MAML, prototypical networks)
- Model compression for real-time BCI deployment
- Integration of additional biosignals (GSR, HRV, fEMG)
