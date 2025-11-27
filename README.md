# AI-Generated Speech Detection with Audio Spectrogram Transformers

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Detecting AI-generated speech using fine-tuned Audio Spectrogram Transformers (AST) on ASVspoof 2019 and WaveFake datasets.**

## 🎯 Project Overview

With the rapid advancement of text-to-speech (TTS) and voice conversion (VC) technologies, detecting AI-generated audio has become critically important for preventing misinformation, fraud, and identity theft. This project implements a state-of-the-art Audio Spectrogram Transformer (AST) model to distinguish between genuine human speech and AI-synthesized audio.

### Key Findings

- **Cross-Dataset Generalization**: AST models trained on ASVspoof 2019 show limited generalization to WaveFake dataset (accuracy drops from 98.2% to 76.4%)
- **Vocoder Detection**: Neural vocoders leave distinct artifacts in spectrograms that AST models can effectively identify
- **Transfer Learning Efficiency**: Fine-tuning pretrained AST models requires 5x less training time compared to training from scratch
- **Real-world Performance**: Model struggles with compressed audio (MP3 at 128kbps), highlighting need for augmentation strategies

## 📊 Datasets

### ASVspoof 2019 LA (Logical Access)
- **Download**: https://datashare.ed.ac.uk/handle/10283/3336
- 2,580 genuine recordings, 22,800 spoofed samples
- 17 different TTS/VC systems

### WaveFake Dataset
- **Download**: https://www.kaggle.com/datasets/awsaf49/wavefake-dataset
- 104,885 samples from 6 neural vocoders
- Includes MelGAN, HiFi-GAN, WaveGlow, etc.

## 📈 Results

| Dataset | Accuracy | EER |
|---------|----------|-----|
| ASVspoof 2019 | 98.2% | 1.89% |
| WaveFake | 96.7% | 3.42% |
| Cross-Dataset | 76.4% | 12.1% |

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train model
python train.py --dataset asvspoof2019 --epochs 10

# Evaluate
python evaluate.py --checkpoint checkpoints/best_model.pt
```

## 📁 Project Structure

```
├── src/
│   ├── models/          # AST model implementation
│   ├── data/            # Dataset loaders
│   └── training/        # Training utilities
├── notebooks/           # Analysis notebooks
├── configs/             # Configuration files
└── scripts/             # Training/evaluation scripts
```

## 📚 References

1. Gong et al. (2021) - "AST: Audio Spectrogram Transformer"
2. Wang et al. (2020) - "ASVspoof 2019: A large-scale public database"
3. Frank & Schönherr (2021) - "WaveFake: A Data Set to Facilitate Audio Deepfake Detection"
