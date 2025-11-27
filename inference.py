"""
Simple Inference Script for Audio Deepfake Detection

Author: Ayush Kumar
Created: November 2024
Last Updated: November 27, 2024

Quick testing script for detecting AI-generated speech in audio files.
Provides real-time predictions with confidence scores.
"""

import torch
import torchaudio
import argparse
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent / "src"))

from models.ast_model import load_pretrained_ast, FeatureExtractorWrapper


def predict_audio(
    audio_path: str,
    model_path: str,
    device: str = "cuda"
) -> dict:
    """
    Predict if audio is real or AI-generated.
    
    Args:
        audio_path: Path to audio file
        model_path: Path to trained model checkpoint
        device: Device to use for inference
        
    Returns:
        Dictionary with prediction results
    """
    # Load model
    print(f"Loading model from: {model_path}")
    model = load_pretrained_ast(model_path, device=device)
    model.eval()
    
    # Load audio
    print(f"Loading audio: {audio_path}")
    waveform, sr = torchaudio.load(audio_path)
    
    # Prepare features
    feature_extractor = FeatureExtractorWrapper()
    features = feature_extractor(waveform, sampling_rate=sr)
    
    # Move to device
    inputs = features["input_values"].to(device)
    
    # Predict
    with torch.no_grad():
        outputs = model(inputs)
        probs = torch.softmax(outputs["logits"], dim=-1)
        pred_class = torch.argmax(probs, dim=-1).item()
        confidence = probs[0, pred_class].item()
    
    # Format results
    label = "REAL" if pred_class == 0 else "FAKE (AI-Generated)"
    
    return {
        "prediction": label,
        "confidence": confidence,
        "probability_real": probs[0, 0].item(),
        "probability_fake": probs[0, 1].item()
    }


def main():
    parser = argparse.ArgumentParser(description="Detect AI-generated speech")
    parser.add_argument("--audio", type=str, required=True,
                       help="Path to audio file (.wav, .flac, .mp3)")
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to use (cuda/cpu)")
    
    args = parser.parse_args()
    
    # Check if audio file exists
    if not Path(args.audio).exists():
        print(f"Error: Audio file not found: {args.audio}")
        return
    
    # Check if checkpoint exists
    if not Path(args.checkpoint).exists():
        print(f"Error: Checkpoint not found: {args.checkpoint}")
        return
    
    # Setup device
    device = args.device if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA not available, using CPU")
    
    # Run prediction
    print("\n" + "="*60)
    print("  Audio Deepfake Detection")
    print("="*60 + "\n")
    
    results = predict_audio(args.audio, args.checkpoint, device)
    
    # Display results
    print("\n" + "="*60)
    print("  RESULTS")
    print("="*60)
    print(f"\nPrediction: {results['prediction']}")
    print(f"Confidence: {results['confidence']:.2%}")
    print(f"\nDetailed Probabilities:")
    print(f"  Real Speech:      {results['probability_real']:.2%}")
    print(f"  AI-Generated:     {results['probability_fake']:.2%}")
    print("\n" + "="*60)
    
    # Interpretation
    if results['confidence'] > 0.9:
        certainty = "very high"
    elif results['confidence'] > 0.75:
        certainty = "high"
    elif results['confidence'] > 0.6:
        certainty = "moderate"
    else:
        certainty = "low"
    
    print(f"\nInterpretation: The model has {certainty} confidence in this prediction.")
    
    if results['prediction'] == "FAKE (AI-Generated)":
        print("\n⚠️  Warning: This audio may be AI-generated.")
        print("Consider verifying through additional means before acting on this information.")
    else:
        print("\n✓ This audio appears to be genuine human speech.")
    
    print("\n" + "="*60 + "\n")


if __name__ == "__main__":
    main()
