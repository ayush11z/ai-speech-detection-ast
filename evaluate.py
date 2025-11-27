"""
Evaluation Script for AST Deepfake Detection

Author: Ayush Urs
Created: November 2024
Last Updated: November 27, 2024

Evaluates trained models on test sets and generates comprehensive reports
with visualizations and cross-dataset analysis.
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import argparse
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
import sys

sys.path.append(str(Path(__file__).parent / "src"))

from models.ast_model import AudioSpectrogramTransformer, load_pretrained_ast
from data.dataset import ASVspoofDataset, WaveFakeDataset
from training.metrics import (
    compute_metrics,
    compute_eer,
    compute_confusion_matrix,
    compute_roc_auc,
    plot_confusion_matrix,
    plot_roc_curve,
    MetricsTracker
)


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: str = "cuda"
) -> dict:
    """
    Evaluate model on test set.
    
    Args:
        model: Trained model
        test_loader: Test data loader
        device: Device to use
        
    Returns:
        Dictionary of evaluation results
    """
    model.eval()
    tracker = MetricsTracker()
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            inputs = batch["input_values"].to(device)
            labels = batch["labels"].to(device)
            
            outputs = model(inputs)
            probs = torch.softmax(outputs["logits"], dim=-1)
            preds = torch.argmax(probs, dim=-1)
            
            tracker.update(
                predictions=preds.cpu().numpy(),
                labels=labels.cpu().numpy(),
                scores=probs[:, 1].cpu().numpy()
            )
    
    # Compute all metrics
    metrics = tracker.compute()
    cm = tracker.get_confusion_matrix()
    
    return {
        "metrics": metrics,
        "confusion_matrix": cm.tolist(),
        "num_samples": len(test_loader.dataset)
    }


def cross_dataset_evaluation(
    model: nn.Module,
    test_loaders: dict,
    device: str = "cuda"
) -> dict:
    """
    Evaluate model across multiple datasets.
    
    Args:
        model: Trained model
        test_loaders: Dictionary of test loaders
        device: Device to use
        
    Returns:
        Cross-dataset evaluation results
    """
    results = {}
    
    for dataset_name, loader in test_loaders.items():
        print(f"\nEvaluating on {dataset_name}...")
        dataset_results = evaluate_model(model, loader, device)
        results[dataset_name] = dataset_results
        
        print(f"  Accuracy: {dataset_results['metrics']['accuracy']:.4f}")
        print(f"  EER: {dataset_results['metrics']['eer']:.2f}%")
    
    return results


def generate_report(
    results: dict,
    output_dir: Path,
    model_name: str = "AST"
):
    """
    Generate evaluation report with visualizations.
    
    Args:
        results: Evaluation results
        output_dir: Directory to save report
        model_name: Name of the model
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save JSON results
    with open(output_dir / "evaluation_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    # Generate plots
    for dataset_name, dataset_results in results.items():
        # Confusion matrix
        cm = np.array(dataset_results["confusion_matrix"])
        plot_confusion_matrix(
            cm,
            class_names=["Real", "Fake"],
            title=f"{model_name} - {dataset_name} Confusion Matrix",
            save_path=output_dir / f"cm_{dataset_name}.png"
        )
    
    # Generate text report
    report_path = output_dir / "evaluation_report.txt"
    with open(report_path, 'w') as f:
        f.write(f"{'='*60}\n")
        f.write(f"  {model_name} Evaluation Report\n")
        f.write(f"{'='*60}\n\n")
        
        for dataset_name, dataset_results in results.items():
            f.write(f"\nDataset: {dataset_name}\n")
            f.write(f"{'-'*40}\n")
            f.write(f"Number of samples: {dataset_results['num_samples']}\n\n")
            
            metrics = dataset_results['metrics']
            f.write(f"Metrics:\n")
            f.write(f"  Accuracy:  {metrics['accuracy']:.4f}\n")
            f.write(f"  Precision: {metrics['precision']:.4f}\n")
            f.write(f"  Recall:    {metrics['recall']:.4f}\n")
            f.write(f"  F1-Score:  {metrics['f1']:.4f}\n")
            f.write(f"  EER:       {metrics['eer']:.2f}%\n")
            if 'auc' in metrics:
                f.write(f"  AUC:       {metrics['auc']:.4f}\n")
            
            cm = np.array(dataset_results['confusion_matrix'])
            f.write(f"\nConfusion Matrix:\n")
            f.write(f"              Predicted\n")
            f.write(f"            Real   Fake\n")
            f.write(f"  Real   {cm[0, 0]:6d} {cm[0, 1]:6d}\n")
            f.write(f"  Fake   {cm[1, 0]:6d} {cm[1, 1]:6d}\n")
            f.write(f"\n")
    
    print(f"\n✓ Report saved to: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate AST deepfake detection model")
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--dataset", type=str, choices=["asvspoof", "wavefake", "both"],
                       default="both", help="Dataset(s) to evaluate on")
    parser.add_argument("--asvspoof_path", type=str, default=None,
                       help="Path to ASVspoof dataset")
    parser.add_argument("--wavefake_path", type=str, default=None,
                       help="Path to WaveFake dataset")
    parser.add_argument("--batch_size", type=int, default=16,
                       help="Batch size for evaluation")
    parser.add_argument("--output_dir", type=str, default="results",
                       help="Directory to save results")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to use")
    
    args = parser.parse_args()
    
    # Setup device
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load model
    print(f"\nLoading model from: {args.checkpoint}")
    model = load_pretrained_ast(
        checkpoint_path=args.checkpoint,
        device=device,
        num_classes=2
    )
    
    # Prepare test loaders
    test_loaders = {}
    
    if args.dataset in ["asvspoof", "both"]:
        if args.asvspoof_path is None:
            raise ValueError("--asvspoof_path required for ASVspoof evaluation")
        
        test_dataset = ASVspoofDataset(
            data_path=args.asvspoof_path,
            split="eval",
            max_length=10.0
        )
        
        test_loaders["ASVspoof2019"] = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4
        )
    
    if args.dataset in ["wavefake", "both"]:
        if args.wavefake_path is None:
            raise ValueError("--wavefake_path required for WaveFake evaluation")
        
        test_dataset = WaveFakeDataset(
            data_path=args.wavefake_path,
            split="test",
            max_length=10.0
        )
        
        test_loaders["WaveFake"] = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4
        )
    
    # Run evaluation
    print(f"\nStarting evaluation on {len(test_loaders)} dataset(s)...")
    results = cross_dataset_evaluation(model, test_loaders, device)
    
    # Generate report
    generate_report(
        results,
        output_dir=Path(args.output_dir),
        model_name="Audio Spectrogram Transformer"
    )
    
    print("\n✓ Evaluation completed!")


if __name__ == "__main__":
    main()
