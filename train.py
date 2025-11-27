"""
Training Script for Audio Spectrogram Transformer (AST) Deepfake Detection

Author: Ayush Kumar
Created: November 2024
Last Updated: November 27, 2024

This script implements a complete training pipeline for detecting AI-generated speech
using Audio Spectrogram Transformers. It includes:
    - Automated data loading and preprocessing
    - Mixed precision training (FP16) for faster training
    - Differential learning rates for transfer learning
    - Multiple loss functions (Cross-Entropy, Focal Loss, Label Smoothing)
    - Learning rate scheduling (Cosine Annealing, Step Decay)
    - Early stopping to prevent overfitting
    - Automatic checkpoint saving and model versioning
    - Comprehensive metrics tracking and logging

Usage:
    python train.py --config configs/asvspoof_config.yaml \
                    --dataset asvspoof \
                    --data_path /path/to/ASVspoof2019_LA \
                    --device cuda

Requirements:
    - PyTorch >= 2.0.0
    - transformers >= 4.30.0
    - torchaudio >= 2.0.0
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import argparse
import os
import json
import numpy as np
from tqdm import tqdm
from pathlib import Path
import sys

# Add src directory to Python path for module imports
sys.path.append(str(Path(__file__).parent / "src"))

# Import custom modules
from models.ast_model import AudioSpectrogramTransformer
from data.dataset import ASVspoofDataset, WaveFakeDataset
from training.metrics import compute_metrics, compute_eer
from training.losses import FocalLoss, LabelSmoothingCrossEntropy
from utils.config import load_config


class Trainer:
    """
    Main training manager for AST deepfake detection models.
    
    This class handles the complete training workflow including:
    - Model initialization and optimization
    - Training and validation loops
    - Learning rate scheduling
    - Checkpoint management
    - Metrics tracking and visualization
    
    The trainer uses best practices from recent deep learning research:
    - Mixed precision training (AMP) for 2x speedup with minimal accuracy loss
    - Gradient clipping to prevent exploding gradients
    - Differential learning rates (10x lower for pretrained layers)
    - Early stopping based on validation accuracy
    
    Attributes:
        model (nn.Module): The AST model being trained
        train_loader (DataLoader): DataLoader for training data
        val_loader (DataLoader): DataLoader for validation data
        config (dict): Configuration dictionary with hyperparameters
        device (str): Device to train on ('cuda' or 'cpu')
        optimizer (Optimizer): PyTorch optimizer (AdamW or SGD)
        criterion (Loss): Loss function for training
        scheduler (Scheduler): Learning rate scheduler
        scaler (GradScaler): Mixed precision scaler for FP16 training
        history (dict): Training history for plotting curves
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict,
        device: str = "cuda"
    ):
        """
        Initialize the trainer with model, data, and configuration.
        
        Args:
            model: PyTorch model to train (AudioSpectrogramTransformer)
            train_loader: DataLoader providing training batches
            val_loader: DataLoader providing validation batches
            config: Dictionary containing all hyperparameters:
                - optimizer: {type, lr, weight_decay}
                - loss: {type, label_smoothing, alpha, gamma}
                - scheduler: {type, min_lr, step_size}
                - epochs: Number of training epochs
                - batch_size: Batch size for training
                - patience: Early stopping patience
            device: Device to run training on ('cuda' or 'cpu')
        """
        # Move model to specified device (GPU or CPU)
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # Setup optimizer with differential learning rates
        # Pretrained encoder gets 10x lower learning rate than classifier
        self.optimizer = self._create_optimizer()
        
        # Setup loss function (CE, Focal, or Label Smoothing)
        self.criterion = self._create_criterion()
        
        # Setup learning rate scheduler for gradual LR decay
        self.scheduler = self._create_scheduler()
        
        # Mixed precision training for faster training with minimal accuracy loss
        # FP16 computation is ~2x faster on modern GPUs
        self.use_amp = config.get("use_amp", True)
        self.scaler = GradScaler() if self.use_amp else None
        
        # Training state variables
        self.current_epoch = 0
        self.best_val_loss = float('inf')  # Track best validation loss
        self.best_val_acc = 0.0  # Track best validation accuracy
        self.patience_counter = 0  # Counter for early stopping
        
        # History dictionary to store metrics for each epoch
        # Used for plotting training curves and analyzing convergence
        self.history = {
            "train_loss": [],      # Training loss per epoch
            "train_acc": [],       # Training accuracy per epoch
            "val_loss": [],        # Validation loss per epoch
            "val_acc": [],         # Validation accuracy per epoch
            "val_eer": [],         # Validation Equal Error Rate per epoch
            "learning_rate": []    # Learning rate per epoch
        }
        
    def _create_optimizer(self):
        """
        Create optimizer with differential learning rates for transfer learning.
        
        Key insight: Pretrained encoder layers should have lower learning rates
        to preserve learned features, while the classifier head can learn faster.
        This is a standard transfer learning technique.
        
        We use:
        - AdamW: Adam with weight decay (better than L2 regularization)
        - Differential LR: encoder gets lr/10, classifier gets full lr
        
        Returns:
            torch.optim.Optimizer: Configured optimizer (AdamW or SGD)
        """
        config = self.config["optimizer"]
        
        # Separate parameters into encoder (pretrained) and classifier (new)
        encoder_params = []
        classifier_params = []
        
        for name, param in self.model.named_parameters():
            if 'ast_model' in name:
                # These are pretrained AST encoder parameters
                encoder_params.append(param)
            else:
                # These are the new classification head parameters
                classifier_params.append(param)
        
        # Create parameter groups with different learning rates
        # This is crucial for transfer learning - we don't want to destroy
        # the pretrained features by using too high a learning rate
        param_groups = [
            {
                "params": encoder_params,
                "lr": config["lr"] * 0.1  # 10x lower LR for pretrained layers
            },
            {
                "params": classifier_params,
                "lr": config["lr"]  # Full LR for new classification head
            }
        ]
        
        # Create optimizer based on config
        if config["type"] == "adamw":
            # AdamW is Adam with decoupled weight decay
            # Better than Adam + L2 regularization
            return optim.AdamW(
                param_groups,
                lr=config["lr"],
                weight_decay=config.get("weight_decay", 1e-4),
                betas=(0.9, 0.999),  # Default momentum parameters
                eps=1e-8  # Small constant for numerical stability
            )
        elif config["type"] == "sgd":
            # Stochastic Gradient Descent with momentum
            # Sometimes works better than Adam for fine-tuning
            return optim.SGD(
                param_groups,
                lr=config["lr"],
                momentum=0.9,
                weight_decay=config.get("weight_decay", 1e-4)
            )
        else:
            raise ValueError(f"Unknown optimizer type: {config['type']}")
    
    def _create_criterion(self):
        """
        Create loss function based on configuration.
        
        Supported loss functions:
        1. Cross-Entropy (CE): Standard classification loss
           - Good baseline, works well for balanced datasets
           - Can use label smoothing to prevent overconfidence
        
        2. Focal Loss: Designed for class imbalance
           - Focuses training on hard examples
           - Good when one class dominates (e.g., more fake than real)
        
        3. Label Smoothing CE: Prevents overconfident predictions
           - Helps with generalization
           - Smooths hard labels (e.g., 0.9 instead of 1.0)
        
        Returns:
            nn.Module: Configured loss function
        """
        loss_config = self.config.get("loss", {})
        loss_type = loss_config.get("type", "ce")
        
        if loss_type == "ce":
            # Standard Cross-Entropy with optional label smoothing
            # Label smoothing prevents overconfident predictions
            return nn.CrossEntropyLoss(
                label_smoothing=loss_config.get("label_smoothing", 0.0)
            )
        elif loss_type == "focal":
            # Focal Loss for handling class imbalance
            # alpha: weight for positive class
            # gamma: focusing parameter (higher = more focus on hard examples)
            return FocalLoss(
                alpha=loss_config.get("alpha", 0.25),
                gamma=loss_config.get("gamma", 2.0)
            )
        elif loss_type == "label_smoothing":
            # Explicit label smoothing cross-entropy
            return LabelSmoothingCrossEntropy(
                smoothing=loss_config.get("smoothing", 0.1)
            )
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
    
    def _create_scheduler(self):
        """
        Create learning rate scheduler for gradual LR decay.
        
        Learning rate scheduling is crucial for good convergence:
        - Start with high LR for fast initial progress
        - Gradually decrease LR for fine-tuning
        - Prevents overshooting optimal parameters
        
        Supported schedulers:
        1. Cosine Annealing: Smooth cosine decay from max to min LR
           - Good default choice, smooth convergence
        
        2. Step LR: Multiply LR by gamma every N steps
           - More aggressive decay
        
        3. ReduceLROnPlateau: Reduce LR when metric plateaus
           - Adaptive to training progress
        
        Returns:
            torch.optim.lr_scheduler: Configured scheduler or None
        """
        scheduler_config = self.config.get("scheduler", {})
        scheduler_type = scheduler_config.get("type", "cosine")
        
        if scheduler_type == "cosine":
            # Cosine annealing: smooth decay following cosine curve
            # LR starts at max and smoothly decreases to min over T_max epochs
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config["epochs"],  # Total number of epochs
                eta_min=scheduler_config.get("min_lr", 1e-6)  # Minimum LR
            )
        elif scheduler_type == "step":
            # Step decay: multiply LR by gamma every step_size epochs
            # E.g., LR * 0.1 every 10 epochs
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=scheduler_config.get("step_size", 10),
                gamma=scheduler_config.get("gamma", 0.1)
            )
        elif scheduler_type == "plateau":
            # Reduce LR when validation loss stops improving
            # More adaptive to training dynamics
            return optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',  # Minimize the metric
                factor=0.5,  # Multiply LR by 0.5 when plateau detected
                patience=3,  # Wait 3 epochs before reducing
                verbose=True  # Print when LR is reduced
            )
        else:
            # No scheduler
            return None
    
    def train_epoch(self) -> dict:
        """
        Train the model for one complete epoch.
        
        One epoch = one complete pass through the training dataset.
        This method:
        1. Iterates through all training batches
        2. Performs forward pass (prediction)
        3. Computes loss
        4. Performs backward pass (gradient computation)
        5. Updates model parameters
        6. Tracks metrics for monitoring
        
        Mixed precision (FP16) is used for faster training:
        - Forward/backward in FP16 for speed
        - Parameters stay in FP32 for stability
        - ~2x speedup with minimal accuracy loss
        
        Returns:
            dict: Training metrics for this epoch:
                - loss: Average training loss
                - accuracy: Training accuracy
                - precision: Training precision
                - recall: Training recall
                - f1: Training F1-score
        """
        # Set model to training mode
        # This enables dropout and batch normalization updates
        self.model.train()
        
        # Initialize metrics tracking
        total_loss = 0.0
        all_preds = []  # Store all predictions for metrics
        all_labels = []  # Store all true labels for metrics
        
        # Create progress bar for visual feedback
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")
        
        # Iterate through all batches in the training set
        for batch_idx, batch in enumerate(pbar):
            # Move batch data to device (GPU or CPU)
            # batch contains: input_values (spectrograms) and labels (0=real, 1=fake)
            inputs = batch["input_values"].to(self.device)
            labels = batch["labels"].to(self.device)
            
            # Zero out gradients from previous iteration
            # PyTorch accumulates gradients, so we must clear them
            self.optimizer.zero_grad()
            
            # Forward and backward pass with mixed precision
            if self.use_amp:
                # Use automatic mixed precision (FP16) for faster training
                with autocast():
                    # Forward pass: compute predictions
                    outputs = self.model(inputs)
                    # Compute loss between predictions and true labels
                    loss = self.criterion(outputs["logits"], labels)
                
                # Backward pass: compute gradients
                # scaler handles FP16/FP32 conversion automatically
                self.scaler.scale(loss).backward()
                
                # Gradient clipping to prevent exploding gradients
                # This is important for training stability
                if self.config.get("grad_clip", 0) > 0:
                    # Unscale gradients before clipping
                    self.scaler.unscale_(self.optimizer)
                    # Clip gradient norm to max value
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config["grad_clip"]
                    )
                
                # Update model parameters
                self.scaler.step(self.optimizer)
                # Update the scale factor for next iteration
                self.scaler.update()
            else:
                # Standard FP32 training (no mixed precision)
                outputs = self.model(inputs)
                loss = self.criterion(outputs["logits"], labels)
                loss.backward()
                
                # Gradient clipping
                if self.config.get("grad_clip", 0) > 0:
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config["grad_clip"]
                    )
                
                # Update parameters
                self.optimizer.step()
            
            # Track metrics for this batch
            total_loss += loss.item()
            # Get predicted class (0 or 1) from logits
            preds = torch.argmax(outputs["logits"], dim=-1)
            
            # Store predictions and labels for epoch-level metrics
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Update progress bar with current loss and learning rate
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "lr": f"{self.optimizer.param_groups[0]['lr']:.2e}"
            })
        
        # Compute epoch-level metrics
        avg_loss = total_loss / len(self.train_loader)
        metrics = compute_metrics(
            np.array(all_labels),
            np.array(all_preds)
        )
        
        # Return all metrics for logging
        return {
            "loss": avg_loss,
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"]
        }
    
    def validate(self) -> dict:
        """
        Validate the model on the validation set.
        
        Validation is performed after each training epoch to:
        1. Monitor training progress
        2. Detect overfitting (when val loss increases while train loss decreases)
        3. Select the best model checkpoint
        4. Decide when to stop training (early stopping)
        
        Key differences from training:
        - No gradient computation (saves memory and time)
        - No parameter updates
        - Model in eval mode (disables dropout, fixes batch norm)
        - Compute additional metrics like EER for audio tasks
        
        Returns:
            dict: Validation metrics:
                - loss: Average validation loss
                - accuracy: Validation accuracy
                - precision: Validation precision
                - recall: Validation recall
                - f1: Validation F1-score
                - eer: Equal Error Rate (important for audio tasks)
        """
        # Set model to evaluation mode
        # This disables dropout and uses running stats for batch norm
        self.model.eval()
        
        # Initialize metrics tracking
        total_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []  # Store probabilities for EER calculation
        
        # Disable gradient computation for validation
        # This saves memory and speeds up computation
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating"):
                # Move data to device
                inputs = batch["input_values"].to(self.device)
                labels = batch["labels"].to(self.device)
                
                # Forward pass only (no backward pass in validation)
                outputs = self.model(inputs)
                loss = self.criterion(outputs["logits"], labels)
                
                # Track loss
                total_loss += loss.item()
                
                # Compute probabilities and predictions
                probs = torch.softmax(outputs["logits"], dim=-1)
                preds = torch.argmax(probs, dim=-1)
                
                # Store for metrics computation
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                # Store probability of fake class (index 1) for EER
                all_probs.extend(probs[:, 1].cpu().numpy())
        
        # Compute all validation metrics
        avg_loss = total_loss / len(self.val_loader)
        metrics = compute_metrics(
            np.array(all_labels),
            np.array(all_preds)
        )
        
        # Compute Equal Error Rate (EER)
        # EER is the point where False Accept Rate = False Reject Rate
        # Important metric for biometric systems and deepfake detection
        eer = compute_eer(
            np.array(all_labels),
            np.array(all_probs)
        )
        
        return {
            "loss": avg_loss,
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "eer": eer
        }
    
    def train(self):
        """
        Main training loop - orchestrates the entire training process.
        
        This method:
        1. Loops through all epochs
        2. Trains for one epoch
        3. Validates after each epoch
        4. Updates learning rate
        5. Saves checkpoints
        6. Implements early stopping
        7. Logs all metrics
        
        Training continues until:
        - Maximum epochs reached, OR
        - Early stopping triggered (validation doesn't improve for N epochs)
        
        The best model (highest validation accuracy) is automatically saved.
        """
        print(f"Starting training for {self.config['epochs']} epochs...")
        print(f"Device: {self.device}")
        print(f"Mixed Precision: {self.use_amp}")
        print(f"Batch Size: {self.config['batch_size']}")
        print(f"Learning Rate: {self.config['optimizer']['lr']}")
        print("="*60)
        
        # Main training loop
        for epoch in range(self.config["epochs"]):
            self.current_epoch = epoch
            
            # Train for one epoch
            print(f"\n{'='*60}")
            print(f"Epoch {epoch + 1}/{self.config['epochs']}")
            print(f"{'='*60}")
            train_metrics = self.train_epoch()
            
            # Validate on validation set
            val_metrics = self.validate()
            
            # Update learning rate based on scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    # ReduceLROnPlateau needs validation loss as input
                    self.scheduler.step(val_metrics["loss"])
                else:
                    # Other schedulers update automatically
                    self.scheduler.step()
            
            # Log all metrics to history for later analysis
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["train_acc"].append(train_metrics["accuracy"])
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_acc"].append(val_metrics["accuracy"])
            self.history["val_eer"].append(val_metrics["eer"])
            self.history["learning_rate"].append(
                self.optimizer.param_groups[0]["lr"]
            )
            
            # Print epoch summary
            print(f"\nTraining Results:")
            print(f"  Loss: {train_metrics['loss']:.4f}")
            print(f"  Accuracy: {train_metrics['accuracy']:.4f}")
            print(f"  Precision: {train_metrics['precision']:.4f}")
            print(f"  Recall: {train_metrics['recall']:.4f}")
            
            print(f"\nValidation Results:")
            print(f"  Loss: {val_metrics['loss']:.4f}")
            print(f"  Accuracy: {val_metrics['accuracy']:.4f}")
            print(f"  EER: {val_metrics['eer']:.2f}%")
            print(f"  Learning Rate: {self.optimizer.param_groups[0]['lr']:.2e}")
            
            # Check if this is the best model so far
            # We use validation accuracy as the primary metric
            is_best = val_metrics["accuracy"] > self.best_val_acc
            if is_best:
                # Update best metrics
                self.best_val_acc = val_metrics["accuracy"]
                self.best_val_loss = val_metrics["loss"]
                # Save best model checkpoint
                self.save_checkpoint(is_best=True)
                print(f"\n✓ New best model! Validation Accuracy: {self.best_val_acc:.4f}")
                # Reset early stopping counter
                self.patience_counter = 0
            else:
                # Model didn't improve, increment patience counter
                self.patience_counter += 1
                print(f"\nNo improvement. Patience: {self.patience_counter}/{self.config.get('patience', 10)}")
            
            # Save regular checkpoint every N epochs
            if (epoch + 1) % self.config.get("save_every", 5) == 0:
                self.save_checkpoint(is_best=False)
                print(f"✓ Checkpoint saved at epoch {epoch + 1}")
            
            # Early stopping check
            # Stop if validation hasn't improved for 'patience' epochs
            if self.patience_counter >= self.config.get("patience", 10):
                print(f"\n{'='*60}")
                print(f"Early stopping triggered after {epoch + 1} epochs")
                print(f"Best validation accuracy: {self.best_val_acc:.4f}")
                print(f"{'='*60}")
                break
        
        print("\n" + "="*60)
        print("Training completed!")
        print(f"Best Validation Accuracy: {self.best_val_acc:.4f}")
        print(f"Best Validation Loss: {self.best_val_loss:.4f}")
        print("="*60)
        
        # Save training history for later analysis and plotting
        self.save_history()
    
    def save_checkpoint(self, is_best: bool = False):
        """
        Save model checkpoint to disk.
        
        Checkpoints include:
        - Model weights (state_dict)
        - Optimizer state (for resuming training)
        - Current epoch number
        - Best metrics achieved
        - Training configuration
        
        Two types of checkpoints:
        1. best_model.pt: Best model based on validation accuracy
        2. checkpoint_epoch_N.pt: Regular checkpoints every N epochs
        
        Args:
            is_best: If True, save as best_model.pt, else save with epoch number
        """
        # Create checkpoint directory if it doesn't exist
        checkpoint_dir = Path(self.config["checkpoint_dir"])
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Create checkpoint dictionary with all important information
        checkpoint = {
            "epoch": self.current_epoch,
            "model_state_dict": self.model.state_dict(),  # Model weights
            "optimizer_state_dict": self.optimizer.state_dict(),  # Optimizer state
            "best_val_acc": self.best_val_acc,  # Best accuracy so far
            "best_val_loss": self.best_val_loss,  # Best loss so far
            "config": self.config  # Save config for reproducibility
        }
        
        # Determine save path based on checkpoint type
        if is_best:
            # Save best model with fixed name for easy loading
            path = checkpoint_dir / "best_model.pt"
        else:
            # Save regular checkpoint with epoch number
            path = checkpoint_dir / f"checkpoint_epoch_{self.current_epoch + 1}.pt"
        
        # Save checkpoint to disk
        torch.save(checkpoint, path)
    
    def save_history(self):
        """
        Save training history to JSON file.
        
        The history file contains all metrics for each epoch:
        - Training loss and accuracy
        - Validation loss, accuracy, and EER
        - Learning rate progression
        
        This data can be used to:
        - Plot training curves
        - Analyze convergence
        - Debug training issues
        - Compare different runs
        """
        history_path = Path(self.config["checkpoint_dir"]) / "training_history.json"
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"\n✓ Training history saved to: {history_path}")


def main():
    """
    Main entry point for the training script.
    
    Parses command-line arguments, loads configuration, prepares datasets,
    initializes the model, and starts training.
    
    Command-line arguments:
        --config: Path to YAML configuration file (required)
        --dataset: Dataset to use - 'asvspoof' or 'wavefake' (required)
        --data_path: Path to dataset directory (required)
        --checkpoint: Path to checkpoint for resuming training (optional)
        --device: Device to train on - 'cuda' or 'cpu' (default: 'cuda')
    
    Example usage:
        python train.py --config configs/asvspoof_config.yaml \
                        --dataset asvspoof \
                        --data_path /data/ASVspoof2019_LA \
                        --device cuda
    """
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="Train Audio Spectrogram Transformer for Deepfake Detection",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--config", 
        type=str, 
        required=True,
        help="Path to YAML configuration file with hyperparameters"
    )
    parser.add_argument(
        "--dataset", 
        type=str, 
        choices=["asvspoof", "wavefake"],
        required=True, 
        help="Dataset to use for training"
    )
    parser.add_argument(
        "--data_path", 
        type=str, 
        required=True,
        help="Path to dataset root directory"
    )
    parser.add_argument(
        "--checkpoint", 
        type=str, 
        default=None,
        help="Path to checkpoint file to resume training from"
    )
    parser.add_argument(
        "--device", 
        type=str, 
        default="cuda",
        help="Device to train on (cuda or cpu)"
    )
    
    args = parser.parse_args()
    
    # Load configuration from YAML file
    config = load_config(args.config)
    # Set checkpoint directory based on dataset
    config["checkpoint_dir"] = f"checkpoints/{args.dataset}"
    
    # Setup device (use GPU if available)
    device = args.device if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        print("⚠️  CUDA not available, falling back to CPU")
    print(f"Using device: {device}")
    
    # Create datasets based on selected dataset
    print(f"\nLoading {args.dataset} dataset...")
    if args.dataset == "asvspoof":
        # ASVspoof 2019 LA (Logical Access) dataset
        # Contains TTS and VC generated fake speech
        train_dataset = ASVspoofDataset(
            data_path=args.data_path,
            split="train",
            max_length=config["max_audio_length"]
        )
        val_dataset = ASVspoofDataset(
            data_path=args.data_path,
            split="dev",
            max_length=config["max_audio_length"]
        )
    else:  # wavefake
        # WaveFake dataset
        # Contains speech from multiple neural vocoders
        train_dataset = WaveFakeDataset(
            data_path=args.data_path,
            split="train",
            max_length=config["max_audio_length"]
        )
        val_dataset = WaveFakeDataset(
            data_path=args.data_path,
            split="val",
            max_length=config["max_audio_length"]
        )
    
    # Create data loaders for batch processing
    # pin_memory=True speeds up data transfer to GPU
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,  # Shuffle training data each epoch
        num_workers=config.get("num_workers", 4),  # Parallel data loading
        pin_memory=True  # Speed up GPU transfer
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,  # Don't shuffle validation data
        num_workers=config.get("num_workers", 4),
        pin_memory=True
    )
    
    print(f"Training samples: {len(train_dataset):,}")
    print(f"Validation samples: {len(val_dataset):,}")
    print(f"Batch size: {config['batch_size']}")
    print(f"Training batches per epoch: {len(train_loader)}")
    
    # Initialize model
    print(f"\nInitializing Audio Spectrogram Transformer...")
    model = AudioSpectrogramTransformer(
        pretrained_model=config["pretrained_model"],
        num_classes=2,  # Binary classification: real vs fake
        freeze_encoder=config.get("freeze_encoder", False),
        dropout=config.get("dropout", 0.1)
    )
    
    # Count model parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Load checkpoint if provided (for resuming training)
    if args.checkpoint:
        print(f"\nLoading checkpoint from: {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Resuming from epoch {checkpoint['epoch'] + 1}")
        print(f"Previous best validation accuracy: {checkpoint['best_val_acc']:.4f}")
    
    # Create trainer and start training
    print(f"\nInitializing trainer...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device
    )
    
    # Start the training process
    trainer.train()


if __name__ == "__main__":
    main()