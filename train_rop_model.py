#!/usr/bin/env python3
"""
Main training script for ROP Detection using VGG19
"""

import os
import sys
import argparse
import json
from datetime import datetime

# Add current directory to path to import rop_vgg19_model
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rop_vgg19_model import ROPDetectionVGG19

def parse_arguments():
    parser = argparse.ArgumentParser(description='ROP Detection Training Pipeline')

    parser.add_argument('--dataset_path', type=str, default='dataset',
                       help='Path to the organized dataset directory (default: dataset)')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Initial learning rate')
    parser.add_argument('--fine_tune', action='store_true',
                       help='Enable fine-tuning of pre-trained layers')
    parser.add_argument('--fine_tune_epochs', type=int, default=20,
                       help='Number of fine-tuning epochs')
    parser.add_argument('--output_dir', type=str, default='results',
                       help='Output directory for results')
    parser.add_argument('--early_stopping_patience', type=int, default=10,
                       help='Number of epochs with no val loss improvement before stopping')
    parser.add_argument('--disable_early_stopping', action='store_true',
                       help='Disable early stopping and always run full epochs')

    return parser.parse_args()

def setup_output_directory(output_dir):
    """Create output directory with timestamp"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f'rop_training_{timestamp}')
    os.makedirs(output_path, exist_ok=True)
    return output_path

def save_training_config(args, output_path, class_names):
    """Save training configuration to JSON file"""
    config = {
        'dataset_path': args.dataset_path,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'fine_tune': args.fine_tune,
        'fine_tune_epochs': args.fine_tune_epochs,
        'early_stopping_patience': args.early_stopping_patience,
        'early_stopping_enabled': not args.disable_early_stopping,
        'class_names': class_names,
        'num_classes': len(class_names)
    }
    
    config_path = os.path.join(output_path, 'training_config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=4)
    print(f"Training configuration saved to: {config_path}")

def main():
    args = parse_arguments()

    # Setup output directory
    output_path = setup_output_directory(args.output_dir)
    print(f"Results will be saved to: {output_path}")

    # Define class names (matching folder structure: Normal, Stage 1, Stage 2, Stage 3)
    # The model will map folder names to these standard class names
    class_names = ['Normal', 'Stage_1_ROP', 'Stage_2_ROP', 'Stage_3_ROP']

    # Define dataset paths
    train_dir = os.path.join(args.dataset_path, 'train')
    validation_dir = os.path.join(args.dataset_path, 'validation')
    test_dir = os.path.join(args.dataset_path, 'test')

    # Check if dataset directories exist
    if not os.path.exists(train_dir):
        print(f"Error: Training directory not found: {train_dir}")
        print("Please ensure your dataset is organized in the following structure:")
        print("dataset/")
        print("  train/")
        print("    Normal/")
        print("    Stage 1/")
        print("    Stage 2/")
        print("    Stage 3/")
        print("  validation/")
        print("  test/")
        return

    if not os.path.exists(validation_dir):
        print(f"Error: Validation directory not found: {validation_dir}")
        return

    # Save training configuration
    save_training_config(args, output_path, class_names)

    print("\n" + "="*60)
    print("ROP Detection Training Pipeline")
    print("="*60)
    print(f"Dataset path: {args.dataset_path}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Fine-tuning: {args.fine_tune}")
    print(f"Early stopping enabled: {not args.disable_early_stopping} (patience={args.early_stopping_patience})")
    print(f"Classes: {class_names}")
    print("="*60 + "\n")

    # Initialize model
    print("Initializing ROP Detection Model...")
    rop_detector = ROPDetectionVGG19(num_classes=4)
    
    # Build and compile model
    print("Building model architecture...")
    model = rop_detector.build_model()
    rop_detector.compile_model(learning_rate=args.learning_rate)
    
    # Print model summary
    print("\nModel Architecture:")
    model.summary()
    
    # Prepare data generators
    print("\nPreparing data generators...")
    try:
        train_generator, validation_generator = rop_detector.prepare_data_generators(
            train_dir, 
            validation_dir, 
            batch_size=args.batch_size
        )
        print(f"Found {train_generator.samples} training samples")
        print(f"Found {validation_generator.samples} validation samples")
        print(f"Classes: {list(train_generator.class_indices.keys())}")
    except Exception as e:
        print(f"Error preparing data generators: {e}")
        print("\nPlease check:")
        print("1. Dataset folders exist and contain images")
        print("2. Folder names match: Normal, Stage 1, Stage 2, Stage 3")
        print("3. Images are in valid formats (jpg, png, etc.)")
        return

    # Define checkpoint path
    checkpoint_path = os.path.join(output_path, 'best_rop_model.h5')
    
    # Train the model
    print("\n" + "="*60)
    print("Starting Training...")
    print("="*60 + "\n")
    
    try:
        history = rop_detector.train_model(
            train_generator, 
            validation_generator, 
            epochs=args.epochs,
            checkpoint_path=checkpoint_path,
            early_stopping_patience=args.early_stopping_patience,
            enable_early_stopping=not args.disable_early_stopping
        )
        print("\nTraining completed successfully!")
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()
        return

    # Fine-tuning if requested
    if args.fine_tune:
        print("\n" + "="*60)
        print("Starting Fine-tuning...")
        print("="*60 + "\n")
        try:
            fine_tune_history = rop_detector.fine_tune_model(
                train_generator, 
                validation_generator,
                fine_tune_epochs=args.fine_tune_epochs
            )
            print("\nFine-tuning completed successfully!")
        except Exception as e:
            print(f"Error during fine-tuning: {e}")
            import traceback
            traceback.print_exc()

    # Save final model
    final_model_path = os.path.join(output_path, 'rop_detection_vgg19_final.h5')
    print(f"\nSaving final model to: {final_model_path}")
    rop_detector.save_model(final_model_path)

    # Plot training history
    print("\nGenerating training plots...")
    try:
        history_plot_path = os.path.join(output_path, 'training_history.png')
        rop_detector.plot_training_history()
        print(f"Training history plot saved")
    except Exception as e:
        print(f"Warning: Could not generate training plots: {e}")

    print("\n" + "="*60)
    print("Training Pipeline Completed!")
    print("="*60)
    print(f"Results saved to: {output_path}")
    print(f"Best model: {checkpoint_path}")
    print(f"Final model: {final_model_path}")

if __name__ == "__main__":
    main()
