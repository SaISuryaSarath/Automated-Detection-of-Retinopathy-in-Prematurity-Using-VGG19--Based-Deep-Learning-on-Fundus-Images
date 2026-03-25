#!/usr/bin/env python3
"""
ROP Detection Inference Demo
Demonstrates how to use the trained model for inference on new images
"""

import os
import sys
import argparse
from pathlib import Path

# Add project modules to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from evaluation_inference import ROPInferenceEngine

def main():
    parser = argparse.ArgumentParser(description='ROP Detection Inference Demo')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model (.h5 file)')
    parser.add_argument('--image_path', type=str, required=True,
                       help='Path to fundus image for prediction')
    parser.add_argument('--show_probabilities', action='store_true',
                       help='Show prediction probabilities for all classes')

    args = parser.parse_args()

    # Check if files exist
    if not os.path.exists(args.model_path):
        print(f"Error: Model file not found: {args.model_path}")
        return

    if not os.path.exists(args.image_path):
        print(f"Error: Image file not found: {args.image_path}")
        return

    # Define class names (matching folder structure: Normal, Stage 1, Stage 2, Stage 3)
    class_names = ['Normal', 'Stage_1_ROP', 'Stage_2_ROP', 'Stage_3_ROP']

    # Initialize inference engine
    print("Loading model...")
    inference_engine = ROPInferenceEngine(args.model_path, class_names)

    # Make prediction
    print(f"Analyzing image: {args.image_path}")
    result = inference_engine.predict_single_image(
        args.image_path, 
        return_probabilities=args.show_probabilities
    )

    # Display results
    print("\n" + "="*50)
    print("ROP DETECTION RESULTS")
    print("="*50)
    print(f"Image: {Path(args.image_path).name}")
    print(f"Predicted Class: {result['predicted_class']}")
    print(f"Confidence: {result['confidence']:.4f}")

    if 'probabilities' in result:
        print("\nClass Probabilities:")
        print("-" * 30)
        for class_name, prob in result['probabilities'].items():
            print(f"{class_name:15s}: {prob:.4f}")

    # Provide clinical interpretation
    print("\nClinical Interpretation:")
    print("-" * 30)

    predicted_class = result['predicted_class']
    confidence = result['confidence']

    if predicted_class == 'Normal':
        interpretation = "No signs of ROP detected. Continue routine monitoring."
    elif predicted_class == 'Stage_1_ROP':
        interpretation = "Early stage ROP with demarcation line. Close monitoring required."
    elif predicted_class == 'Stage_2_ROP':
        interpretation = "ROP with ridge formation. Consider intervention if progression occurs."
    elif predicted_class == 'Stage_3_ROP':
        interpretation = "Advanced ROP with proliferation. Treatment may be necessary."
    else:
        interpretation = "Classification uncertain. Manual review recommended."

    print(interpretation)

    if confidence < 0.7:
        print("\nWarning: Low confidence prediction. Manual review strongly recommended.")
    elif confidence < 0.9:
        print("\nNote: Moderate confidence. Consider expert review for confirmation.")

    print("\nDisclaimer: This is an automated analysis tool. Always consult")
    print("qualified medical professionals for clinical decisions.")

if __name__ == "__main__":
    main()
