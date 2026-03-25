#!/usr/bin/env python3
"""
Batch ROP Detection Processing
Process multiple images and generate a report
"""

import os
import sys
import argparse
import pandas as pd
from pathlib import Path
import json
from datetime import datetime

# Add project modules to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from evaluation_inference import ROPInferenceEngine

def process_batch(model_path, input_dir, output_dir, class_names):
    """Process all images in a directory"""

    # Initialize inference engine
    print("Loading model...")
    inference_engine = ROPInferenceEngine(model_path, class_names)

    # Find all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_files = []

    for ext in image_extensions:
        image_files.extend(Path(input_dir).glob(f'*{ext}'))
        image_files.extend(Path(input_dir).glob(f'*{ext.upper()}'))

    if not image_files:
        print(f"No image files found in {input_dir}")
        return

    print(f"Found {len(image_files)} images to process")

    # Process images
    results = []

    for i, image_path in enumerate(image_files, 1):
        print(f"Processing {i}/{len(image_files)}: {image_path.name}")

        try:
            result = inference_engine.predict_single_image(
                str(image_path), 
                return_probabilities=True
            )

            # Add image info
            result['image_name'] = image_path.name
            result['image_path'] = str(image_path)
            result['processing_timestamp'] = datetime.now().isoformat()

            results.append(result)

        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            results.append({
                'image_name': image_path.name,
                'image_path': str(image_path),
                'error': str(e),
                'processing_timestamp': datetime.now().isoformat()
            })

    # Save results
    os.makedirs(output_dir, exist_ok=True)

    # Save as JSON
    json_path = os.path.join(output_dir, 'batch_results.json')
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)

    # Create CSV report
    csv_data = []
    for result in results:
        if 'error' not in result:
            row = {
                'Image_Name': result['image_name'],
                'Predicted_Class': result['predicted_class'],
                'Confidence': result['confidence']
            }

            # Add probabilities
            if 'probabilities' in result:
                for class_name, prob in result['probabilities'].items():
                    row[f'{class_name}_Probability'] = prob

            csv_data.append(row)

    if csv_data:
        df = pd.DataFrame(csv_data)
        csv_path = os.path.join(output_dir, 'batch_results.csv')
        df.to_csv(csv_path, index=False)

        # Generate summary statistics
        summary = {
            'total_images_processed': len(csv_data),
            'class_distribution': df['Predicted_Class'].value_counts().to_dict(),
            'average_confidence': float(df['Confidence'].mean()),
            'low_confidence_count': int((df['Confidence'] < 0.7).sum()),
            'processing_timestamp': datetime.now().isoformat()
        }

        summary_path = os.path.join(output_dir, 'batch_summary.json')
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"\nBatch processing completed!")
        print(f"Results saved to: {output_dir}")
        print(f"Processed {len(csv_data)} images successfully")
        print(f"Average confidence: {summary['average_confidence']:.3f}")
        print(f"Low confidence predictions: {summary['low_confidence_count']}")

def main():
    parser = argparse.ArgumentParser(description='Batch ROP Detection Processing')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model (.h5 file)')
    parser.add_argument('--input_dir', type=str, required=True,
                       help='Directory containing images to process')
    parser.add_argument('--output_dir', type=str, default='batch_results',
                       help='Output directory for results')

    args = parser.parse_args()

    # Check if files exist
    if not os.path.exists(args.model_path):
        print(f"Error: Model file not found: {args.model_path}")
        return

    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory not found: {args.input_dir}")
        return

    # Define class names (matching folder structure: Normal, Stage 1, Stage 2, Stage 3)
    class_names = ['Normal', 'Stage_1_ROP', 'Stage_2_ROP', 'Stage_3_ROP']

    # Process batch
    process_batch(args.model_path, args.input_dir, args.output_dir, class_names)

if __name__ == "__main__":
    main()
