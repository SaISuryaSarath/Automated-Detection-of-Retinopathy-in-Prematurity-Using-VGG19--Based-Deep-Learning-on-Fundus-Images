# Automated Detection of Retinopathy of Prematurity Using VGG19-Based Deep Learning

This repository contains a complete implementation of an automated ROP (Retinopathy of Prematurity) detection system using VGG19-based deep learning on fundus images.

## Overview

Retinopathy of Prematurity (ROP) is a serious eye disorder that affects premature infants and can lead to blindness if not detected and treated early. This project implements a state-of-the-art deep learning solution using VGG19 architecture to automatically detect and classify ROP stages from fundus images.

## Features

- **VGG19-based Architecture**: Utilizes pre-trained VGG19 with custom classification layers
- **Multi-class Classification**: Detects Normal, Stage 1, Stage 2, Stage 3 ROP, and Plus Disease
- **Comprehensive Preprocessing**: Advanced fundus image preprocessing with CLAHE and circular cropping
- **Data Augmentation**: Robust augmentation strategies to improve model generalization
- **Evaluation Tools**: Complete evaluation suite with metrics, confusion matrices, and ROC curves
- **Inference Engine**: Ready-to-use inference pipeline for new images
- **Dataset Management**: Tools for downloading and organizing ROP datasets

## Project Structure

```
rop-detection-vgg19/
│
├── rop_vgg19_model.py          # Main VGG19 model implementation
├── data_preprocessing.py        # Data preprocessing utilities
├── evaluation_inference.py     # Model evaluation and inference tools
├── dataset_downloader.py       # Dataset download utilities
├── train_rop_model.py          # Main training script
├── requirements.txt            # Python dependencies
├── README.md                   # This file
│
└── datasets/                   # Dataset directory (created automatically)
    └── sample_rop_dataset/     # Sample dataset structure
        ├── train/
        ├── validation/
        └── test/
```

## Installation

1. Clone this repository:
```bash
git clone https://github.com/your-username/rop-detection-vgg19.git
cd rop-detection-vgg19
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

3. Set up Kaggle API credentials (optional, for dataset download):
```bash
# Create ~/.kaggle/kaggle.json with your API credentials
{
  "username": "your-kaggle-username",
  "key": "your-kaggle-key"
}
```

## Dataset Setup

### Option 1: Use Sample Dataset Structure
```python
from dataset_downloader import ROPDatasetDownloader

downloader = ROPDatasetDownloader()
sample_dir = downloader.create_sample_dataset()
# Then manually add your ROP images to the appropriate directories
```

### Option 2: Download Public Datasets
```python
# Download from Kaggle (requires API setup)
downloader.download_kaggle_dataset('jananowakova/retinal-image-dataset-of-infants-and-rop')
```

### Dataset Organization
The dataset should be organized as follows:
```
dataset/
├── train/
│   ├── Normal/
│   ├── Stage_1_ROP/
│   ├── Stage_2_ROP/
│   ├── Stage_3_ROP/
│   └── Plus_Disease/
├── validation/
│   └── [same structure as train]
└── test/
    └── [same structure as train]
```

## Training

### Basic Training
```bash
python train_rop_model.py --dataset_path /path/to/dataset --epochs 50
```

### Advanced Training with Fine-tuning
```bash
python train_rop_model.py --dataset_path /path/to/dataset --epochs 50 --fine_tune --fine_tune_epochs 20 --learning_rate 0.001
```

### Training Parameters
- `--dataset_path`: Path to organized dataset
- `--epochs`: Number of training epochs (default: 50)
- `--batch_size`: Batch size for training (default: 32)
- `--learning_rate`: Initial learning rate (default: 0.001)
- `--fine_tune`: Enable fine-tuning of pre-trained layers
- `--fine_tune_epochs`: Number of fine-tuning epochs (default: 20)
- `--output_dir`: Output directory for results (default: 'results')

## Usage Examples

### 1. Model Training
```python
from rop_vgg19_model import ROPDetectionVGG19

# Initialize and build model
rop_detector = ROPDetectionVGG19(num_classes=5)
model = rop_detector.build_model()
rop_detector.compile_model()

# Prepare data and train
train_gen, val_gen = rop_detector.prepare_data_generators(train_dir, val_dir)
history = rop_detector.train_model(train_gen, val_gen, epochs=50)
```

### 2. Model Evaluation
```python
from evaluation_inference import ROPModelEvaluator

evaluator = ROPModelEvaluator(model, class_names)
results = evaluator.evaluate_comprehensive(test_generator)
evaluator.plot_confusion_matrix(results['confusion_matrix'])
```

### 3. Single Image Inference
```python
from evaluation_inference import ROPInferenceEngine

inference_engine = ROPInferenceEngine('trained_model.h5', class_names)
result = inference_engine.predict_single_image('fundus_image.jpg')
print(f"Predicted: {result['predicted_class']} (Confidence: {result['confidence']:.2f})")
```

### 4. Data Preprocessing
```python
from data_preprocessing import ROPDataPreprocessor

preprocessor = ROPDataPreprocessor()
processed_image = preprocessor.preprocess_fundus_image('image.jpg')
```

## Model Architecture

The model uses VGG19 as a feature extractor with custom classification layers:

1. **Base Model**: Pre-trained VGG19 (ImageNet weights, excluding top layers)
2. **Global Average Pooling**: Reduces spatial dimensions
3. **Dense Layers**: 512 → 256 units with ReLU activation
4. **Dropout Layers**: 0.5, 0.3, 0.2 for regularization
5. **Output Layer**: 5 units with softmax activation (for 5 classes)

## Performance Metrics

The model is evaluated using:
- **Accuracy**: Overall classification accuracy
- **Precision**: Per-class and weighted precision
- **Recall**: Per-class and weighted recall
- **F1-Score**: Harmonic mean of precision and recall
- **ROC Curves**: Receiver Operating Characteristic curves
- **Confusion Matrix**: Detailed classification results

## ROP Classification

The model classifies fundus images into 5 categories:

1. **Normal**: No signs of ROP
2. **Stage 1 ROP**: Demarcation line present
3. **Stage 2 ROP**: Ridge formation
4. **Stage 3 ROP**: Extraretinal fibrovascular proliferation
5. **Plus Disease**: Arterial tortuosity and venous dilation

## Dataset Sources

This implementation supports various ROP datasets:

1. **HVDROPDB**: First public ROP dataset for retinal structure segmentation
2. **FARFUM-RoP**: 1,533 ROP fundus images with expert annotations
3. **Kaggle ROP Dataset**: 6,004 retinal images from premature infants
4. **Custom datasets**: Support for any organized ROP dataset

## Clinical Significance

Early detection of ROP is crucial because:
- ROP is a leading cause of childhood blindness
- Timely intervention can prevent vision loss
- Manual screening is time-consuming and requires expertise
- Automated systems can assist in mass screening programs

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{rop_detection_vgg19,
  title={Automated Detection of Retinopathy of Prematurity Using VGG19-Based Deep Learning},
  author={Your Name},
  year={2024},
  url={https://github.com/your-username/rop-detection-vgg19}
}
```

## Acknowledgments

- VGG19 architecture by Simonyan & Zisserman
- ROP classification standards by ICROP
- Public ROP datasets by various research institutions
- TensorFlow/Keras deep learning framework

## Contact

For questions or collaboration opportunities, please contact [your-email@example.com]

## Disclaimer

This software is for research purposes only and should not be used as a substitute for professional medical diagnosis. Always consult qualified medical professionals for clinical decisions.
