# Quick Start Guide - ROP Detection VGG19

## Installation

1. Extract the zip file
2. Navigate to the project directory
3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Dataset Setup

1. Create dataset structure:
```python
from dataset_downloader import ROPDatasetDownloader
downloader = ROPDatasetDownloader()
downloader.create_sample_dataset()
```

2. Add your ROP images to the appropriate directories:
   - datasets/sample_rop_dataset/train/[class_name]/
   - datasets/sample_rop_dataset/validation/[class_name]/
   - datasets/sample_rop_dataset/test/[class_name]/

## Training

Basic training:
```bash
python train_rop_model.py --dataset_path datasets/sample_rop_dataset --epochs 50
```

Advanced training with fine-tuning:
```bash
python train_rop_model.py --dataset_path datasets/sample_rop_dataset --epochs 50 --fine_tune --fine_tune_epochs 20
```

## Inference

Single image prediction:
```bash
python inference_demo.py --model_path results/rop_training_*/rop_detection_final.h5 --image_path path/to/image.jpg --show_probabilities
```

Batch processing:
```bash
python batch_processing.py --model_path results/rop_training_*/rop_detection_final.h5 --input_dir path/to/images/ --output_dir batch_results
```

## Class Labels

- **Normal**: No ROP signs
- **Stage_1_ROP**: Demarcation line
- **Stage_2_ROP**: Ridge formation  
- **Stage_3_ROP**: Extraretinal proliferation
- **Plus_Disease**: Arterial tortuosity and venous dilation

## Support

For issues and questions, refer to the README.md file or create an issue in the repository.
