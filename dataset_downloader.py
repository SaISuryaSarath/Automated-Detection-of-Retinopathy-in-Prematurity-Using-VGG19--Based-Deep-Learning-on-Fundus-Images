
import os
import requests
import zipfile
from pathlib import Path
import kaggle
from kaggle.api.kaggle_api_extended import KaggleApi
import gdown
import urllib.request

class ROPDatasetDownloader:
    def __init__(self, base_dir='datasets'):
        """
        Initialize ROP Dataset Downloader

        Args:
            base_dir: Base directory to store downloaded datasets
        """
        self.base_dir = base_dir
        os.makedirs(base_dir, exist_ok=True)

    def download_from_url(self, url, filename, extract=True):
        """Download dataset from direct URL"""
        filepath = os.path.join(self.base_dir, filename)

        print(f"Downloading {filename} from {url}")

        # Download file
        urllib.request.urlretrieve(url, filepath)

        if extract and filename.endswith('.zip'):
            print(f"Extracting {filename}")
            with zipfile.ZipFile(filepath, 'r') as zip_ref:
                extract_dir = os.path.join(self.base_dir, filename.replace('.zip', ''))
                os.makedirs(extract_dir, exist_ok=True)
                zip_ref.extractall(extract_dir)

        print(f"Dataset saved to: {filepath}")
        return filepath

    def download_kaggle_dataset(self, dataset_name, download_path=None):
        """
        Download dataset from Kaggle

        Args:
            dataset_name: Kaggle dataset identifier (e.g., 'username/dataset-name')
            download_path: Path to download dataset
        """
        if download_path is None:
            download_path = self.base_dir

        try:
            # Initialize Kaggle API
            api = KaggleApi()
            api.authenticate()

            print(f"Downloading Kaggle dataset: {dataset_name}")
            api.dataset_download_files(dataset_name, path=download_path, unzip=True)

            print(f"Dataset downloaded to: {download_path}")
            return True

        except Exception as e:
            print(f"Error downloading from Kaggle: {e}")
            print("Make sure you have:")
            print("1. Kaggle API credentials in ~/.kaggle/kaggle.json")
            print("2. Accepted the dataset's terms on Kaggle website")
            return False

    def download_figshare_dataset(self, dataset_id, filename):
        """Download dataset from Figshare"""
        base_url = f"https://ndownloader.figshare.com/files/{dataset_id}"

        filepath = os.path.join(self.base_dir, filename)

        print(f"Downloading from Figshare: {dataset_id}")

        response = requests.get(base_url, stream=True)
        if response.status_code == 200:
            with open(filepath, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)

            # Extract if it's a zip file
            if filename.endswith('.zip'):
                print(f"Extracting {filename}")
                with zipfile.ZipFile(filepath, 'r') as zip_ref:
                    extract_dir = os.path.join(self.base_dir, filename.replace('.zip', ''))
                    os.makedirs(extract_dir, exist_ok=True)
                    zip_ref.extractall(extract_dir)

            print(f"Dataset downloaded to: {filepath}")
            return filepath
        else:
            print(f"Failed to download dataset. Status code: {response.status_code}")
            return None

    def create_sample_dataset(self, num_samples_per_class=50):
        """Create a sample dataset structure for demonstration"""
        sample_dir = os.path.join(self.base_dir, 'sample_rop_dataset')
        class_names = ['Normal', 'Stage_1_ROP', 'Stage_2_ROP', 'Stage_3_ROP', 'Plus_Disease']

        # Create directory structure
        for split in ['train', 'validation', 'test']:
            for class_name in class_names:
                class_dir = os.path.join(sample_dir, split, class_name)
                os.makedirs(class_dir, exist_ok=True)

        print(f"Sample dataset structure created at: {sample_dir}")
        print("Note: This creates empty directories. You need to add actual ROP images.")

        # Create a readme file with instructions
        readme_content = """# ROP Dataset Structure

This directory contains the organized ROP (Retinopathy of Prematurity) dataset for training deep learning models.

## Directory Structure:
sample_rop_dataset/
    train/
        Normal/
        Stage_1_ROP/
        Stage_2_ROP/
        Stage_3_ROP/
        Plus_Disease/
    validation/
        Normal/
        Stage_1_ROP/
        Stage_2_ROP/
        Stage_3_ROP/
        Plus_Disease/
    test/
        Normal/
        Stage_1_ROP/
        Stage_2_ROP/
        Stage_3_ROP/
        Plus_Disease/

## Class Descriptions:

1. **Normal**: Fundus images without ROP
2. **Stage_1_ROP**: Early stage ROP with demarcation line
3. **Stage_2_ROP**: ROP with ridge formation
4. **Stage_3_ROP**: Advanced ROP with extraretinal fibrovascular proliferation
5. **Plus_Disease**: ROP with plus disease (arterial tortuosity and venous dilation)

## Usage:
1. Place your ROP fundus images in the appropriate class directories
2. Ensure images are in supported formats (jpg, png, bmp, tiff)
3. Use the provided preprocessing scripts to prepare data for training
4. Run the VGG19 ROP detection model for training and evaluation

## Dataset Sources:
- HVDROPDB: First public ROP dataset for retinal structure segmentation
- FARFUM-RoP: Public dataset with 1,533 ROP fundus images
- Various research datasets from published studies

## Image Requirements:
- Format: JPG, PNG, BMP, or TIFF
- Recommended size: 224x224 pixels (will be automatically resized)
- Quality: High-resolution fundus images without artifacts
"""

        readme_path = os.path.join(sample_dir, 'README.md')
        with open(readme_path, 'w') as f:
            f.write(readme_content)

        return sample_dir

def main():
    downloader = ROPDatasetDownloader()

    print("ROP Dataset Downloader")
    print("======================")

    print("Available ROP Datasets:")
    print("1. Retinal Image Dataset of Infants and ROP (Kaggle) - 6,004 images")
    print("2. HVDROPDB - First public ROP dataset for segmentation")
    print("3. FARFUM-RoP - 1,533 ROP fundus images with expert annotations")

    # Create sample dataset structure
    sample_dir = downloader.create_sample_dataset()
    print(f"Sample dataset structure created at: {sample_dir}")

if __name__ == "__main__":
    main()
