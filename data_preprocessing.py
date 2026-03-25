
import os
import shutil
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
import cv2
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from pathlib import Path

class ROPDataPreprocessor:
    def __init__(self, base_path='dataset'):
        """
        Initialize ROP Data Preprocessor

        Args:
            base_path: Base directory for dataset
        """
        self.base_path = base_path
        self.train_path = os.path.join(base_path, 'train')
        self.val_path = os.path.join(base_path, 'validation')
        self.test_path = os.path.join(base_path, 'test')

    def create_directory_structure(self, class_names):
        """Create directory structure for organized dataset"""
        for split in ['train', 'validation', 'test']:
            for class_name in class_names:
                path = os.path.join(self.base_path, split, class_name)
                os.makedirs(path, exist_ok=True)
        print(f"Created directory structure in {self.base_path}")

    def preprocess_fundus_image(self, image_path, output_size=(224, 224)):
        """
        Preprocess fundus images for ROP detection

        Args:
            image_path: Path to input image
            output_size: Target size for output image

        Returns:
            Preprocessed image as numpy array
        """
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")

        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        image = self.apply_clahe(image)

        # Crop to circular region (remove black borders typical in fundus images)
        image = self.crop_circular_region(image)

        # Resize to target size
        image = cv2.resize(image, output_size, interpolation=cv2.INTER_LANCZOS4)

        # Normalize pixel values
        image = image.astype(np.float32) / 255.0

        return image

    def apply_clahe(self, image, clip_limit=2.0, tile_grid_size=(8, 8)):
        """Apply CLAHE to enhance contrast in fundus images"""
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)

        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        l = clahe.apply(l)

        # Merge channels and convert back to RGB
        lab = cv2.merge([l, a, b])
        image = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

        return image

    def crop_circular_region(self, image, margin=0.1):
        """Crop the circular region from fundus images"""
        h, w = image.shape[:2]

        # Create circular mask
        center = (w // 2, h // 2)
        radius = int(min(w, h) * (0.5 - margin))

        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, center, radius, 255, -1)

        # Find contours to get bounding box
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            x, y, w_crop, h_crop = cv2.boundingRect(contours[0])
            cropped = image[y:y+h_crop, x:x+w_crop]
            return cropped

        return image

    def augment_image(self, image, augmentation_type):
        """Apply data augmentation to images"""
        if augmentation_type == 'rotation':
            angle = np.random.uniform(-20, 20)
            center = (image.shape[1] // 2, image.shape[0] // 2)
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            image = cv2.warpAffine(image, matrix, (image.shape[1], image.shape[0]))

        elif augmentation_type == 'brightness':
            # Convert to PIL for brightness adjustment
            pil_image = Image.fromarray((image * 255).astype(np.uint8))
            enhancer = ImageEnhance.Brightness(pil_image)
            factor = np.random.uniform(0.8, 1.2)
            pil_image = enhancer.enhance(factor)
            image = np.array(pil_image) / 255.0

        elif augmentation_type == 'contrast':
            # Convert to PIL for contrast adjustment
            pil_image = Image.fromarray((image * 255).astype(np.uint8))
            enhancer = ImageEnhance.Contrast(pil_image)
            factor = np.random.uniform(0.8, 1.2)
            pil_image = enhancer.enhance(factor)
            image = np.array(pil_image) / 255.0

        elif augmentation_type == 'flip':
            if np.random.random() > 0.5:
                image = cv2.flip(image, 1)  # Horizontal flip

        return image

    def organize_dataset_from_folder(self, source_folder, class_mapping, 
                                   test_split=0.2, val_split=0.2):
        """
        Organize images from a source folder into train/val/test splits

        Args:
            source_folder: Path to folder containing all images
            class_mapping: Dictionary mapping filename patterns to class names
            test_split: Proportion of data for testing
            val_split: Proportion of remaining data for validation
        """
        # Get all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_files = []

        for ext in image_extensions:
            image_files.extend(Path(source_folder).glob(f'*{ext}'))
            image_files.extend(Path(source_folder).glob(f'*{ext.upper()}'))

        # Classify images based on filename patterns
        classified_images = {class_name: [] for class_name in class_mapping.values()}

        for img_path in image_files:
            filename = img_path.name.lower()
            classified = False

            for pattern, class_name in class_mapping.items():
                if pattern.lower() in filename:
                    classified_images[class_name].append(str(img_path))
                    classified = True
                    break

            if not classified:
                print(f"Warning: Could not classify image {img_path}")

        # Split data for each class
        for class_name, images in classified_images.items():
            if not images:
                print(f"Warning: No images found for class {class_name}")
                continue

            # First split: train+val vs test
            train_val, test = train_test_split(images, test_size=test_split, random_state=42)

            # Second split: train vs val
            train, val = train_test_split(train_val, test_size=val_split, random_state=42)

            # Copy images to respective directories
            self._copy_images_to_split(train, class_name, 'train')
            self._copy_images_to_split(val, class_name, 'validation')
            self._copy_images_to_split(test, class_name, 'test')

            print(f"Class {class_name}: {len(train)} train, {len(val)} val, {len(test)} test")

    def _copy_images_to_split(self, image_list, class_name, split):
        """Helper function to copy images to appropriate split directory"""
        dest_dir = os.path.join(self.base_path, split, class_name)

        for i, img_path in enumerate(image_list):
            # Preprocess and save image
            try:
                processed_img = self.preprocess_fundus_image(img_path)

                # Convert back to uint8 for saving
                processed_img = (processed_img * 255).astype(np.uint8)

                # Generate new filename
                base_name = Path(img_path).stem
                new_filename = f"{class_name}_{split}_{i:04d}.jpg"
                dest_path = os.path.join(dest_dir, new_filename)

                # Save image
                cv2.imwrite(dest_path, cv2.cvtColor(processed_img, cv2.COLOR_RGB2BGR))

            except Exception as e:
                print(f"Error processing {img_path}: {e}")

    def generate_dataset_statistics(self):
        """Generate statistics about the dataset"""
        stats = {}

        for split in ['train', 'validation', 'test']:
            split_path = os.path.join(self.base_path, split)
            if not os.path.exists(split_path):
                continue

            stats[split] = {}
            total_images = 0

            for class_name in os.listdir(split_path):
                class_path = os.path.join(split_path, class_name)
                if os.path.isdir(class_path):
                    count = len([f for f in os.listdir(class_path) 
                               if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
                    stats[split][class_name] = count
                    total_images += count

            stats[split]['total'] = total_images

        return stats

    def plot_dataset_distribution(self, stats):
        """Plot dataset distribution"""
        splits = ['train', 'validation', 'test']
        class_names = []

        # Get all class names
        for split in splits:
            if split in stats:
                for class_name in stats[split]:
                    if class_name != 'total' and class_name not in class_names:
                        class_names.append(class_name)

        # Prepare data for plotting
        data = []
        for split in splits:
            split_data = []
            for class_name in class_names:
                count = stats.get(split, {}).get(class_name, 0)
                split_data.append(count)
            data.append(split_data)

        # Create bar plot
        x = np.arange(len(class_names))
        width = 0.25

        fig, ax = plt.subplots(figsize=(12, 6))

        for i, (split, split_data) in enumerate(zip(splits, data)):
            ax.bar(x + i * width, split_data, width, label=split)

        ax.set_xlabel('ROP Classes')
        ax.set_ylabel('Number of Images')
        ax.set_title('Dataset Distribution Across Classes and Splits')
        ax.set_xticks(x + width)
        ax.set_xticklabels(class_names, rotation=45, ha='right')
        ax.legend()

        plt.tight_layout()
        plt.savefig('dataset_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()

        return fig

# Example usage
def main():
    # Initialize preprocessor
    preprocessor = ROPDataPreprocessor()

    # Define ROP class names (matching folder structure: Normal, Stage 1, Stage 2, Stage 3)
    class_names = ['Normal', 'Stage_1_ROP', 'Stage_2_ROP', 'Stage_3_ROP']

    # Create directory structure
    preprocessor.create_directory_structure(class_names)

    # Example class mapping for organizing dataset
    # This should be customized based on your dataset's naming convention
    class_mapping = {
        'normal': 'Normal',
        'stage_1': 'Stage_1_ROP',
        'stage_2': 'Stage_2_ROP',
        'stage_3': 'Stage_3_ROP',
        'stage1': 'Stage_1_ROP',
        'stage2': 'Stage_2_ROP',
        'stage3': 'Stage_3_ROP'
    }

    # NOTE: Replace 'path/to/your/images' with actual path to your dataset
    # preprocessor.organize_dataset_from_folder('path/to/your/images', class_mapping)

    print("Data preprocessing setup complete!")
    print("To use this preprocessor:")
    print("1. Place your ROP fundus images in a source folder")
    print("2. Update the class_mapping dictionary based on your filename patterns")
    print("3. Run organize_dataset_from_folder() with your source folder path")

    # Generate and display statistics (after organizing dataset)
    # stats = preprocessor.generate_dataset_statistics()
    # preprocessor.plot_dataset_distribution(stats)

if __name__ == "__main__":
    main()
