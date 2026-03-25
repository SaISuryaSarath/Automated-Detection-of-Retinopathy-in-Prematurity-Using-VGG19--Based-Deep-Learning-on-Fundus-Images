import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from keras import layers, models
from keras.applications import VGG19
from keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from keras.optimizers import Adam
from keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from keras.metrics import Precision, Recall
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

class ROPDetectionVGG19:
    def __init__(self, img_size=(224, 224), num_classes=4):
        """
        Initialize ROP Detection Model using VGG19

        Args:
            img_size: Input image dimensions (default: 224x224 for VGG19)
            num_classes: Number of ROP classes (Normal, Stage 1, Stage 2, Stage 3)
        """
        self.img_size = img_size
        self.num_classes = num_classes
        self.model = None
        self.history = None
        # Mapping from folder names to class names
        self.folder_to_class = {
            'Normal': 'Normal',
            'Stage 1': 'Stage_1_ROP',
            'Stage 2': 'Stage_2_ROP',
            'Stage 3': 'Stage_3_ROP'
        }
        # Standard class names used in the model
        self.class_names = ['Normal', 'Stage_1_ROP', 'Stage_2_ROP', 'Stage_3_ROP']

    def build_model(self):
        """Build VGG19-based model for ROP detection"""
        # Load pre-trained VGG19 without top layers
        base_model = VGG19(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.img_size, 3)
        )

        # Freeze base model layers initially
        base_model.trainable = False

        # Add custom classification layers
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.5),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            layers.Dense(self.num_classes, activation='softmax')
        ])

        self.model = model
        return model

    def compile_model(self, learning_rate=0.001):
        """Compile the model with optimizer and loss function"""
        if self.model is None:
            raise ValueError("Model not built yet. Call build_model() first.")

        # Use metric classes instead of strings for better compatibility
        self.model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', Precision(name='precision'), Recall(name='recall')]
        )

    def prepare_data_generators(self, train_dir, validation_dir, batch_size=32):
        """Prepare data generators with augmentation"""
        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            zoom_range=0.2,
            shear_range=0.2,
            brightness_range=[0.8, 1.2],
            fill_mode='nearest'
        )

        # Only rescaling for validation
        val_datagen = ImageDataGenerator(rescale=1./255)

        # Get folder names (class names from directory structure)
        # Filter out any hidden files/directories
        folder_names = sorted([d for d in os.listdir(train_dir) 
                               if os.path.isdir(os.path.join(train_dir, d)) and not d.startswith('.')])
        
        if not folder_names:
            raise ValueError(f"No class directories found in {train_dir}. Please check your dataset structure.")
        
        print(f"Found class folders: {folder_names}")
        
        # Create generators with explicit class order
        # Note: flow_from_directory handles folder names with spaces correctly
        train_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=self.img_size,
            batch_size=batch_size,
            class_mode='categorical',
            classes=folder_names,
            shuffle=True
        )

        validation_generator = val_datagen.flow_from_directory(
            validation_dir,
            target_size=self.img_size,
            batch_size=batch_size,
            class_mode='categorical',
            classes=folder_names,
            shuffle=False
        )

        # Store the mapping from folder names to class indices
        self.folder_class_indices = train_generator.class_indices
        self.class_indices_to_names = {v: self.folder_to_class.get(k, k) 
                                       for k, v in self.folder_class_indices.items()}
        
        print(f"Class indices mapping: {self.folder_class_indices}")
        print(f"Class names mapping: {self.class_indices_to_names}")

        return train_generator, validation_generator

    def train_model(self, train_generator, validation_generator, epochs=50, 
                   checkpoint_path='best_rop_model.h5',
                   early_stopping_patience=10,
                   enable_early_stopping=True,
                   reduce_lr_patience=5):
        """Train the model with callbacks"""
        if self.model is None:
            raise ValueError("Model not compiled yet. Call compile_model() first.")

        # Callbacks
        callbacks = [
            ModelCheckpoint(
                checkpoint_path,
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            )
        ]

        if enable_early_stopping:
            callbacks.append(
                EarlyStopping(
                    monitor='val_loss',
                    patience=early_stopping_patience,
                    restore_best_weights=True,
                    verbose=1
                )
            )

        callbacks.append(
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=reduce_lr_patience,
                min_lr=1e-7,
                verbose=1
            )
        )

        # Train the model
        self.history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=validation_generator,
            callbacks=callbacks,
            verbose=1
        )

        return self.history

    def fine_tune_model(self, train_generator, validation_generator, 
                       fine_tune_epochs=20, fine_tune_lr=0.0001):
        """Fine-tune the pre-trained layers"""
        if self.model is None:
            raise ValueError("Model not trained yet.")

        # Unfreeze the base model for fine-tuning
        base_model = self.model.layers[0]
        base_model.trainable = True

        # Fine-tune from this layer onwards
        fine_tune_at = 15  # Fine-tune from layer 15 onwards

        # Freeze all the layers before fine_tune_at
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False

        # Recompile with lower learning rate
        self.model.compile(
            optimizer=Adam(learning_rate=fine_tune_lr),
            loss='categorical_crossentropy',
            metrics=['accuracy', Precision(name='precision'), Recall(name='recall')]
        )

        # Continue training
        fine_tune_history = self.model.fit(
            train_generator,
            epochs=fine_tune_epochs,
            validation_data=validation_generator,
            verbose=1
        )

        return fine_tune_history

    def evaluate_model(self, test_generator, class_names=None):
        """Evaluate the model and generate reports"""
        if self.model is None:
            raise ValueError("Model not trained yet.")

        # Use standard class names if not provided
        if class_names is None:
            class_names = self.class_names

        # Predictions
        predictions = self.model.predict(test_generator)
        predicted_classes = np.argmax(predictions, axis=1)

        # True labels
        true_classes = test_generator.classes

        # Classification report
        report = classification_report(
            true_classes, 
            predicted_classes, 
            target_names=class_names,
            output_dict=True
        )

        # Confusion matrix
        cm = confusion_matrix(true_classes, predicted_classes)

        return report, cm, predictions

    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            raise ValueError("No training history available.")

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Accuracy
        axes[0,0].plot(self.history.history['accuracy'], label='Training')
        axes[0,0].plot(self.history.history['val_accuracy'], label='Validation')
        axes[0,0].set_title('Model Accuracy')
        axes[0,0].set_xlabel('Epoch')
        axes[0,0].set_ylabel('Accuracy')
        axes[0,0].legend()

        # Loss
        axes[0,1].plot(self.history.history['loss'], label='Training')
        axes[0,1].plot(self.history.history['val_loss'], label='Validation')
        axes[0,1].set_title('Model Loss')
        axes[0,1].set_xlabel('Epoch')
        axes[0,1].set_ylabel('Loss')
        axes[0,1].legend()

        # Precision
        axes[1,0].plot(self.history.history['precision'], label='Training')
        axes[1,0].plot(self.history.history['val_precision'], label='Validation')
        axes[1,0].set_title('Model Precision')
        axes[1,0].set_xlabel('Epoch')
        axes[1,0].set_ylabel('Precision')
        axes[1,0].legend()

        # Recall
        axes[1,1].plot(self.history.history['recall'], label='Training')
        axes[1,1].plot(self.history.history['val_recall'], label='Validation')
        axes[1,1].set_title('Model Recall')
        axes[1,1].set_xlabel('Epoch')
        axes[1,1].set_ylabel('Recall')
        axes[1,1].legend()

        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_confusion_matrix(self, cm, class_names):
        """Plot confusion matrix"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names
        )
        plt.title('Confusion Matrix - ROP Detection')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()

    def predict_single_image(self, image_path, class_names):
        """Predict ROP stage for a single image"""
        if self.model is None:
            raise ValueError("Model not trained yet.")

        # Load and preprocess image
        img = load_img(image_path, target_size=self.img_size)
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0

        # Predict
        predictions = self.model.predict(img_array)
        predicted_class = np.argmax(predictions[0])
        confidence = np.max(predictions[0])

        return class_names[predicted_class], confidence, predictions[0]

    def save_model(self, filepath):
        """Save the trained model"""
        if self.model is None:
            raise ValueError("No model to save.")
        self.model.save(filepath)

    def load_model(self, filepath):
        """Load a trained model"""
        self.model = keras.models.load_model(filepath)

# Example usage and training pipeline
def main():
    # Initialize model (4 classes: Normal, Stage 1, Stage 2, Stage 3)
    rop_detector = ROPDetectionVGG19(num_classes=4)

    # Build and compile model
    model = rop_detector.build_model()
    rop_detector.compile_model(learning_rate=0.001)

    # Print model summary
    print("Model Architecture:")
    model.summary()

    # Define class names (matching folder structure: Normal, Stage 1, Stage 2, Stage 3)
    class_names = ['Normal', 'Stage_1_ROP', 'Stage_2_ROP', 'Stage_3_ROP']

    # NOTE: Replace these paths with your actual dataset paths
    train_dir = 'dataset/train'
    validation_dir = 'dataset/validation'
    test_dir = 'dataset/test'

    # Prepare data generators (uncomment when you have the dataset)
    # train_gen, val_gen = rop_detector.prepare_data_generators(train_dir, validation_dir)

    # Train the model (uncomment when you have the dataset)
    # history = rop_detector.train_model(train_gen, val_gen, epochs=50)

    # Fine-tune the model (uncomment when you have the dataset)
    # fine_tune_history = rop_detector.fine_tune_model(train_gen, val_gen)

    # Evaluate the model (uncomment when you have the dataset)
    # test_gen = rop_detector.prepare_data_generators(test_dir, test_dir)[1]
    # report, cm, predictions = rop_detector.evaluate_model(test_gen, class_names)

    # Plot results (uncomment when you have the dataset)
    # rop_detector.plot_training_history()
    # rop_detector.plot_confusion_matrix(cm, class_names)

    # Save the model (uncomment when you have the dataset)
    # rop_detector.save_model('rop_detection_vgg19_final.h5')

    print("ROP Detection Model Setup Complete!")
    print("Please add your dataset in the following structure:")
    print("dataset/")
    print("├── train/")
    print("│   ├── Normal/")
    print("│   ├── Stage 1/")
    print("│   ├── Stage 2/")
    print("│   └── Stage 3/")
    print("├── validation/")
    print("│   ├── Normal/")
    print("│   ├── Stage 1/")
    print("│   ├── Stage 2/")
    print("│   └── Stage 3/")
    print("└── test/")
    print("    ├── Normal/")
    print("    ├── Stage 1/")
    print("    ├── Stage 2/")
    print("    └── Stage 3/")

if __name__ == "__main__":
    main()
