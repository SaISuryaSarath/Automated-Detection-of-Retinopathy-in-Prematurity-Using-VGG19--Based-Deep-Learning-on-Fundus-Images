
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
from keras.preprocessing.image import load_img, img_to_array
import cv2
import os

class ROPModelEvaluator:
    def __init__(self, model, class_names):
        """
        Initialize ROP Model Evaluator

        Args:
            model: Trained Keras model
            class_names: List of class names
        """
        self.model = model
        self.class_names = class_names
        self.num_classes = len(class_names)

    def evaluate_comprehensive(self, test_generator):
        """Comprehensive evaluation of the model"""
        # Get predictions
        predictions = self.model.predict(test_generator)
        predicted_classes = np.argmax(predictions, axis=1)
        true_classes = test_generator.classes

        # Calculate metrics
        accuracy = accuracy_score(true_classes, predicted_classes)
        precision = precision_score(true_classes, predicted_classes, 
                                  average='weighted', zero_division=0)
        recall = recall_score(true_classes, predicted_classes, 
                            average='weighted', zero_division=0)
        f1 = f1_score(true_classes, predicted_classes, 
                     average='weighted', zero_division=0)

        # Detailed classification report
        report = classification_report(
            true_classes, predicted_classes, 
            target_names=self.class_names,
            output_dict=True
        )

        # Confusion matrix
        cm = confusion_matrix(true_classes, predicted_classes)

        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'classification_report': report,
            'confusion_matrix': cm,
            'predictions': predictions,
            'predicted_classes': predicted_classes,
            'true_classes': true_classes
        }

        return results

    def plot_confusion_matrix(self, cm, normalize=False):
        """Plot confusion matrix"""
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            title = 'Normalized Confusion Matrix'
        else:
            title = 'Confusion Matrix'

        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='.2f' if normalize else 'd',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Count' if not normalize else 'Proportion'}
        )
        plt.title(title)
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        filename = 'confusion_matrix_normalized.png' if normalize else 'confusion_matrix.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_roc_curves(self, true_classes, predictions):
        """Plot ROC curves for each class"""
        # Convert to binary format for multi-class ROC
        from sklearn.preprocessing import label_binarize

        y_test_bin = label_binarize(true_classes, classes=range(self.num_classes))

        plt.figure(figsize=(12, 8))

        for i in range(self.num_classes):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], predictions[:, i])
            roc_auc = auc(fpr, tpr)

            plt.plot(fpr, tpr, 
                    label=f'{self.class_names[i]} (AUC = {roc_auc:.2f})')

        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves - ROP Detection')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_precision_recall_curves(self, true_classes, predictions):
        """Plot Precision-Recall curves for each class"""
        from sklearn.preprocessing import label_binarize

        y_test_bin = label_binarize(true_classes, classes=range(self.num_classes))

        plt.figure(figsize=(12, 8))

        for i in range(self.num_classes):
            precision, recall, _ = precision_recall_curve(y_test_bin[:, i], predictions[:, i])
            avg_precision = average_precision_score(y_test_bin[:, i], predictions[:, i])

            plt.plot(recall, precision, 
                    label=f'{self.class_names[i]} (AP = {avg_precision:.2f})')

        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curves - ROP Detection')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('precision_recall_curves.png', dpi=300, bbox_inches='tight')
        plt.show()

    def analyze_misclassifications(self, test_generator, predictions, 
                                 predicted_classes, true_classes, num_examples=5):
        """Analyze and visualize misclassified examples"""
        # Find misclassified samples
        misclassified_indices = np.where(predicted_classes != true_classes)[0]

        if len(misclassified_indices) == 0:
            print("No misclassifications found!")
            return

        # Sample some misclassified examples
        sample_indices = np.random.choice(
            misclassified_indices, 
            min(num_examples, len(misclassified_indices)), 
            replace=False
        )

        fig, axes = plt.subplots(1, len(sample_indices), figsize=(4*len(sample_indices), 4))
        if len(sample_indices) == 1:
            axes = [axes]

        for idx, sample_idx in enumerate(sample_indices):
            # Get image
            batch_idx = sample_idx // test_generator.batch_size
            img_idx = sample_idx % test_generator.batch_size

            # Get the image (this is a simplified approach)
            # In practice, you might need to reconstruct the image path
            true_label = self.class_names[true_classes[sample_idx]]
            pred_label = self.class_names[predicted_classes[sample_idx]]
            confidence = predictions[sample_idx][predicted_classes[sample_idx]]

            # Create a placeholder image for visualization
            # In a real implementation, you would load the actual image
            placeholder_img = np.random.rand(224, 224, 3)

            axes[idx].imshow(placeholder_img)
            axes[idx].set_title(f'True: {true_label}\nPred: {pred_label}\nConf: {confidence:.2f}')
            axes[idx].axis('off')

        plt.tight_layout()
        plt.savefig('misclassified_examples.png', dpi=300, bbox_inches='tight')
        plt.show()

        return sample_indices

    def generate_detailed_report(self, results):
        """Generate detailed evaluation report"""
        report_text = f"""
        ROP Detection Model - Evaluation Report
        =====================================

        Overall Performance:
        - Accuracy: {results['accuracy']:.4f}
        - Precision: {results['precision']:.4f}
        - Recall: {results['recall']:.4f}
        - F1-Score: {results['f1_score']:.4f}

        Per-Class Performance:
        """

        for class_name in self.class_names:
            if class_name in results['classification_report']:
                class_report = results['classification_report'][class_name]
                report_text += f"""
        {class_name}:
        - Precision: {class_report['precision']:.4f}
        - Recall: {class_report['recall']:.4f}
        - F1-Score: {class_report['f1-score']:.4f}
        - Support: {class_report['support']}
                """

        return report_text

    def save_predictions_to_csv(self, test_generator, predictions, 
                              predicted_classes, true_classes, filepath):
        """Save predictions to CSV file"""
        # Create results dataframe
        results_df = pd.DataFrame({
            'image_path': test_generator.filenames,
            'true_class': [self.class_names[i] for i in true_classes],
            'predicted_class': [self.class_names[i] for i in predicted_classes],
            'correct': predicted_classes == true_classes
        })

        # Add prediction probabilities
        for i, class_name in enumerate(self.class_names):
            results_df[f'{class_name}_probability'] = predictions[:, i]

        # Add confidence (max probability)
        results_df['confidence'] = np.max(predictions, axis=1)

        # Save to CSV
        results_df.to_csv(filepath, index=False)
        print(f"Predictions saved to {filepath}")

        return results_df

class ROPInferenceEngine:
    def __init__(self, model_path, class_names, img_size=(224, 224)):
        """
        Initialize ROP Inference Engine

        Args:
            model_path: Path to trained model
            class_names: List of class names
            img_size: Input image size
        """
        from tensorflow import keras
        self.model = keras.models.load_model(model_path)
        self.class_names = class_names
        self.img_size = img_size

    def preprocess_single_image(self, image_path):
        """Preprocess a single image for inference"""
        # Load image
        img = load_img(image_path, target_size=self.img_size)
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0

        return img_array

    def predict_single_image(self, image_path, return_probabilities=False):
        """Predict ROP stage for a single image"""
        # Preprocess image
        img_array = self.preprocess_single_image(image_path)

        # Make prediction
        predictions = self.model.predict(img_array, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = np.max(predictions[0])

        result = {
            'predicted_class': self.class_names[predicted_class_idx],
            'confidence': float(confidence),
            'class_index': int(predicted_class_idx)
        }

        if return_probabilities:
            result['probabilities'] = {
                self.class_names[i]: float(predictions[0][i]) 
                for i in range(len(self.class_names))
            }

        return result

    def batch_predict(self, image_paths):
        """Predict ROP stages for multiple images"""
        results = []

        for image_path in image_paths:
            try:
                result = self.predict_single_image(image_path, return_probabilities=True)
                result['image_path'] = image_path
                results.append(result)
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                results.append({
                    'image_path': image_path,
                    'error': str(e)
                })

        return results

# Example usage
def main():
    print("ROP Model Evaluation and Inference utilities created!")
    print("Example usage:")
    print("1. evaluator = ROPModelEvaluator(model, class_names)")
    print("2. results = evaluator.evaluate_comprehensive(test_generator)")
    print("3. inference_engine = ROPInferenceEngine('model.h5', class_names)")
    print("4. result = inference_engine.predict_single_image('image.jpg')")

if __name__ == "__main__":
    main()
