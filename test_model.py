import tensorflow as tf
import numpy as np
import json
import os
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import random

class ModelTester:
    def __init__(self, model_path="models/best_model.h5", class_indices_path="models/class_indices.json"):
        print("Loading model...")
        self.model = tf.keras.models.load_model(model_path)
        
        with open(class_indices_path, 'r') as f:
            self.class_indices = json.load(f)
        
        self.class_names = {v: k for k, v in self.class_indices.items()}
        print(f"Model loaded with {len(self.class_names)} classes")
    
    def evaluate_on_validation_data(self):
        """Evaluate model on validation data"""
        print("\n📊 Evaluating on validation data...")
        
        # Create validation data generator
        val_datagen = ImageDataGenerator(rescale=1./255)
        
        val_generator = val_datagen.flow_from_directory(
            "data",
            target_size=(224, 224),
            batch_size=32,
            class_mode="categorical",
            classes=list(self.class_indices.keys()),
            shuffle=False  # Important for getting correct labels
        )
        
        # Evaluate
        loss, accuracy = self.model.evaluate(val_generator, verbose=1)
        print(f"Validation Loss: {loss:.4f}")
        print(f"Validation Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        return loss, accuracy
    
    def get_predictions_and_labels(self, data_dir="data", sample_size=100):
        """Get predictions and true labels for confusion matrix"""
        print(f"\n🔍 Getting predictions for {sample_size} random samples...")
        
        # Collect random samples from each class
        all_image_paths = []
        all_true_labels = []
        
        for class_name, class_idx in self.class_indices.items():
            class_dir = os.path.join(data_dir, class_name)
            if os.path.exists(class_dir):
                images = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                # Take random sample from each class
                sample_count = min(sample_size // len(self.class_indices), len(images))
                sampled_images = random.sample(images, sample_count)
                
                for img in sampled_images:
                    all_image_paths.append(os.path.join(class_dir, img))
                    all_true_labels.append(class_idx)
        
        # Get predictions
        predictions = []
        datagen = ImageDataGenerator(rescale=1./255)
        
        for img_path in all_image_paths:
            try:
                img = tf.keras.preprocessing.image.load_img(img_path, target_size=(224, 224))
                img_array = tf.keras.preprocessing.image.img_to_array(img)
                img_array = np.expand_dims(img_array, axis=0)
                img_array = datagen.standardize(img_array)
                
                pred = self.model.predict(img_array, verbose=0)
                predictions.append(np.argmax(pred))
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
        
        return np.array(all_true_labels), np.array(predictions)
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix"""
        print("\n📈 Creating confusion matrix...")
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=[self.class_names[i] for i in range(len(self.class_names))],
                    yticklabels=[self.class_names[i] for i in range(len(self.class_names))])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig('models/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return cm
    
    def classification_report_detailed(self, y_true, y_pred):
        """Generate detailed classification report"""
        print("\n📋 Classification Report:")
        
        class_names_list = [self.class_names[i] for i in range(len(self.class_names))]
        report = classification_report(y_true, y_pred, target_names=class_names_list, output_dict=True)
        
        # Print formatted report
        print(classification_report(y_true, y_pred, target_names=class_names_list))
        
        # Save detailed metrics
        with open('models/classification_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        return report
    
    def test_sample_images(self, num_samples=5):
        """Test on random sample images and show predictions"""
        print(f"\n🖼️  Testing {num_samples} random images...")
        
        # Get random images from each class
        sample_images = []
        for class_name in list(self.class_indices.keys())[:3]:  # Test first 3 classes
            class_dir = os.path.join("data", class_name)
            if os.path.exists(class_dir):
                images = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                if images:
                    sample_img = random.choice(images)
                    sample_images.append(os.path.join(class_dir, sample_img))
        
        # Make predictions
        datagen = ImageDataGenerator(rescale=1./255)
        
        for img_path in sample_images[:num_samples]:
            try:
                img = tf.keras.preprocessing.image.load_img(img_path, target_size=(224, 224))
                img_array = tf.keras.preprocessing.image.img_to_array(img)
                img_array = np.expand_dims(img_array, axis=0)
                img_array = datagen.standardize(img_array)
                
                pred = self.model.predict(img_array, verbose=0)
                predicted_class_idx = np.argmax(pred)
                confidence = pred[0][predicted_class_idx]
                
                true_class = os.path.basename(os.path.dirname(img_path))
                predicted_class = self.class_names[predicted_class_idx]
                
                print(f"\nImage: {os.path.basename(img_path)}")
                print(f"True class: {true_class}")
                print(f"Predicted: {predicted_class}")
                print(f"Confidence: {confidence:.2%}")
                print(f"Correct: {'✅' if true_class == predicted_class else '❌'}")
                
            except Exception as e:
                print(f"Error testing {img_path}: {e}")

def main():
    print("🧪 Plant Disease Model Testing Suite")
    print("=" * 50)
    
    # Initialize tester
    tester = ModelTester()
    
    # 1. Evaluate on validation data
    loss, accuracy = tester.evaluate_on_validation_data()
    
    # 2. Test sample images
    tester.test_sample_images(num_samples=10)
    
    # 3. Get detailed predictions for confusion matrix
    print("\nGenerating detailed analysis...")
    y_true, y_pred = tester.get_predictions_and_labels(sample_size=200)
    
    # 4. Show confusion matrix
    cm = tester.plot_confusion_matrix(y_true, y_pred)
    
    # 5. Classification report
    report = tester.classification_report_detailed(y_true, y_pred)
    
    # 6. Summary
    print("\n" + "=" * 50)
    print("📊 TESTING SUMMARY")
    print("=" * 50)
    print(f"Overall Accuracy: {accuracy:.2%}")
    print(f"Number of classes: {len(tester.class_names)}")
    print(f"Model file: models/best_model.h5")
    print(f"Results saved to:")
    print(f"  - Confusion matrix: models/confusion_matrix.png")
    print(f"  - Classification report: models/classification_report.json")

if __name__ == "__main__":
    main()