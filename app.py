import tensorflow as tf
from PIL import Image
import numpy as np
import json
import os

class PlantDiseasePredictor:
    def __init__(self, model_path="models/plant_disease_model.h5", class_indices_path="models/class_indices.json"):
        self.model = tf.keras.models.load_model(model_path)
        
        # Load class indices
        with open(class_indices_path, 'r') as f:
            self.class_indices = json.load(f)
        
        # Create reverse mapping (index to class name)
        self.class_names = {v: k for k, v in self.class_indices.items()}
        
    def predict_disease(self, img_path):
        """Predict disease from image path"""
        # Load and preprocess image using PIL and TensorFlow
        img = Image.open(img_path)
        img = img.resize((224, 224))
        img = img.convert('RGB')
        img_array = tf.keras.utils.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array /= 255.0
        
        # Make prediction
        predictions = self.model.predict(img_array)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class_idx]
        
        # Get class name
        predicted_class = self.class_names[predicted_class_idx]
        
        return {
            'predicted_class': predicted_class,
            'confidence': float(confidence),
            'all_predictions': {self.class_names[i]: float(predictions[0][i]) for i in range(len(predictions[0]))}
        }

def main():
    # Check if model exists
    if not os.path.exists("models/plant_disease_model.h5"):
        print("❌ Model not found! Please run train.py first.")
        return
    
    # Initialize predictor
    predictor = PlantDiseasePredictor()
    
    print("🌱 Plant Disease Predictor Ready!")
    print("Available classes:")
    for idx, class_name in predictor.class_names.items():
        print(f"  {idx}: {class_name}")
    
    # Example prediction (if you want to test with an image)
    # Replace with actual image path
    test_image = input("\nEnter path to test image (or press Enter to skip): ").strip()
    
    if test_image and os.path.exists(test_image):
        try:
            result = predictor.predict_disease(test_image)
            print(f"\n🔍 Prediction Results:")
            print(f"Predicted Disease: {result['predicted_class']}")
            print(f"Confidence: {result['confidence']:.2%}")
            
            print(f"\nTop 3 predictions:")
            sorted_predictions = sorted(result['all_predictions'].items(), key=lambda x: x[1], reverse=True)
            for class_name, confidence in sorted_predictions[:3]:
                print(f"  {class_name}: {confidence:.2%}")
                
        except Exception as e:
            print(f"❌ Error making prediction: {e}")
    else:
        print("No test image provided or file doesn't exist.")

if __name__ == "__main__":
    main()
