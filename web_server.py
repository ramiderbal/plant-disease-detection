from flask import Flask, request, jsonify, render_template_string, session, redirect, url_for
from flask_cors import CORS
import tensorflow as tf
from PIL import Image
import numpy as np
import json
import os
import io
import base64
from database import Database
from functools import wraps

app = Flask(__name__)
CORS(app)
app.secret_key = 'your-secret-key-change-this-in-production'  # Change this in production!

# Initialize database
db = Database()

class PlantDiseasePredictor:
    def __init__(self, model_path="models/best_model.h5", class_indices_path="models/class_indices.json"):
        try:
            # Load with compile=False to avoid compatibility issues
            self.model = tf.keras.models.load_model(model_path, compile=False)
            print("✅ Model loaded successfully!")
        except Exception as e1:
            print(f"❌ Failed to load {model_path}: {e1}")
            try:
                # Try the alternative model
                alt_path = "models/plant_disease_model.h5"
                self.model = tf.keras.models.load_model(alt_path, compile=False)
                print("✅ Alternative model loaded successfully!")
            except Exception as e2:
                print(f"❌ Failed to load both models: {e2}")
                raise Exception("Could not load any model file")
        
        # Load class indices
        with open(class_indices_path, 'r') as f:
            self.class_indices = json.load(f)
        
        # Create reverse mapping (index to class name)
        self.class_names = {v: k for k, v in self.class_indices.items()}
        
    def predict_disease(self, image):
        """Predict disease from PIL image"""
        # Preprocess image
        img = image.resize((224, 224))
        img = img.convert('RGB')
        img_array = tf.keras.utils.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array /= 255.0
        
        # Make prediction
        predictions = self.model.predict(img_array, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class_idx]
        
        # Get class name
        predicted_class = self.class_names[predicted_class_idx]
        
        return {
            'predicted_class': predicted_class,
            'confidence': float(confidence),
            'all_predictions': {self.class_names[i]: float(predictions[0][i]) for i in range(len(predictions[0]))}
        }

# Initialize predictor
try:
    predictor = PlantDiseasePredictor()
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    predictor = None

def login_required(f):
    """Decorator to require login for certain routes"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return jsonify({'error': 'Authentication required', 'redirect': '/login'}), 401
        return f(*args, **kwargs)
    return decorated_function

@app.route('/')
def index():
    """Serve the main web page"""
    try:
        with open('web_app.html', 'r') as f:
            return f.read()
    except FileNotFoundError:
        return """
        <h1>Error: web_app.html not found</h1>
        <p>Please make sure the web_app.html file is in the same directory as this server.</p>
        """

@app.route('/register', methods=['POST'])
def register():
    """Register a new user"""
    try:
        data = request.get_json()
        username = data.get('username', '').strip()
        email = data.get('email', '').strip()
        password = data.get('password', '')
        
        # Validate input
        if not username or not email or not password:
            return jsonify({'error': 'All fields are required'}), 400
        
        if len(username) < 3:
            return jsonify({'error': 'Username must be at least 3 characters'}), 400
        
        if len(password) < 6:
            return jsonify({'error': 'Password must be at least 6 characters'}), 400
        
        # Create user
        if db.create_user(username, email, password):
            return jsonify({'success': True, 'message': 'User registered successfully'})
        else:
            return jsonify({'error': 'Username or email already exists'}), 409
            
    except Exception as e:
        print(f"Registration error: {e}")
        return jsonify({'error': 'Registration failed'}), 500

@app.route('/login', methods=['POST'])
def login():
    """Login user"""
    try:
        data = request.get_json()
        username = data.get('username', '').strip()
        password = data.get('password', '')
        
        if not username or not password:
            return jsonify({'error': 'Username and password are required'}), 400
        
        user = db.verify_user(username, password)
        if user:
            session['user_id'] = user['id']
            session['username'] = user['username']
            return jsonify({'success': True, 'user': user})
        else:
            return jsonify({'error': 'Invalid username or password'}), 401
            
    except Exception as e:
        print(f"Login error: {e}")
        return jsonify({'error': 'Login failed'}), 500

@app.route('/logout', methods=['POST'])
def logout():
    """Logout user"""
    session.clear()
    return jsonify({'success': True, 'message': 'Logged out successfully'})

@app.route('/user/profile')
@login_required
def get_user_profile():
    """Get user profile and stats"""
    try:
        user_id = session['user_id']
        user = db.get_user_by_id(user_id)
        stats = db.get_user_stats(user_id)
        
        return jsonify({
            'user': user,
            'stats': stats
        })
    except Exception as e:
        print(f"Profile error: {e}")
        return jsonify({'error': 'Failed to load profile'}), 500

@app.route('/user/history')
@login_required
def get_user_history():
    """Get user's search history"""
    try:
        user_id = session['user_id']
        limit = request.args.get('limit', 50, type=int)
        history = db.get_user_search_history(user_id, limit)
        
        return jsonify({'history': history})
    except Exception as e:
        print(f"History error: {e}")
        return jsonify({'error': 'Failed to load history'}), 500

@app.route('/user/history/<int:history_id>', methods=['DELETE'])
@login_required
def delete_history_item(history_id):
    """Delete a specific history item"""
    try:
        user_id = session['user_id']
        if db.delete_search_history_item(user_id, history_id):
            return jsonify({'success': True, 'message': 'History item deleted'})
        else:
            return jsonify({'error': 'History item not found'}), 404
    except Exception as e:
        print(f"Delete history error: {e}")
        return jsonify({'error': 'Failed to delete history item'}), 500

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    """Handle image prediction requests"""
    try:
        # Check if model is loaded
        if predictor is None:
            return jsonify({'error': 'Model not loaded. Please check if the model files exist.'}), 500
        
        # Check if image was uploaded
        if 'image' not in request.files:
            return jsonify({'error': 'No image uploaded'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Validate file type
        if not file.content_type.startswith('image/'):
            return jsonify({'error': 'File must be an image (JPG, PNG, JPEG)'}), 400
        
        # Read and process the image
        try:
            image = Image.open(io.BytesIO(file.read()))
        except Exception as e:
            return jsonify({'error': f'Invalid image file: {str(e)}'}), 400
        
        # Make prediction
        result = predictor.predict_disease(image)
        
        # Save to user's search history
        user_id = session['user_id']
        db.save_search_result(
            user_id=user_id,
            image_name=file.filename,
            predicted_class=result['predicted_class'],
            confidence=result['confidence'],
            all_predictions=json.dumps(result['all_predictions'])
        )
        
        return jsonify(result)
        
    except Exception as e:
        print(f"Error in prediction: {e}")
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/check-auth')
def check_auth():
    """Check if user is authenticated"""
    if 'user_id' in session:
        user = db.get_user_by_id(session['user_id'])
        return jsonify({'authenticated': True, 'user': user})
    else:
        return jsonify({'authenticated': False})

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': predictor is not None,
        'available_classes': len(predictor.class_names) if predictor else 0,
        'database_connected': True
    })

@app.route('/classes')
def get_classes():
    """Get available disease classes"""
    if predictor is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    return jsonify({
        'classes': predictor.class_names,
        'total_classes': len(predictor.class_names)
    })

if __name__ == '__main__':
    print("🌱 Plant Disease Predictor Web Server with Authentication")
    print("=" * 60)
    
    # Check if required files exist
    model_exists = os.path.exists("models/best_model.h5")
    class_indices_exists = os.path.exists("models/class_indices.json")
    html_exists = os.path.exists("web_app.html")
    
    print(f"Model file: {'✅' if model_exists else '❌'}")
    print(f"Class indices: {'✅' if class_indices_exists else '❌'}")
    print(f"HTML file: {'✅' if html_exists else '❌'}")
    print(f"Database: ✅")
    print("-" * 60)
    
    if not model_exists or not class_indices_exists:
        print("⚠️  Warning: Model files missing. Please run train.py first.")
    
    if not html_exists:
        print("⚠️  Warning: web_app.html missing. Web interface may not work.")
    
    # Get local IP address for mobile access
    import socket
    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    
    print("\n🚀 Starting server with authentication...")
    print("📱 Mobile Access URLs:")
    print(f"   • Local computer: http://localhost:8082")
    print(f"   • From phone/tablet: http://{local_ip}:8082")
    print("🛑 Press Ctrl+C to stop the server")
    print("\n📋 To access from your phone:")
    print("   1. Make sure your phone is connected to the same WiFi network")
    print(f"   2. Open your phone's browser and go to: http://{local_ip}:8082")
    print("   3. You may need to allow camera access for photo capture")
    print("-" * 60)
    
    # Enable threaded mode for better mobile performance
    app.run(debug=False, host='0.0.0.0', port=8082, threaded=True)