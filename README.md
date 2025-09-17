# 🌱 ivePLANT - AI-Powered Plant Disease Detection

A sophisticated web application that uses deep learning to detect and classify plant diseases from images. Built with TensorFlow/Keras and featuring a modern, responsive web interface.

## 🚀 Features

- **AI-Powered Disease Detection**: Uses a trained CNN model to identify plant diseases with high accuracy
- **Multi-Plant Support**: Currently supports Tomato, Potato, and Bell Pepper plants
- **User Authentication**: Secure login and registration system with SQLite database
- **Search History**: Track and manage your previous disease analyses
- **Responsive Design**: Works seamlessly on desktop and mobile devices
- **Real-time Analysis**: Fast image processing and prediction results

## 🎯 Supported Plants & Diseases

### Tomato
- Healthy
- Early Blight
- Late Blight
- Leaf Mold
- Septoria Leaf Spot
- Target Spot
- Tomato Mosaic Virus
- Yellow Leaf Curl Virus
- Bacterial Spot
- Spider Mites (Two-spotted)

### Potato
- Healthy
- Early Blight
- Late Blight

### Bell Pepper
- Healthy
- Bacterial Spot

## 🛠️ Tech Stack

- **Backend**: Python, Flask
- **Frontend**: HTML5, CSS3, JavaScript
- **Machine Learning**: TensorFlow/Keras
- **Database**: SQLite
- **Image Processing**: PIL, NumPy

## 📦 Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/iveplant-disease-detection.git
   cd iveplant-disease-detection
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Initialize the database**
   ```bash
   python database.py
   ```

## 🚀 Usage

### Running the Application

1. **Start the web server**
   ```bash
   python web_server.py
   ```

2. **Open your browser and navigate to**
   ```
   http://localhost:5000
   ```

### Training Your Own Model

1. **Prepare your dataset** in the `data/` directory with the following structure:
   ```
   data/
   ├── Plant_Disease_1/
   ├── Plant_Disease_2/
   └── ...
   ```

2. **Train the model**
   ```bash
   python train.py  # For full training
   # or
   python train_simple.py  # For simplified training
   ```

3. **Test the model**
   ```bash
   python test_model.py
   ```

## 📁 Project Structure

```
iveplant-disease-detection/
├── app.py                 # Main Flask application
├── web_server.py         # Web server with authentication
├── web_app.html          # Frontend interface
├── train.py              # Model training script
├── train_simple.py       # Simplified training script
├── test_model.py         # Model testing utilities
├── database.py           # Database setup and management
├── view_database.py      # Database viewing utilities
├── requirements.txt      # Python dependencies
├── models/               # Trained models and metadata
│   ├── best_model.h5
│   ├── class_indices.json
│   └── ...
├── data/                 # Training datasets
└── test/                 # Test images
```

## 🔧 API Endpoints

- `GET /` - Main application interface
- `POST /login` - User authentication
- `POST /register` - User registration
- `POST /logout` - User logout
- `POST /predict` - Image prediction
- `GET /user/history` - User search history
- `GET /user/profile` - User profile information
- `DELETE /user/history/<id>` - Delete history item

## 🎨 Features in Detail

### Authentication System
- Secure user registration and login
- Password hashing for security
- Session management
- User profile tracking

### Disease Detection
- Upload images via drag-and-drop or file selection
- Real-time image preview
- AI-powered disease classification
- Confidence scores for predictions
- Plant-specific filtering for better accuracy

### User Dashboard
- Personal search history
- Usage statistics
- Account management
- Prediction history with delete functionality

## 🔮 Future Enhancements

- [ ] Support for more plant types
- [ ] Mobile app development
- [ ] Offline mode capability
- [ ] Treatment recommendations
- [ ] Community features
- [ ] API for third-party integrations

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- PlantVillage Dataset for training data
- TensorFlow team for the excellent ML framework
- Flask community for the web framework

## 📞 Contact

Your Name - your.email@example.com

Project Link: [https://github.com/yourusername/iveplant-disease-detection](https://github.com/yourusername/iveplant-disease-detection)

---

⭐ Star this repository if you found it helpful!