#!/bin/bash

# Plant Disease Detection App Startup Script
echo "🌱 Starting Plant Disease Detection App..."

# Navigate to project directory
cd "/Users/macbook/Documents/disease classes"

# Activate virtual environment
echo "📦 Activating virtual environment..."
source .venv/bin/activate

# Check if dependencies are installed
echo "🔍 Checking dependencies..."
if ! python -c "import flask, tensorflow" 2>/dev/null; then
    echo "📥 Installing dependencies..."
    pip install -r requirements.txt
fi

# Start the web server
echo "🚀 Starting web server..."
echo "📱 Access your app at: http://localhost:8082"
echo "🛑 Press Ctrl+C to stop the server"
python web_server.py