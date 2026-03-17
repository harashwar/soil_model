from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import os

app = Flask(__name__)
CORS(app)

# Load resources
MODEL_PATH = 'model.pkl'
SCALER_PATH = 'scaler.joblib'
ENCODER_PATH = 'label_encoder.joblib'

# Model loading handled below

def load_resources():
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        encoder = joblib.load(ENCODER_PATH)
        return model, scaler, encoder
    except Exception as e:
        print(f"Error loading resources: {e}")
        return None, None, None

model, scaler, encoder = load_resources()

# Fixed crops requested by user
TARGET_CROPS = ['rice', 'turmeric', 'coconut', 'cotton', 'maize']

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or scaler is None or encoder is None:
        return jsonify({"error": "Model resources not loaded"}), 500
    
    data = request.get_json()
    
    try:
        # Extract inputs with defaults
        n = float(data.get('N', 0))
        p = float(data.get('P', 0))
        k = float(data.get('K', 0))
        temp = float(data.get('temperature', 0))
        hum = float(data.get('humidity', 0))
        ph = float(data.get('ph', 6.5))
        rainfall = float(data.get('rainfall', 200))
        
        # Prepare input
        raw_input = np.array([[n, p, k, temp, hum, ph, rainfall]])
        scaled_input = scaler.transform(raw_input)
        
        # Get probabilities
        probabilities = model.predict_proba(scaled_input)[0]
        classes = encoder.classes_
        
        # Create map of crop -> probability
        all_results = {str(cls).lower(): float(prob) for cls, prob in zip(classes, probabilities)}
        
        # Filter for specifically requested crops and calculate recommendations
        suggestions = []
        for crop in TARGET_CROPS:
            actual_prob = all_results.get(crop, 0.0)
            
            suggestions.append({
                "crop": crop.capitalize(),
                "match": round(actual_prob * 100, 2),
                "recommended": bool(actual_prob > 0.1)
            })
            
        # Sort by match descending
        suggestions = sorted(suggestions, key=lambda x: x['match'], reverse=True)
        
        return jsonify({"suggestions": suggestions})
        
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)
