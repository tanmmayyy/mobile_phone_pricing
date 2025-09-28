# Complete Flask Application for Mobile Price Prediction
# File: app.py

from flask import Flask, request, jsonify, render_template_string
import pickle
import numpy as np
import pandas as pd
import os
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Load the trained model
MODEL_PATH = 'model/best_mobile_price_model.pkl'

def load_model():
    """Load the trained model"""
    try:
        if os.path.exists(MODEL_PATH):
            with open(MODEL_PATH, 'rb') as f:
                model = pickle.load(f)
            return model
        else:
            print(f"Model file not found at {MODEL_PATH}")
            return None
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

# Load model at startup
model = load_model()

def create_dummy_model():
    """Create a dummy model for demonstration purposes"""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    
    # Create synthetic data similar to your dataset
    np.random.seed(42)
    n_samples = 1000
    
    # Generate synthetic features
    data = {
        'battery_power': np.random.randint(500, 2000, n_samples),
        'blue': np.random.randint(0, 2, n_samples),
        'clock_speed': np.random.uniform(0.5, 3.0, n_samples),
        'dual_sim': np.random.randint(0, 2, n_samples),
        'fc': np.random.randint(0, 20, n_samples),
        'four_g': np.random.randint(0, 2, n_samples),
        'int_memory': np.random.randint(2, 64, n_samples),
        'm_dep': np.random.uniform(0.1, 1.0, n_samples),
        'mobile_wt': np.random.randint(80, 200, n_samples),
        'n_cores': np.random.choice([1, 2, 4, 6, 8], n_samples),
        'pc': np.random.randint(0, 20, n_samples),
        'px_height': np.random.randint(0, 1960, n_samples),
        'px_width': np.random.randint(500, 1800, n_samples),
        'ram': np.random.randint(256, 3998, n_samples),
        'sc_h': np.random.randint(5, 19, n_samples),
        'sc_w': np.random.randint(0, 18, n_samples),
        'talk_time': np.random.randint(2, 20, n_samples),
        'three_g': np.random.randint(0, 2, n_samples),
        'touch_screen': np.random.randint(0, 2, n_samples),
        'wifi': np.random.randint(0, 2, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Create target based on some logic (this is just for demo)
    # Higher specs generally mean higher price
    price_score = (
        df['battery_power'] / 500 +
        df['ram'] / 1000 +
        df['int_memory'] / 16 +
        df['pc'] / 5 +
        df['px_height'] / 500 +
        df['px_width'] / 500 +
        df['n_cores'] / 2 +
        df['four_g'] * 0.5 +
        df['three_g'] * 0.3 +
        df['wifi'] * 0.2
    )
    
    # Convert to price ranges
    price_range = pd.cut(price_score, bins=4, labels=[0, 1, 2, 3]).astype(int)
    
    X = df
    y = price_range
    
    # Train model
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    
    # Save model
    os.makedirs('model', exist_ok=True)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(rf_model, f)
    
    return rf_model

# If model doesn't exist, create a dummy one
if model is None:
    print("Creating dummy model for demonstration...")
    model = create_dummy_model()

# Feature names (should match your dataset)
FEATURE_NAMES = [
    'battery_power', 'blue', 'clock_speed', 'dual_sim', 'fc', 'four_g',
    'int_memory', 'm_dep', 'mobile_wt', 'n_cores', 'pc', 'px_height',
    'px_width', 'ram', 'sc_h', 'sc_w', 'talk_time', 'three_g',
    'touch_screen', 'wifi'
]

@app.route('/')
def index():
    """Serve the main HTML page"""
    try:
        with open('templates/index.html', 'r', encoding='utf-8') as f:
            html_content = f.read()
        return html_content
    except FileNotFoundError:
        # Fallback HTML if file not found
        return '''
        <!DOCTYPE html>
        <html>
        <head>
            <title>Mobile Price Predictor</title>
        </head>
        <body>
            <h1>Mobile Price Predictor</h1>
            <p>Please place your index.html file in templates/ directory</p>
            <p>API endpoint is available at /predict</p>
        </body>
        </html>
        '''

@app.route('/predict', methods=['POST'])
def predict():
    """Predict mobile phone price range"""
    try:
        # Check if model is loaded
        if model is None:
            return jsonify({'error': 'Model not loaded. Please check if the model file exists.'}), 500
        
        # Get JSON data from request
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Validate and extract features
        features = []
        missing_features = []
        
        for feature_name in FEATURE_NAMES:
            if feature_name in data:
                features.append(float(data[feature_name]))
            else:
                missing_features.append(feature_name)
                features.append(0.0)  # Default value for missing features
        
        if missing_features:
            print(f"Warning: Missing features {missing_features}, using default values")
        
        # Convert to numpy array and reshape for prediction
        features_array = np.array(features).reshape(1, -1)
        
        # Make prediction
        prediction = model.predict(features_array)[0]
        
        # Get prediction probabilities if available
        try:
            probabilities = model.predict_proba(features_array)[0]
            confidence = float(max(probabilities))
        except:
            confidence = 0.8  # Default confidence if not available
        
        # Prepare response
        price_ranges = {
            0: 'Low Cost',
            1: 'Medium Cost', 
            2: 'High Cost',
            3: 'Very High Cost'
        }
        
        result = {
            'prediction': int(prediction),
            'price_range': price_ranges.get(int(prediction), 'Unknown'),
            'confidence': confidence,
            'features_used': dict(zip(FEATURE_NAMES, features))
        }
        
        return jsonify(result)
        
    except Exception as e:
        print(f"Error in prediction: {e}")
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'features': FEATURE_NAMES
    })

@app.route('/api/features', methods=['GET'])
def get_features():
    """Get list of required features"""
    feature_info = {
        'battery_power': {'type': 'numeric', 'min': 500, 'max': 10000, 'unit': 'mAh'},
        'blue': {'type': 'binary', 'description': 'Has Bluetooth (0/1)'},
        'clock_speed': {'type': 'numeric', 'min': 0.1, 'max': 4.0, 'unit': 'GHz'},
        'dual_sim': {'type': 'binary', 'description': 'Has dual SIM (0/1)'},
        'fc': {'type': 'numeric', 'min': 0, 'max': 50, 'unit': 'MP'},
        'four_g': {'type': 'binary', 'description': 'Has 4G (0/1)'},
        'int_memory': {'type': 'numeric', 'min': 1, 'max': 1024, 'unit': 'GB'},
        'm_dep': {'type': 'numeric', 'min': 0.1, 'max': 2.0, 'unit': 'cm'},
        'mobile_wt': {'type': 'numeric', 'min': 50, 'max': 300, 'unit': 'gm'},
        'n_cores': {'type': 'numeric', 'min': 1, 'max': 8, 'unit': 'cores'},
        'pc': {'type': 'numeric', 'min': 0, 'max': 200, 'unit': 'MP'},
        'px_height': {'type': 'numeric', 'min': 500, 'max': 3000, 'unit': 'pixels'},
        'px_width': {'type': 'numeric', 'min': 500, 'max': 3000, 'unit': 'pixels'},
        'ram': {'type': 'numeric', 'min': 256, 'max': 16384, 'unit': 'MB'},
        'sc_h': {'type': 'numeric', 'min': 5, 'max': 20, 'unit': 'cm'},
        'sc_w': {'type': 'numeric', 'min': 3, 'max': 12, 'unit': 'cm'},
        'talk_time': {'type': 'numeric', 'min': 1, 'max': 25, 'unit': 'hours'},
        'three_g': {'type': 'binary', 'description': 'Has 3G (0/1)'},
        'touch_screen': {'type': 'binary', 'description': 'Has touch screen (0/1)'},
        'wifi': {'type': 'binary', 'description': 'Has WiFi (0/1)'}
    }
    
    return jsonify({
        'features': feature_info,
        'total_features': len(FEATURE_NAMES),
        'price_ranges': {
            0: 'Low Cost',
            1: 'Medium Cost',
            2: 'High Cost', 
            3: 'Very High Cost'
        }
    })

@app.route('/api/sample', methods=['GET'])
def get_sample_data():
    """Get sample data for testing"""
    samples = [
        {
            'name': 'Budget Phone',
            'data': {
                'battery_power': 1500,
                'blue': 1,
                'clock_speed': 1.2,
                'dual_sim': 1,
                'fc': 2,
                'four_g': 0,
                'int_memory': 8,
                'm_dep': 0.8,
                'mobile_wt': 140,
                'n_cores': 2,
                'pc': 5,
                'px_height': 854,
                'px_width': 480,
                'ram': 1024,
                'sc_h': 12,
                'sc_w': 6,
                'talk_time': 8,
                'three_g': 1,
                'touch_screen': 1,
                'wifi': 1
            }
        },
        {
            'name': 'Mid-range Phone',
            'data': {
                'battery_power': 3000,
                'blue': 1,
                'clock_speed': 2.5,
                'dual_sim': 1,
                'fc': 8,
                'four_g': 1,
                'int_memory': 64,
                'm_dep': 0.8,
                'mobile_wt': 160,
                'n_cores': 4,
                'pc': 12,
                'px_height': 1920,
                'px_width': 1080,
                'ram': 4096,
                'sc_h': 14,
                'sc_w': 7,
                'talk_time': 12,
                'three_g': 1,
                'touch_screen': 1,
                'wifi': 1
            }
        },
        {
            'name': 'Premium Phone',
            'data': {
                'battery_power': 4000,
                'blue': 1,
                'clock_speed': 3.2,
                'dual_sim': 1,
                'fc': 32,
                'four_g': 1,
                'int_memory': 256,
                'm_dep': 0.7,
                'mobile_wt': 180,
                'n_cores': 8,
                'pc': 64,
                'px_height': 2400,
                'px_width': 1080,
                'ram': 8192,
                'sc_h': 15,
                'sc_w': 7.5,
                'talk_time': 18,
                'three_g': 1,
                'touch_screen': 1,
                'wifi': 1
            }
        }
    ]
    
    return jsonify({'samples': samples})

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(405)
def method_not_allowed(error):
    return jsonify({'error': 'Method not allowed'}), 405

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Print startup information
    print("=" * 60)
    print("🚀 Mobile Price Predictor API Starting...")
    print("=" * 60)
    print(f"📊 Model loaded: {'✅ Yes' if model else '❌ No'}")
    print(f"🔧 Features required: {len(FEATURE_NAMES)}")
    print(f"📱 Available endpoints:")
    print(f"   • GET  / - Main application")
    print(f"   • POST /predict - Make predictions")
    print(f"   • GET  /health - Health check")
    print(f"   • GET  /api/features - Feature information")
    print(f"   • GET  /api/sample - Sample data")
    print("=" * 60)
    
    # Run the app
    app.run(debug=True, host='0.0.0.0', port=5000)