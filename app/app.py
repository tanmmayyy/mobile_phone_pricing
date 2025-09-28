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
    # Try multiple possible locations for the HTML file
    possible_paths = [
        'templates/index.html',
        'app/templates/index.html',
        '../app/templates/index.html',
        './templates/index.html'
    ]
    
    for path in possible_paths:
        try:
            if os.path.exists(path):
                with open(path, 'r', encoding='utf-8') as f:
                    html_content = f.read()
                print(f"✅ Found HTML file at: {path}")
                return html_content
        except Exception as e:
            continue
    
    # If HTML file not found, return the embedded HTML directly
    print("⚠️  HTML file not found, serving embedded HTML")
    return get_embedded_html()

def get_embedded_html():
    """Return the complete HTML as a string"""
    return '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Mobile Price Predictor</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }

        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: rgba(255, 255, 255, 0.95);
            border-radius: 20px;
            box-shadow: 0 20px 40px rgba(0, 0, 0, 0.1);
            overflow: hidden;
            backdrop-filter: blur(10px);
        }

        .header {
            background: linear-gradient(135deg, #2c3e50, #3498db);
            color: white;
            padding: 40px;
            text-align: center;
            position: relative;
            overflow: hidden;
        }

        .header::before {
            content: '';
            position: absolute;
            top: -50%;
            left: -50%;
            width: 200%;
            height: 200%;
            background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 70%);
            animation: rotate 20s linear infinite;
        }

        @keyframes rotate {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        .header h1 {
            font-size: 2.5rem;
            margin-bottom: 10px;
            position: relative;
            z-index: 1;
        }

        .header p {
            font-size: 1.1rem;
            opacity: 0.9;
            position: relative;
            z-index: 1;
        }

        .main-content {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 40px;
            padding: 40px;
        }

        .form-section {
            background: #f8f9fa;
            border-radius: 15px;
            padding: 30px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
        }

        .form-section h2 {
            color: #2c3e50;
            margin-bottom: 25px;
            font-size: 1.5rem;
            display: flex;
            align-items: center;
            gap: 10px;
        }

        .form-group {
            margin-bottom: 20px;
        }

        .form-group label {
            display: block;
            margin-bottom: 5px;
            color: #34495e;
            font-weight: 600;
            font-size: 0.9rem;
        }

        .form-control {
            width: 100%;
            padding: 12px 15px;
            border: 2px solid #e9ecef;
            border-radius: 10px;
            font-size: 1rem;
            transition: all 0.3s ease;
            background: white;
        }

        .form-control:focus {
            outline: none;
            border-color: #3498db;
            box-shadow: 0 0 0 3px rgba(52, 152, 219, 0.1);
            transform: translateY(-2px);
        }

        .checkbox-group {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin-top: 10px;
        }

        .checkbox-item {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 10px 15px;
            background: white;
            border-radius: 10px;
            border: 2px solid #e9ecef;
            transition: all 0.3s ease;
            cursor: pointer;
        }

        .checkbox-item:hover {
            border-color: #3498db;
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(0, 0, 0, 0.1);
        }

        .checkbox-item input[type="checkbox"] {
            width: 18px;
            height: 18px;
            accent-color: #3498db;
        }

        .predict-btn {
            width: 100%;
            padding: 15px;
            background: linear-gradient(135deg, #3498db, #2980b9);
            color: white;
            border: none;
            border-radius: 10px;
            font-size: 1.1rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
            position: relative;
            overflow: hidden;
        }

        .predict-btn:hover {
            transform: translateY(-3px);
            box-shadow: 0 10px 25px rgba(52, 152, 219, 0.4);
        }

        .predict-btn:active {
            transform: translateY(-1px);
        }

        .predict-btn:disabled {
            opacity: 0.7;
            cursor: not-allowed;
        }

        .loading {
            display: none;
            justify-content: center;
            align-items: center;
            gap: 10px;
            margin: 20px 0;
        }

        .spinner {
            width: 30px;
            height: 30px;
            border: 3px solid #f3f3f3;
            border-top: 3px solid #3498db;
            border-radius: 50%;
            animation: spin 1s linear infinite;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        .result-section {
            background: #f8f9fa;
            border-radius: 15px;
            padding: 30px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
            text-align: center;
        }

        .result-card {
            display: none;
            background: white;
            border-radius: 15px;
            padding: 30px;
            margin-top: 20px;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
            position: relative;
            overflow: hidden;
        }

        .price-badge {
            font-size: 2rem;
            font-weight: bold;
            padding: 20px;
            border-radius: 15px;
            margin: 20px 0;
            color: white;
            text-transform: uppercase;
            letter-spacing: 2px;
        }

        .price-low {
            background: linear-gradient(135deg, #27ae60, #2ecc71);
        }

        .price-medium {
            background: linear-gradient(135deg, #f39c12, #e67e22);
        }

        .price-high {
            background: linear-gradient(135deg, #e74c3c, #c0392b);
        }

        .price-very-high {
            background: linear-gradient(135deg, #8e44ad, #9b59b6);
        }

        .error-message {
            background: #ff6b6b;
            color: white;
            padding: 15px;
            border-radius: 10px;
            margin: 20px 0;
            display: none;
        }

        @media (max-width: 768px) {
            .main-content {
                grid-template-columns: 1fr;
                gap: 30px;
                padding: 20px;
            }

            .header h1 {
                font-size: 2rem;
            }

            .checkbox-group {
                grid-template-columns: 1fr;
            }

            .container {
                margin: 10px;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>📱 Mobile Price Predictor</h1>
            <p>Predict mobile phone pricing using advanced machine learning</p>
        </div>

        <div class="main-content">
            <div class="form-section">
                <h2>📊 Device Specifications</h2>
                <form id="predictionForm">
                    <div class="form-group">
                        <label for="battery_power">Battery Power (mAh)</label>
                        <input type="number" id="battery_power" name="battery_power" class="form-control" 
                               min="500" max="10000" value="2000" required>
                    </div>

                    <div class="form-group">
                        <label for="clock_speed">Clock Speed (GHz)</label>
                        <input type="number" id="clock_speed" name="clock_speed" class="form-control" 
                               min="0.1" max="4.0" step="0.1" value="2.5" required>
                    </div>

                    <div class="form-group">
                        <label for="fc">Front Camera (MP)</label>
                        <input type="number" id="fc" name="fc" class="form-control" 
                               min="0" max="50" value="8" required>
                    </div>

                    <div class="form-group">
                        <label for="int_memory">Internal Memory (GB)</label>
                        <input type="number" id="int_memory" name="int_memory" class="form-control" 
                               min="1" max="1024" value="64" required>
                    </div>

                    <div class="form-group">
                        <label for="m_dep">Mobile Depth (cm)</label>
                        <input type="number" id="m_dep" name="m_dep" class="form-control" 
                               min="0.1" max="2.0" step="0.1" value="0.8" required>
                    </div>

                    <div class="form-group">
                        <label for="mobile_wt">Mobile Weight (gm)</label>
                        <input type="number" id="mobile_wt" name="mobile_wt" class="form-control" 
                               min="50" max="300" value="150" required>
                    </div>

                    <div class="form-group">
                        <label for="n_cores">Number of Cores</label>
                        <select id="n_cores" name="n_cores" class="form-control" required>
                            <option value="1">Single Core</option>
                            <option value="2">Dual Core</option>
                            <option value="4" selected>Quad Core</option>
                            <option value="6">Hexa Core</option>
                            <option value="8">Octa Core</option>
                        </select>
                    </div>

                    <div class="form-group">
                        <label for="pc">Primary Camera (MP)</label>
                        <input type="number" id="pc" name="pc" class="form-control" 
                               min="0" max="200" value="12" required>
                    </div>

                    <div class="form-group">
                        <label for="px_height">Pixel Height</label>
                        <input type="number" id="px_height" name="px_height" class="form-control" 
                               min="500" max="3000" value="1920" required>
                    </div>

                    <div class="form-group">
                        <label for="px_width">Pixel Width</label>
                        <input type="number" id="px_width" name="px_width" class="form-control" 
                               min="500" max="3000" value="1080" required>
                    </div>

                    <div class="form-group">
                        <label for="ram">RAM (MB)</label>
                        <input type="number" id="ram" name="ram" class="form-control" 
                               min="256" max="16384" value="4096" required>
                    </div>

                    <div class="form-group">
                        <label for="sc_h">Screen Height (cm)</label>
                        <input type="number" id="sc_h" name="sc_h" class="form-control" 
                               min="5" max="20" step="0.1" value="13.5" required>
                    </div>

                    <div class="form-group">
                        <label for="sc_w">Screen Width (cm)</label>
                        <input type="number" id="sc_w" name="sc_w" class="form-control" 
                               min="3" max="12" step="0.1" value="6.8" required>
                    </div>

                    <div class="form-group">
                        <label for="talk_time">Talk Time (hours)</label>
                        <input type="number" id="talk_time" name="talk_time" class="form-control" 
                               min="1" max="25" value="12" required>
                    </div>

                    <div class="form-group">
                        <label>Features</label>
                        <div class="checkbox-group">
                            <div class="checkbox-item">
                                <input type="checkbox" id="blue" name="blue" value="1">
                                <label for="blue">📶 Bluetooth</label>
                            </div>
                            <div class="checkbox-item">
                                <input type="checkbox" id="dual_sim" name="dual_sim" value="1">
                                <label for="dual_sim">📱 Dual SIM</label>
                            </div>
                            <div class="checkbox-item">
                                <input type="checkbox" id="four_g" name="four_g" value="1" checked>
                                <label for="four_g">📡 4G</label>
                            </div>
                            <div class="checkbox-item">
                                <input type="checkbox" id="three_g" name="three_g" value="1" checked>
                                <label for="three_g">📶 3G</label>
                            </div>
                            <div class="checkbox-item">
                                <input type="checkbox" id="touch_screen" name="touch_screen" value="1" checked>
                                <label for="touch_screen">👆 Touch Screen</label>
                            </div>
                            <div class="checkbox-item">
                                <input type="checkbox" id="wifi" name="wifi" value="1" checked>
                                <label for="wifi">📶 WiFi</label>
                            </div>
                        </div>
                    </div>

                    <button type="submit" class="predict-btn" id="predictBtn">
                        🔮 Predict Price Range
                    </button>
                </form>

                <div class="loading" id="loading">
                    <div class="spinner"></div>
                    <span>Analyzing device specifications...</span>
                </div>

                <div class="error-message" id="errorMessage"></div>
            </div>

            <div class="result-section">
                <h2>🎯 Prediction Result</h2>
                <p>Submit the form to get your mobile price prediction</p>
                
                <div class="result-card" id="resultCard">
                    <h3>Predicted Price Range</h3>
                    <div class="price-badge" id="priceBadge"></div>
                    <p id="priceDescription"></p>
                    
                    <div style="margin-top: 20px; text-align: left;">
                        <h4>📋 Summary</h4>
                        <div id="deviceSummary"></div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script>
        document.getElementById('predictionForm').addEventListener('submit', async function(e) {
            e.preventDefault();
            
            const form = e.target;
            const formData = new FormData(form);
            const loading = document.getElementById('loading');
            const predictBtn = document.getElementById('predictBtn');
            const errorMessage = document.getElementById('errorMessage');
            const resultCard = document.getElementById('resultCard');
            
            // Show loading state
            loading.style.display = 'flex';
            predictBtn.disabled = true;
            errorMessage.style.display = 'none';
            resultCard.style.display = 'none';
            
            try {
                // Prepare data
                const data = {};
                for (let [key, value] of formData.entries()) {
                    data[key] = parseFloat(value) || 0;
                }
                
                // Set unchecked checkboxes to 0
                const checkboxes = ['blue', 'dual_sim', 'four_g', 'three_g', 'touch_screen', 'wifi'];
                checkboxes.forEach(checkbox => {
                    if (!data[checkbox]) {
                        data[checkbox] = 0;
                    }
                });
                
                console.log('Sending data:', data);
                
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify(data)
                });
                
                if (!response.ok) {
                    throw new Error(`HTTP error! status: ${response.status}`);
                }
                
                const result = await response.json();
                console.log('Received result:', result);
                
                if (result.error) {
                    throw new Error(result.error);
                }
                
                displayResult(result, data);
                
            } catch (error) {
                console.error('Error:', error);
                errorMessage.textContent = 'Error: ' + error.message;
                errorMessage.style.display = 'block';
            } finally {
                loading.style.display = 'none';
                predictBtn.disabled = false;
            }
        });
        
        function displayResult(result, data) {
            const resultCard = document.getElementById('resultCard');
            const priceBadge = document.getElementById('priceBadge');
            const priceDescription = document.getElementById('priceDescription');
            const deviceSummary = document.getElementById('deviceSummary');
            
            const priceRanges = {
                0: { 
                    text: 'Low Cost', 
                    class: 'price-low',
                    description: 'Budget-friendly device perfect for basic smartphone needs.'
                },
                1: { 
                    text: 'Medium Cost', 
                    class: 'price-medium',
                    description: 'Mid-range device offering good balance of features and price.'
                },
                2: { 
                    text: 'High Cost', 
                    class: 'price-high',
                    description: 'Premium device with advanced features and excellent performance.'
                },
                3: { 
                    text: 'Very High Cost', 
                    class: 'price-very-high',
                    description: 'Flagship device with cutting-edge technology and premium materials.'
                }
            };
            
            const prediction = result.prediction;
            const range = priceRanges[prediction];
            
            priceBadge.textContent = range.text;
            priceBadge.className = 'price-badge ' + range.class;
            priceDescription.textContent = range.description;
            
            // Create device summary
            const features = [];
            if (data.blue) features.push('Bluetooth');
            if (data.dual_sim) features.push('Dual SIM');
            if (data.four_g) features.push('4G');
            if (data.three_g) features.push('3G');
            if (data.touch_screen) features.push('Touch Screen');
            if (data.wifi) features.push('WiFi');
            
            deviceSummary.innerHTML = `
                <p><strong>Battery:</strong> ${data.battery_power} mAh</p>
                <p><strong>RAM:</strong> ${data.ram} MB</p>
                <p><strong>Storage:</strong> ${data.int_memory} GB</p>
                <p><strong>Camera:</strong> ${data.pc}MP primary, ${data.fc}MP front</p>
                <p><strong>Display:</strong> ${data.px_width} × ${data.px_height} pixels</p>
                <p><strong>Processor:</strong> ${data.n_cores} cores @ ${data.clock_speed} GHz</p>
                <p><strong>Features:</strong> ${features.join(', ') || 'None'}</p>
            `;
            
            resultCard.style.display = 'block';
            resultCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
    </script>
</body>
</html>'''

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