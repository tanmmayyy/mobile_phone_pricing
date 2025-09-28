# 📱 Mobile Phone Price Prediction System

A comprehensive machine learning solution that predicts mobile phone pricing categories using device specifications and features. The system achieves **96.75% accuracy** using advanced feature engineering and model optimization techniques.

## 🎯 Project Overview

This project builds an intelligent pricing prediction system that categorizes mobile phones into four price ranges:
- **0**: Low Cost
- **1**: Medium Cost  
- **2**: High Cost
- **3**: Very High Cost

## 🏗️ Project Structure

```
MOBILE_PHONE_PRICING/
├── app/
│   ├── templates/
│   │   └── index.html          # Frontend interface
│   └── app.py                  # Flask web application
├── data/
│   └── dataset.csv             # Mobile phone dataset
├── model/
│   └── best_mobile_price_model.pkl  # Trained model
├── notebook/
│   ├── eda_and_feature_engineering.ipynb
│   └── train.ipynb             # Model training notebook
└── README.md
```

## 🚀 Features

### 📊 Web Application
- **Responsive Design**: Beautiful, modern UI that works on all devices
- **Real-time Predictions**: Instant price range predictions
- **Interactive Form**: User-friendly input validation and feedback
- **Visual Results**: Color-coded prediction results with detailed summaries

### 🤖 Machine Learning Pipeline
- **Advanced Feature Engineering**: Created 4 new features to improve model performance
- **Multiple Model Testing**: Evaluated 7 different algorithms
- **Hyperparameter Tuning**: Optimized best performing model
- **High Accuracy**: Achieved 96.75% accuracy on test data

## 📋 Dataset Features

The model uses 20+ features to make predictions:

| Feature | Description | Type |
|---------|-------------|------|
| `battery_power` | Battery capacity (mAh) | Numeric |
| `blue` | Bluetooth support | Binary |
| `clock_speed` | Processor speed (GHz) | Numeric |
| `dual_sim` | Dual SIM support | Binary |
| `fc` | Front camera (MP) | Numeric |
| `four_g` | 4G support | Binary |
| `int_memory` | Internal memory (GB) | Numeric |
| `m_dep` | Mobile depth (cm) | Numeric |
| `mobile_wt` | Weight (grams) | Numeric |
| `n_cores` | Number of processor cores | Numeric |
| `pc` | Primary camera (MP) | Numeric |
| `px_height` | Pixel height | Numeric |
| `px_width` | Pixel width | Numeric |
| `ram` | RAM (MB) | Numeric |
| `sc_h` | Screen height (cm) | Numeric |
| `sc_w` | Screen width (cm) | Numeric |
| `talk_time` | Battery talk time (hours) | Numeric |
| `three_g` | 3G support | Binary |
| `touch_screen` | Touch screen support | Binary |
| `wifi` | WiFi support | Binary |

### 🔧 Engineered Features
- `screen_size`: Diagonal screen size in pixels
- `total_camera`: Combined front and rear camera MP
- `pixel_area`: Total display pixel area
- `ram_per_core`: RAM per processor core ratio

## 🎯 Model Performance

### Algorithm Comparison
| Model | Accuracy |
|-------|----------|
| **Logistic Regression** | **96.75%** ⭐ |
| XGBoost | 93.25% |
| Gradient Boosting | 90.75% |
| Random Forest | 88.00% |
| SVM | 86.50% |
| Decision Tree | 86.25% |
| KNN | 52.75% |

### Final Model Results
- **Accuracy**: 96.75%
- **Precision**: 97% (macro avg)
- **Recall**: 97% (macro avg)
- **F1-Score**: 97% (macro avg)

### Per-Class Performance
| Price Range | Precision | Recall | F1-Score | Support |
|-------------|-----------|--------|----------|---------|
| Low Cost (0) | 0.97 | 0.97 | 0.97 | 100 |
| Medium Cost (1) | 0.95 | 0.96 | 0.96 | 100 |
| High Cost (2) | 0.98 | 0.95 | 0.96 | 100 |
| Very High Cost (3) | 0.97 | 0.99 | 0.98 | 100 |

## 🛠️ Installation & Setup

### Prerequisites
```bash
Python 3.7+
pip
```

### Dependencies
```bash
pip install flask flask-cors scikit-learn pandas numpy matplotlib seaborn xgboost
```

### Quick Start
1. **Clone the repository**
   ```bash
   git clone https://github.com/tanmmayyy/mobile_phone_pricing.git
   cd mobile_phone_pricing
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the web application**
   ```bash
   cd app
   python app.py
   ```

4. **Open your browser**
   ```
   http://localhost:5000
   ```

## 💻 Usage

### Web Interface
1. Open the application in your browser
2. Fill in the mobile phone specifications:
   - Battery capacity, RAM, storage
   - Camera specifications
   - Display resolution
   - Processor details
   - Feature checkboxes (4G, WiFi, etc.)
3. Click "Predict Price Range"
4. View the predicted category with confidence score

### API Endpoints
- `GET /` - Main web interface
- `POST /predict` - Prediction API
- `GET /health` - Health check
- `GET /api/features` - Feature information
- `GET /api/sample` - Sample data

### API Example
```python
import requests

data = {
    "battery_power": 3000,
    "ram": 4096,
    "int_memory": 64,
    "pc": 12,
    "fc": 8,
    "four_g": 1,
    "three_g": 1,
    "wifi": 1,
    # ... other features
}

response = requests.post('http://localhost:5000/predict', json=data)
result = response.json()
print(f"Predicted price range: {result['price_range']}")
```

## 📈 Model Development Process

### 1. Data Exploration
- Dataset analysis and visualization
- Feature correlation analysis
- Target distribution examination

### 2. Feature Engineering
- Created 4 new derived features
- Applied StandardScaler for numerical features
- Handled categorical variables

### 3. Model Selection
- Tested 7 different algorithms
- Cross-validation for robust evaluation
- Selected Logistic Regression as best performer

### 4. Model Optimization
- Hyperparameter tuning using GridSearchCV
- Feature importance analysis
- Performance validation

## 🔍 Key Insights

1. **RAM** and **battery_power** are the strongest predictors of price range
2. **Camera specifications** significantly influence pricing in higher categories
3. **4G support** is crucial for medium to high-end phones
4. **Feature engineering** improved model accuracy by 3-5%
5. **Logistic Regression** outperformed complex ensemble methods due to linear relationships in the data

## 🚀 Future Enhancements

- [ ] Add more sophisticated feature engineering
- [ ] Implement ensemble voting classifier
- [ ] Add price prediction in actual currency values
- [ ] Include brand and model information
- [ ] Deploy to cloud platform (AWS/Heroku)
- [ ] Add A/B testing for model improvements
- [ ] Implement real-time model retraining

## 📊 Visualizations

The project includes comprehensive visualizations:
- Feature correlation heatmap
- Price range distribution
- Feature importance plots
- Confusion matrix
- Model performance comparisons

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -am 'Add new feature'`)
4. Push to branch (`git push origin feature/improvement`)
5. Create Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👨‍💻 Author

**Your Name**
- GitHub: [@tanmmayyy](https://github.com/tanmmayyy)
- LinkedIn: [@tanmmayyy]([https://linkedin.com/in/yourprofile](https://www.linkedin.com/authwall?trk=gf&trkInfo=AQGpjj8FJ7MKxAAAAZmPTRKoaz_TznK9mpfFMU8X8kw5vwvutvHQQ6pcx-RJlSVCtHKWP1P8aCbs0PvDRpiQHTjpP6rkrsspx6mGYq9MPjpyye9DPjaTVkFUOJ1YJlDCOJ02JbQ=&original_referer=&sessionRedirect=https%3A%2F%2Fwww.linkedin.com%2Fin%2Ftanmay-jain-a706a428a%2F))

## 🙏 Acknowledgments

- Dataset providers for mobile phone specifications
- Scikit-learn community for excellent ML tools
- Flask community for web framework support

---


⭐ **If you found this project helpful, please give it a star!** ⭐


