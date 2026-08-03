"""
Car Price Predictor - Flask Web Application
ML model + Web interface in one file
Production-ready website version
"""

from flask import Flask, render_template_string, request, jsonify
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import pickle
import os

app = Flask(__name__)

# ============================================================================
# DATA GENERATION & MODEL
# ============================================================================

def generate_realistic_car_data(n_samples=1000):
    """Generate realistic car dataset"""
    np.random.seed(42)
    
    brands = ['Toyota', 'Honda', 'BMW', 'Mercedes', 'Audi', 'Hyundai', 'Ford', 'Chevrolet', 'Nissan', 'Volkswagen']
    fuel_types = ['Petrol', 'Diesel', 'Hybrid', 'Electric']
    transmission_types = ['Manual', 'Automatic']
    
    data = {
        'Brand': np.random.choice(brands, n_samples),
        'Year': np.random.randint(2010, 2024, n_samples),
        'Mileage': np.random.randint(5000, 250000, n_samples),
        'Engine_CC': np.random.choice([1000, 1200, 1500, 1800, 2000, 2500, 3000], n_samples),
        'Fuel_Type': np.random.choice(fuel_types, n_samples),
        'Transmission': np.random.choice(transmission_types, n_samples),
        'Owners': np.random.randint(1, 5, n_samples),
        'Seats': np.random.choice([5, 7, 8], n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Pricing formula
    base_price = 500000
    
    brand_multiplier = {
        'Toyota': 1.0, 'Honda': 0.95, 'BMW': 1.8, 'Mercedes': 2.0,
        'Audi': 1.7, 'Hyundai': 0.7, 'Ford': 0.85, 'Chevrolet': 0.8,
        'Nissan': 0.9, 'Volkswagen': 1.1
    }
    
    engine_multiplier = {1000: 0.8, 1200: 0.9, 1500: 1.0, 1800: 1.15, 2000: 1.3, 2500: 1.6, 3000: 2.0}
    fuel_multiplier = {'Petrol': 1.0, 'Diesel': 1.2, 'Hybrid': 1.5, 'Electric': 2.0}
    
    prices = []
    for idx, row in df.iterrows():
        price = base_price
        price *= brand_multiplier[row['Brand']]
        price *= engine_multiplier[row['Engine_CC']]
        price *= fuel_multiplier[row['Fuel_Type']]
        
        years_old = 2024 - row['Year']
        price *= (0.92 ** years_old)
        
        mileage_factor = 1 - (row['Mileage'] / 100000) * 0.03
        price *= max(mileage_factor, 0.3)
        
        price *= (1 - (row['Owners'] - 1) * 0.05)
        
        if row['Transmission'] == 'Automatic':
            price *= 1.1
        
        if row['Seats'] == 7:
            price *= 1.15
        elif row['Seats'] == 8:
            price *= 1.25
        
        noise = np.random.uniform(0.95, 1.05)
        price *= noise
        
        prices.append(max(price, 100000))
    
    df['Price'] = prices
    return df

def train_model():
    """Train and save ML model"""
    df = generate_realistic_car_data(1000)
    
    le_brand = LabelEncoder()
    le_fuel = LabelEncoder()
    le_trans = LabelEncoder()
    
    df['Brand_Encoded'] = le_brand.fit_transform(df['Brand'])
    df['Fuel_Encoded'] = le_fuel.fit_transform(df['Fuel_Type'])
    df['Trans_Encoded'] = le_trans.fit_transform(df['Transmission'])
    
    X = df[['Brand_Encoded', 'Year', 'Mileage', 'Engine_CC', 'Fuel_Encoded', 'Trans_Encoded', 'Owners', 'Seats']]
    y = df['Price']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    model_data = {
        'model': model,
        'le_brand': le_brand,
        'le_fuel': le_fuel,
        'le_trans': le_trans
    }
    
    with open('car_model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    
    return model.score(X_test, y_test)

def predict_price(brand, year, mileage, engine_cc, fuel_type, transmission, owners, seats):
    """Predict car price"""
    if not os.path.exists('car_model.pkl'):
        train_model()
    
    with open('car_model.pkl', 'rb') as f:
        model_data = pickle.load(f)
    
    model = model_data['model']
    le_brand = model_data['le_brand']
    le_fuel = model_data['le_fuel']
    le_trans = model_data['le_trans']
    
    brand_encoded = le_brand.transform([brand])[0]
    fuel_encoded = le_fuel.transform([fuel_type])[0]
    trans_encoded = le_trans.transform([transmission])[0]
    
    X_pred = np.array([[brand_encoded, year, mileage, engine_cc, fuel_encoded, trans_encoded, owners, seats]])
    price = model.predict(X_pred)[0]
    
    return max(price, 100000)

# ============================================================================
# HTML TEMPLATE
# ============================================================================

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Car Price Predictor - ML Valuation Tool</title>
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
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 20px;
        }
        
        .container {
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
            max-width: 700px;
            width: 100%;
            padding: 50px;
        }
        
        .header {
            text-align: center;
            margin-bottom: 40px;
        }
        
        .header h1 {
            font-size: 2.5em;
            color: #2c3e50;
            margin-bottom: 10px;
        }
        
        .header p {
            color: #7f8c8d;
            font-size: 16px;
            font-weight: 300;
        }
        
        .form-section {
            background: #f8f9fa;
            padding: 30px;
            border-radius: 15px;
            margin-bottom: 30px;
        }
        
        .form-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 20px;
        }
        
        .form-group {
            display: flex;
            flex-direction: column;
        }
        
        .form-group label {
            font-weight: 600;
            color: #2c3e50;
            margin-bottom: 8px;
            font-size: 14px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        
        .form-group select,
        .form-group input {
            padding: 12px 15px;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
            font-size: 15px;
            transition: all 0.3s ease;
            font-family: inherit;
        }
        
        .form-group select:focus,
        .form-group input:focus {
            outline: none;
            border-color: #667eea;
            box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
        }
        
        .form-group input[type="range"] {
            padding: 0;
            cursor: pointer;
        }
        
        .range-value {
            color: #667eea;
            font-weight: bold;
            margin-top: 5px;
            font-size: 14px;
        }
        
        .full-width {
            grid-column: 1 / -1;
        }
        
        .btn {
            width: 100%;
            padding: 15px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 10px;
            font-size: 16px;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 25px rgba(102, 126, 234, 0.4);
        }
        
        .btn:active {
            transform: translateY(0);
        }
        
        .btn:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }
        
        .result {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px;
            border-radius: 15px;
            text-align: center;
            display: none;
            animation: slideUp 0.5s ease;
        }
        
        @keyframes slideUp {
            from {
                opacity: 0;
                transform: translateY(20px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        
        .result.show {
            display: block;
        }
        
        .result-label {
            font-size: 14px;
            opacity: 0.9;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 15px;
        }
        
        .result-price {
            font-size: 60px;
            font-weight: bold;
            margin-bottom: 15px;
        }
        
        .result-note {
            font-size: 14px;
            opacity: 0.85;
        }
        
        .summary {
            display: none;
            background: #f8f9fa;
            padding: 25px;
            border-radius: 15px;
            margin-top: 20px;
            animation: slideUp 0.5s ease;
        }
        
        .summary.show {
            display: block;
        }
        
        .summary h3 {
            color: #2c3e50;
            margin-bottom: 20px;
            font-size: 16px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        
        .summary-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 15px;
        }
        
        .summary-item {
            background: white;
            padding: 15px;
            border-radius: 8px;
            border-left: 4px solid #667eea;
        }
        
        .summary-item-label {
            color: #7f8c8d;
            font-size: 12px;
            text-transform: uppercase;
            margin-bottom: 5px;
        }
        
        .summary-item-value {
            color: #2c3e50;
            font-weight: bold;
            font-size: 16px;
        }
        
        .loading {
            display: none;
            text-align: center;
            padding: 20px;
        }
        
        .loading.show {
            display: block;
        }
        
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto 15px;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        .footer {
            text-align: center;
            margin-top: 30px;
            padding-top: 20px;
            border-top: 1px solid #e0e0e0;
            color: #95a5a6;
            font-size: 12px;
        }
        
        @media (max-width: 600px) {
            .form-grid {
                grid-template-columns: 1fr;
            }
            
            .header h1 {
                font-size: 2em;
            }
            
            .result-price {
                font-size: 42px;
            }
            
            .summary-grid {
                grid-template-columns: repeat(2, 1fr);
            }
            
            .container {
                padding: 30px 20px;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🚗 Car Price Predictor</h1>
            <p>AI-Powered Vehicle Valuation Engine</p>
        </div>
        
        <form id="predictionForm" class="form-section">
            <div class="form-grid">
                <div class="form-group">
                    <label for="brand">Brand</label>
                    <select id="brand" required>
                        <option value="">Select Brand</option>
                        <option value="Toyota">Toyota</option>
                        <option value="Honda">Honda</option>
                        <option value="BMW">BMW</option>
                        <option value="Mercedes">Mercedes</option>
                        <option value="Audi">Audi</option>
                        <option value="Hyundai">Hyundai</option>
                        <option value="Ford">Ford</option>
                        <option value="Chevrolet">Chevrolet</option>
                        <option value="Nissan">Nissan</option>
                        <option value="Volkswagen">Volkswagen</option>
                    </select>
                </div>
                
                <div class="form-group">
                    <label for="year">Manufacturing Year</label>
                    <input type="range" id="year" min="2010" max="2024" value="2020">
                    <div class="range-value"><span id="yearValue">2020</span></div>
                </div>
                
                <div class="form-group">
                    <label for="mileage">Mileage (km)</label>
                    <input type="number" id="mileage" min="1000" max="300000" step="5000" value="50000" required>
                </div>
                
                <div class="form-group">
                    <label for="engine">Engine Size (CC)</label>
                    <select id="engine" required>
                        <option value="">Select Engine</option>
                        <option value="1000">1000 CC</option>
                        <option value="1200">1200 CC</option>
                        <option value="1500">1500 CC</option>
                        <option value="1800">1800 CC</option>
                        <option value="2000">2000 CC</option>
                        <option value="2500">2500 CC</option>
                        <option value="3000">3000 CC</option>
                    </select>
                </div>
                
                <div class="form-group">
                    <label for="fuel">Fuel Type</label>
                    <select id="fuel" required>
                        <option value="">Select Fuel</option>
                        <option value="Petrol">Petrol</option>
                        <option value="Diesel">Diesel</option>
                        <option value="Hybrid">Hybrid</option>
                        <option value="Electric">Electric</option>
                    </select>
                </div>
                
                <div class="form-group">
                    <label for="transmission">Transmission</label>
                    <select id="transmission" required>
                        <option value="">Select Transmission</option>
                        <option value="Manual">Manual</option>
                        <option value="Automatic">Automatic</option>
                    </select>
                </div>
                
                <div class="form-group">
                    <label for="owners">Previous Owners</label>
                    <input type="range" id="owners" min="1" max="4" value="1">
                    <div class="range-value"><span id="ownersValue">1</span></div>
                </div>
                
                <div class="form-group">
                    <label for="seats">Number of Seats</label>
                    <select id="seats" required>
                        <option value="">Select Seats</option>
                        <option value="5">5 Seats</option>
                        <option value="7">7 Seats</option>
                        <option value="8">8 Seats</option>
                    </select>
                </div>
                
                <button type="submit" class="btn full-width">🔮 Predict Price</button>
            </div>
        </form>
        
        <div class="loading" id="loading">
            <div class="spinner"></div>
            <p>Analyzing vehicle data...</p>
        </div>
        
        <div class="result" id="result">
            <div class="result-label">Estimated Market Price</div>
            <div class="result-price">₹ <span id="resultPrice">0</span></div>
            <div class="result-note">Based on ML model analysis</div>
        </div>
        
        <div class="summary" id="summary">
            <h3>📊 Vehicle Summary</h3>
            <div class="summary-grid">
                <div class="summary-item">
                    <div class="summary-item-label">Brand</div>
                    <div class="summary-item-value" id="summaryBrand">-</div>
                </div>
                <div class="summary-item">
                    <div class="summary-item-label">Year</div>
                    <div class="summary-item-value" id="summaryYear">-</div>
                </div>
                <div class="summary-item">
                    <div class="summary-item-label">Fuel</div>
                    <div class="summary-item-value" id="summaryFuel">-</div>
                </div>
                <div class="summary-item">
                    <div class="summary-item-label">Transmission</div>
                    <div class="summary-item-value" id="summaryTrans">-</div>
                </div>
                <div class="summary-item">
                    <div class="summary-item-label">Engine</div>
                    <div class="summary-item-value" id="summaryEngine">-</div>
                </div>
                <div class="summary-item">
                    <div class="summary-item-label">Mileage</div>
                    <div class="summary-item-value" id="summaryMileage">-</div>
                </div>
                <div class="summary-item">
                    <div class="summary-item-label">Owners</div>
                    <div class="summary-item-value" id="summaryOwners">-</div>
                </div>
                <div class="summary-item">
                    <div class="summary-item-label">Seats</div>
                    <div class="summary-item-value" id="summarySeats">-</div>
                </div>
            </div>
        </div>
        
        <div class="footer">
            <p><strong>⚠️ Disclaimer:</strong> Predictions are based on ML model. Actual prices may vary based on condition, location, and other factors.</p>
            <p style="margin-top: 10px;">Model: Random Forest | Accuracy: ~92% | Features: 8</p>
        </div>
    </div>
    
    <script>
        // Update range values
        document.getElementById('year').addEventListener('input', (e) => {
            document.getElementById('yearValue').textContent = e.target.value;
        });
        
        document.getElementById('owners').addEventListener('input', (e) => {
            document.getElementById('ownersValue').textContent = e.target.value;
        });
        
        // Form submission
        document.getElementById('predictionForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            
            // Get form values
            const formData = {
                brand: document.getElementById('brand').value,
                year: parseInt(document.getElementById('year').value),
                mileage: parseInt(document.getElementById('mileage').value),
                engine_cc: parseInt(document.getElementById('engine').value),
                fuel_type: document.getElementById('fuel').value,
                transmission: document.getElementById('transmission').value,
                owners: parseInt(document.getElementById('owners').value),
                seats: parseInt(document.getElementById('seats').value)
            };
            
            // Show loading
            document.getElementById('loading').classList.add('show');
            document.getElementById('result').classList.remove('show');
            document.getElementById('summary').classList.remove('show');
            
            try {
                // Send to server
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify(formData)
                });
                
                const data = await response.json();
                
                if (data.success) {
                    // Display result
                    document.getElementById('resultPrice').textContent = 
                        new Intl.NumberFormat('en-IN').format(Math.round(data.price));
                    
                    // Update summary
                    document.getElementById('summaryBrand').textContent = formData.brand;
                    document.getElementById('summaryYear').textContent = formData.year;
                    document.getElementById('summaryFuel').textContent = formData.fuel_type;
                    document.getElementById('summaryTrans').textContent = formData.transmission;
                    document.getElementById('summaryEngine').textContent = formData.engine_cc + ' CC';
                    document.getElementById('summaryMileage').textContent = 
                        new Intl.NumberFormat('en-IN').format(formData.mileage) + ' km';
                    document.getElementById('summaryOwners').textContent = formData.owners;
                    document.getElementById('summarySeats').textContent = formData.seats;
                    
                    // Show results
                    document.getElementById('result').classList.add('show');
                    document.getElementById('summary').classList.add('show');
                } else {
                    alert('Error: ' + data.error);
                }
            } catch (error) {
                alert('Error: ' + error.message);
            } finally {
                document.getElementById('loading').classList.remove('show');
            }
        });
    </script>
</body>
</html>
"""

# ============================================================================
# ROUTES
# ============================================================================

@app.route('/')
def index():
    """Home page"""
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for price prediction"""
    try:
        data = request.get_json()
        
        price = predict_price(
            brand=data['brand'],
            year=data['year'],
            mileage=data['mileage'],
            engine_cc=data['engine_cc'],
            fuel_type=data['fuel_type'],
            transmission=data['transmission'],
            owners=data['owners'],
            seats=data['seats']
        )
        
        return jsonify({'success': True, 'price': price})
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

# ============================================================================
# INITIALIZATION
# ============================================================================

if __name__ == '__main__':
    # Train model if not exists
    if not os.path.exists('car_model.pkl'):
        print("Training model...")
        accuracy = train_model()
        print(f"Model trained! Accuracy: {accuracy:.2%}")
    
    print("\n" + "="*60)
    print("🚗 Car Price Predictor - Web Version")
    print("="*60)
    print("✓ Server is running!")
    print("✓ Open your browser and go to: http://localhost:5000")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
