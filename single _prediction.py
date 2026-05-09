from src.models.predictor import BehaviorScorePredictor
import pandas as pd

# Initialize predictor
predictor = BehaviorScorePredictor('./models')
predictor.load_all_models()

# Prepare your data (must have all 57 features or will auto-engineer from 8 base)
data = {
    'speed': 65.5,
    'acceleration': 1.2,
    'deceleration': -0.8,
    'brake_pedal': 45.0,
    'throttle_position': 60.0,
    'engine_rpm': 3200.0,
    'fuel_consumption': 8.5,
    'cornering': 0.5
}

# Create DataFrame
df = pd.DataFrame([data])

# Get prediction
result = predictor.predict_single(df)
print(f"Behavioral Score: {result['score']:.2f}")
print(f"Risk Category: {result['risk_category']}")
