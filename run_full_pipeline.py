"""
Complete end-to-end prediction pipeline
Handles data preprocessing, feature engineering, and prediction
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import logging

# Setup path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.data.preprocessing import prepare_dataset
from src.features.engineering import TelematicsFeatureEngineer
from src.models.predictor import BehaviorScorePredictor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

print("\n" + "="*80)
print("DRIVER BEHAVIORAL SCORING - FULL PREDICTION PIPELINE")
print("="*80 + "\n")

# Step 1: Load and preprocess data
print("STEP 1: Loading and preprocessing data...")
print("-" * 80)

data_path = "data/raw/sample_telematics_data.csv"
X_train, X_val, X_test, y_train, y_val, y_test = prepare_dataset(
    data_path,
    test_size=0.2,
    val_size=0.1
)

print(f"[OK] Data loaded: Train={X_train.shape}, Val={X_val.shape}, Test={X_test.shape}\n")

# Step 2: Engineer features
print("STEP 2: Engineering features...")
print("-" * 80)

# Combine all data for feature engineering
all_data = pd.concat([X_train, X_val, X_test]).reset_index(drop=True)
engineer = TelematicsFeatureEngineer(all_data)
engineered = engineer.engineer_all_features()

# Split back
train_engineered = engineered.iloc[:len(X_train)]
val_engineered = engineered.iloc[len(X_train):len(X_train)+len(X_val)]
test_engineered = engineered.iloc[len(X_train)+len(X_val):]

# Combine original + engineered
X_train_full = pd.concat([X_train.reset_index(drop=True), train_engineered.reset_index(drop=True)], axis=1)
X_test_full = pd.concat([X_test.reset_index(drop=True), test_engineered.reset_index(drop=True)], axis=1)

print(f"[OK] Features engineered: {engineered.shape[1]} features created\n")

# Step 3: Make predictions
print("STEP 3: Making predictions on TEST set...")
print("-" * 80)

predictor = BehaviorScorePredictor("./models")
predictor.load_all_models()

# Predict on test set
test_predictions = predictor.predict_batch(X_test_full, ensemble=True)

print(f"[OK] Predictions complete: {len(test_predictions)} samples\n")

# Step 4: Display results
print("="*80)
print("PREDICTION RESULTS (First 15 samples)")
print("="*80)
print(test_predictions.head(15).to_string())

print("\n" + "="*80)
print("SUMMARY STATISTICS")
print("="*80)
print(f"Total samples predicted:   {len(test_predictions)}")
print(f"Mean behavioral score:     {test_predictions['predicted_behavior_score'].mean():.2f}")
print(f"Median behavioral score:   {test_predictions['predicted_behavior_score'].median():.2f}")
print(f"Std deviation:             {test_predictions['predicted_behavior_score'].std():.2f}")
print(f"Min score:                 {test_predictions['predicted_behavior_score'].min():.2f}")
print(f"Max score:                 {test_predictions['predicted_behavior_score'].max():.2f}")

print("\n" + "-"*80)
print("RISK DISTRIBUTION")
print("-"*80)
risk_dist = test_predictions['risk_category'].value_counts().sort_index(ascending=False)
for risk_level, count in risk_dist.items():
    percentage = (count / len(test_predictions)) * 100
    bar = "█" * int(percentage / 2)
    print(f"{risk_level:<15} {count:>4} ({percentage:>5.1f}%) {bar}")

# Save predictions
output_file = "models/reports/predictions_results.csv"
test_predictions.to_csv(output_file, index=False)
print(f"\n✓ Results saved to: {output_file}")

print("\n" + "="*80)
print("✓ PREDICTION PIPELINE COMPLETE - SYSTEM IS OPERATIONAL")
print("="*80 + "\n")
