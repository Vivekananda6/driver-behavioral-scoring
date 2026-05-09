"""
Quick prediction runner script
"""
from src.models.predictor import predict_on_new_data

print("\n" + "="*80)
print("DRIVER BEHAVIORAL SCORING - MAKING PREDICTIONS")
print("="*80 + "\n")

# Make predictions
results = predict_on_new_data(
    'data/raw/sample_telematics_data.csv',
    output_path='models/reports/predictions.csv'
)

# Display results
print("\nFirst 10 Predictions:")
print("-" * 80)
print(results.head(10).to_string())

print("\n" + "="*80)
print("PREDICTION SUMMARY")
print("="*80)
print(f"Total predictions:     {len(results)}")
print(f"Mean behavioral score: {results['predicted_behavior_score'].mean():.2f}")
print(f"Std deviation:         {results['predicted_behavior_score'].std():.2f}")
print(f"Min score:             {results['predicted_behavior_score'].min():.2f}")
print(f"Max score:             {results['predicted_behavior_score'].max():.2f}")

print("\n" + "-"*80)
print("RISK DISTRIBUTION")
print("-"*80)
risk_dist = results['risk_category'].value_counts().sort_index(ascending=False)
for risk_level, count in risk_dist.items():
    percentage = (count / len(results)) * 100
    print(f"{risk_level:<15} {count:>4} samples ({percentage:>5.1f}%)")

print("\n" + "="*80)
print(f"✓ Predictions saved to: models/reports/predictions.csv")
print("="*80 + "\n")
