#!/usr/bin/env python3
"""Train all 5 models with fixed NaN handling"""

import sys
sys.path.insert(0, '.')

from src.models.train import FullPipeline

print('='*70)
print('TRAINING ALL 5 MODELS (Fixed NaN Handling)')
print('='*70)

pipeline = FullPipeline(data_path='data/raw/sample_telematics_data.csv')
results = pipeline.run()

print('\n' + '='*70)
print('TRAINING COMPLETE - MODEL COMPARISON')
print('='*70)

if 'training_results' in results:
    successful_models = []
    failed_models = []
    
    for model_name, metrics in results['training_results'].items():
        if metrics['status'] == 'success':
            successful_models.append((model_name, metrics['val_r2']))
            print(f"✓ {model_name.upper():20} -> Train R²: {metrics['train_r2']:.4f}, Val R²: {metrics['val_r2']:.4f}")
        else:
            failed_models.append((model_name, metrics['error']))
            print(f"✗ {model_name.upper():20} -> FAILED: {metrics['error']}")
    
    print('\n' + '='*70)
    print('SUMMARY')
    print('='*70)
    print(f"Total Models: {len(results['training_results'])}")
    print(f"Successful: {len(successful_models)}")
    print(f"Failed: {len(failed_models)}")
    
    if successful_models:
        best_model = max(successful_models, key=lambda x: x[1])
        print(f"\nBEST MODEL: {best_model[0].upper()} with Val R² = {best_model[1]:.4f}")
    
    print("\nAll models saved to ./models/ directory")
