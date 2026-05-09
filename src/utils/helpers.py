"""
Utility functions for the project
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
import json
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataValidator:
    """Validate telematics data quality"""

    @staticmethod
    def validate_value_ranges(data: pd.DataFrame) -> Dict[str, bool]:
        """Validate that values are in expected ranges"""
        checks = {}
        
        # Speed should be 0-200 km/h
        if "speed" in data.columns:
            checks["speed_range"] = data["speed"].between(0, 200).all()
        
        # Acceleration/deceleration typically -10 to 10
        if "acceleration" in data.columns:
            checks["acceleration_range"] = data["acceleration"].between(-10, 10).all()
        
        if "deceleration" in data.columns:
            checks["deceleration_range"] = data["deceleration"].between(-10, 10).all()
        
        # RPM 0-7000
        if "engine_rpm" in data.columns:
            checks["rpm_range"] = data["engine_rpm"].between(0, 7000).all()
        
        # Fuel consumption > 0
        if "fuel_consumption" in data.columns:
            checks["fuel_positive"] = (data["fuel_consumption"] > 0).all()
        
        # Pedal positions 0-1
        if "brake_pedal" in data.columns:
            checks["brake_range"] = data["brake_pedal"].between(0, 1).all()
        
        if "throttle_position" in data.columns:
            checks["throttle_range"] = data["throttle_position"].between(0, 1).all()
        
        return checks

    @staticmethod
    def validate_temporal_continuity(data: pd.DataFrame, 
                                    timestamp_col: str = "timestamp") -> Dict:
        """Check temporal data continuity"""
        if timestamp_col not in data.columns:
            return {"error": "Timestamp column not found"}
        
        data[timestamp_col] = pd.to_datetime(data[timestamp_col])
        data = data.sort_values(timestamp_col)
        
        time_diffs = data[timestamp_col].diff().dt.total_seconds()
        
        return {
            "total_records": len(data),
            "time_span_seconds": (data[timestamp_col].max() - data[timestamp_col].min()).total_seconds(),
            "median_interval": float(time_diffs.median()),
            "gaps_detected": (time_diffs > time_diffs.median() * 2).sum(),
            "duplicates": data.duplicated(subset=[timestamp_col]).sum()
        }


class ConfigManager:
    """Manage configuration files"""

    @staticmethod
    def load_config(config_path: str) -> Dict:
        """Load configuration from JSON file"""
        config_path = Path(config_path)
        
        if not config_path.exists():
            logger.warning(f"Config file not found: {config_path}")
            return {}
        
        try:
            with open(config_path, "r") as f:
                config = json.load(f)
            logger.info(f"Loaded config from {config_path}")
            return config
        except Exception as e:
            logger.error(f"Error loading config: {e}")
            return {}

    @staticmethod
    def save_config(config: Dict, output_path: str) -> None:
        """Save configuration to JSON file"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            with open(output_path, "w") as f:
                json.dump(config, f, indent=4, default=str)
            logger.info(f"Saved config to {output_path}")
        except Exception as e:
            logger.error(f"Error saving config: {e}")


class MetricsFormatter:
    """Format and display metrics nicely"""

    @staticmethod
    def format_metrics_table(metrics: Dict[str, float]) -> str:
        """Format metrics as table"""
        table = "Metric\t\t\tValue\n"
        table += "-" * 40 + "\n"
        
        for metric_name, value in metrics.items():
            if isinstance(value, float):
                table += f"{metric_name:<20}\t{value:>10.4f}\n"
            else:
                table += f"{metric_name:<20}\t{value}\n"
        
        return table

    @staticmethod
    def format_model_comparison(results: Dict) -> str:
        """Format model comparison"""
        comparison = f"{'Model Name':<20} {'R²':<12} {'RMSE':<12} {'MAE':<12}\n"
        comparison += "-" * 60 + "\n"
        
        for model_name, result in results.items():
            metrics = result.get("metrics", {})
            r2 = metrics.get("r2", 0)
            rmse = metrics.get("rmse", 0)
            mae = metrics.get("mae", 0)
            
            comparison += f"{model_name:<20} {r2:<12.4f} {rmse:<12.4f} {mae:<12.4f}\n"
        
        return comparison


class BatchProcessor:
    """Process data in batches"""

    @staticmethod
    def split_into_batches(data: pd.DataFrame, batch_size: int = 1000) -> List[pd.DataFrame]:
        """Split data into batches"""
        batches = []
        
        for i in range(0, len(data), batch_size):
            batch = data.iloc[i:i + batch_size]
            batches.append(batch)
        
        return batches

    @staticmethod
    def process_batches(predictor, data: pd.DataFrame, 
                       batch_size: int = 1000) -> pd.DataFrame:
        """Process data in batches for memory efficiency"""
        batches = BatchProcessor.split_into_batches(data, batch_size)
        
        all_predictions = []
        
        for i, batch in enumerate(batches):
            logger.info(f"Processing batch {i + 1}/{len(batches)}")
            
            predictions = predictor.predict_batch(batch, ensemble=True)
            all_predictions.append(predictions)
        
        # Combine all predictions
        combined = pd.concat(all_predictions, ignore_index=True)
        
        return combined


class PerformanceAnalyzer:
    """Analyze model performance"""

    @staticmethod
    def get_error_distribution(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """Analyze error distribution"""
        errors = y_true - y_pred
        abs_errors = np.abs(errors)
        
        return {
            "mean_error": np.mean(errors),
            "median_error": np.median(errors),
            "std_error": np.std(errors),
            "mean_abs_error": np.mean(abs_errors),
            "max_error": np.max(abs_errors),
            "percentile_10": np.percentile(abs_errors, 10),
            "percentile_50": np.percentile(abs_errors, 50),
            "percentile_90": np.percentile(abs_errors, 90)
        }

    @staticmethod
    def get_prediction_distribution(predictions: np.ndarray) -> Dict:
        """Analyze prediction distribution"""
        return {
            "mean": np.mean(predictions),
            "median": np.median(predictions),
            "std": np.std(predictions),
            "min": np.min(predictions),
            "max": np.max(predictions),
            "percentile_25": np.percentile(predictions, 25),
            "percentile_75": np.percentile(predictions, 75)
        }


class VisualizationHelper:
    """Helper functions for creating visualizations"""

    @staticmethod
    def create_scatter_plot(y_true: np.ndarray, y_pred: np.ndarray, 
                           figsize: tuple = (10, 6)):
        """Create actual vs predicted scatter plot"""
        try:
            import matplotlib.pyplot as plt
            
            plt.figure(figsize=figsize)
            plt.scatter(y_true, y_pred, alpha=0.5)
            
            # Add perfect prediction line
            min_val = min(y_true.min(), y_pred.min())
            max_val = max(y_true.max(), y_pred.max())
            plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
            
            plt.xlabel("Actual Score")
            plt.ylabel("Predicted Score")
            plt.title("Actual vs Predicted Behavioral Scores")
            plt.grid(True, alpha=0.3)
            
            return plt
        except ImportError:
            logger.warning("matplotlib not available")
            return None

    @staticmethod
    def create_residual_plot(y_true: np.ndarray, y_pred: np.ndarray,
                            figsize: tuple = (10, 6)):
        """Create residual plot"""
        try:
            import matplotlib.pyplot as plt
            
            residuals = y_true - y_pred
            
            plt.figure(figsize=figsize)
            plt.scatter(y_pred, residuals, alpha=0.5)
            plt.axhline(y=0, color='r', linestyle='--', lw=2)
            
            plt.xlabel("Predicted Score")
            plt.ylabel("Residuals")
            plt.title("Residual Plot")
            plt.grid(True, alpha=0.3)
            
            return plt
        except ImportError:
            logger.warning("matplotlib not available")
            return None


def create_project_summary(model_dir: str = "./models") -> str:
    """Create a project summary report"""
    summary = """
================================================================================
DRIVER BEHAVIORAL SCORING PREDICTION PROJECT
================================================================================

PROJECT COMPLETION SUMMARY
-

This project implements a complete machine learning pipeline for predicting
driver behavioral scores from telematics data.

COMPONENTS IMPLEMENTED:
-
1. Data Preprocessing (src/data/preprocessing.py)
   - Data loading and validation
   - Missing value handling
   - Outlier detection and removal
   - Data normalization

2. Feature Engineering (src/features/engineering.py)
   - Acceleration/deceleration metrics
   - Speed violation detection
   - Braking intensity features
   - Throttle control features
   - Cornering behavior analysis
   - Temporal feature extraction
   - Composite behavior scores

3. Model Training (src/models/trainer.py)
   - Linear Regression
   - Random Forest
   - XGBoost
   - LightGBM
   - Gradient Boosting
   - Model persistence

4. Model Evaluation (src/evaluation/metrics.py)
   - Comprehensive metrics (R², RMSE, MAE, MAPE)
   - Cross-validation
   - Feature importance analysis
   - Performance reports

5. Prediction Module (src/models/predictor.py)
   - Single sample prediction
   - Batch prediction
   - Ensemble prediction
   - Confidence estimation
   - Prediction explanation

6. REST API (src/api/app.py)
   - FastAPI application
   - Single and batch prediction endpoints
   - Model information endpoints
   - Health checks

7. Utilities (src/utils/)
   - Data validation
   - Configuration management
   - Metrics formatting
   - Performance analysis
   - Visualization helpers

USAGE WORKFLOW:
-
1. Training:
   python src/models/train.py

2. Making Predictions:
   from src.models.predictor import predict_on_new_data
   results = predict_on_new_data("path/to/data.csv")

3. Running API Server:
   python -m uvicorn src.api.app:app --reload

4. Using in Python:
   from src.data.preprocessing import prepare_dataset
   from src.models.trainer import ModelTrainer
   from src.evaluation.metrics import ModelEvaluator

KEY FEATURES:
-
✓ End-to-end ML pipeline
✓ Multiple model algorithms
✓ Comprehensive evaluation metrics
✓ REST API for serving predictions
✓ Feature importance analysis
✓ Ensemble predictions
✓ Batch processing capability
✓ Production-ready code structure
✓ Comprehensive logging
✓ Error handling and validation

PROJECT STRUCTURE:
-
src/
├── data/
│   ├── __init__.py
│   ├── loader.py (sample data generation)
│   └── preprocessing.py (data cleaning and processing)
├── features/
│   ├── __init__.py
│   └── engineering.py (feature extraction)
├── models/
│   ├── __init__.py
│   ├── train.py (main training pipeline)
│   ├── trainer.py (model training classes)
│   └── predictor.py (prediction module)
├── evaluation/
│   ├── __init__.py
│   └── metrics.py (evaluation metrics)
├── api/
│   ├── __init__.py
│   └── app.py (FastAPI application)
└── utils/
    └── __init__.py (utility functions)

NEXT STEPS:
-
1. Train models: python src/models/train.py
2. Review results in models/ directory
3. Make predictions on new data
4. Deploy API using: uvicorn src.api.app:app
5. Integrate with production systems

REQUIREMENTS:
-
Python 3.8+
- numpy
- pandas
- scipy
- scikit-learn
- xgboost
- lightgbm
- fastapi (for API)
- uvicorn (for API server)

================================================================================
Ready for production use!
================================================================================
"""
    return summary
