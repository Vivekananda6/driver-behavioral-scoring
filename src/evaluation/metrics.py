"""
Model evaluation module
Comprehensive evaluation metrics and analysis
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, Optional
import logging
from pathlib import Path
import json

from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    mean_absolute_percentage_error, median_absolute_error
)
from sklearn.model_selection import cross_val_score, cross_validate

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Comprehensive model evaluation and analysis"""

    def __init__(self, predictions_dir: str = "./reports"):
        """Initialize evaluator"""
        self.predictions_dir = Path(predictions_dir)
        self.predictions_dir.mkdir(parents=True, exist_ok=True)
        self.results = {}

    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate comprehensive metrics"""
        metrics = {
            "mae": mean_absolute_error(y_true, y_pred),
            "mse": mean_squared_error(y_true, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
            "mape": mean_absolute_percentage_error(y_true, y_pred),
            "median_ae": median_absolute_error(y_true, y_pred),
            "r2": r2_score(y_true, y_pred),
        }
        
        # Additional metrics
        residuals = y_true - y_pred
        metrics["mean_residual"] = np.mean(residuals)
        metrics["std_residual"] = np.std(residuals)
        metrics["max_residual"] = np.max(np.abs(residuals))
        
        # Correlation
        correlation = np.corrcoef(y_true, y_pred)[0, 1]
        metrics["correlation"] = correlation if not np.isnan(correlation) else 0
        
        return metrics

    def evaluate_model(self, model: Any, X_test: pd.DataFrame, y_test: pd.Series,
                      model_name: str = "model") -> Dict[str, Any]:
        """Evaluate a single model"""
        logger.info(f"Evaluating {model_name}...")
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        metrics = self.calculate_metrics(y_test.values, y_pred)
        
        # Store results
        self.results[model_name] = {
            "metrics": metrics,
            "predictions": y_pred,
            "actual": y_test.values
        }
        
        logger.info(f"✓ {model_name} - R²: {metrics['r2']:.4f}, RMSE: {metrics['rmse']:.4f}")
        
        return {
            "model_name": model_name,
            "metrics": metrics,
            "predictions": y_pred
        }

    def evaluate_multiple_models(self, models: Dict[str, Any], 
                                X_test: pd.DataFrame, 
                                y_test: pd.Series) -> Dict[str, Dict]:
        """Evaluate multiple models"""
        logger.info(f"Evaluating {len(models)} models...")
        
        all_results = {}
        for model_name, model in models.items():
            result = self.evaluate_model(model, X_test, y_test, model_name)
            all_results[model_name] = result
        
        return all_results

    def cross_validation(self, model: Any, X: pd.DataFrame, y: pd.Series,
                        cv_folds: int = 5) -> Dict[str, float]:
        """Perform k-fold cross-validation"""
        logger.info(f"Performing {cv_folds}-fold cross-validation...")
        
        cv_results = cross_validate(
            model, X, y, cv=cv_folds,
            scoring=["r2", "neg_mean_squared_error", "neg_mean_absolute_error"],
            return_train_score=True
        )
        
        cv_summary = {
            "train_r2_mean": cv_results["train_r2"].mean(),
            "train_r2_std": cv_results["train_r2"].std(),
            "test_r2_mean": cv_results["test_r2"].mean(),
            "test_r2_std": cv_results["test_r2"].std(),
            "train_rmse_mean": np.sqrt(-cv_results["train_neg_mean_squared_error"].mean()),
            "test_rmse_mean": np.sqrt(-cv_results["test_neg_mean_squared_error"].mean()),
        }
        
        logger.info(f"CV R² (mean ± std): {cv_summary['test_r2_mean']:.4f} ± {cv_summary['test_r2_std']:.4f}")
        
        return cv_summary

    def get_feature_importance(self, model: Any, 
                              feature_names: list,
                              top_n: int = 20) -> Dict[str, float]:
        """Extract feature importance from model"""
        if not hasattr(model, "feature_importances_"):
            logger.warning("Model does not have feature_importances_ attribute")
            return {}
        
        importance_dict = dict(zip(feature_names, model.feature_importances_))
        # Sort by importance
        importance_dict = dict(sorted(importance_dict.items(), 
                                     key=lambda x: x[1], reverse=True))
        
        # Return top N features
        return dict(list(importance_dict.items())[:top_n])

    def generate_evaluation_report(self, model_results: Dict[str, Dict],
                                  output_file: Optional[str] = None) -> str:
        """Generate comprehensive evaluation report"""
        report = "=" * 80 + "\n"
        report += "MODEL EVALUATION REPORT\n"
        report += "=" * 80 + "\n\n"
        
        # Summary table
        report += "MODEL COMPARISON\n"
        report += "-" * 80 + "\n"
        report += f"{'Model':<20} {'R²':<12} {'RMSE':<12} {'MAE':<12} {'MAPE':<12}\n"
        report += "-" * 80 + "\n"
        
        for model_name, result in model_results.items():
            metrics = result["metrics"]
            report += f"{model_name:<20} {metrics['r2']:<12.4f} {metrics['rmse']:<12.4f} "
            report += f"{metrics['mae']:<12.4f} {metrics['mape']:<12.4f}\n"
        
        report += "-" * 80 + "\n\n"
        
        # Detailed metrics for each model
        report += "DETAILED METRICS\n"
        report += "-" * 80 + "\n\n"
        
        for model_name, result in model_results.items():
            report += f"{model_name.upper()}\n"
            report += "-" * 40 + "\n"
            
            metrics = result["metrics"]
            for metric_name, value in metrics.items():
                if isinstance(value, float):
                    report += f"  {metric_name:<20}: {value:>10.4f}\n"
                else:
                    report += f"  {metric_name:<20}: {value}\n"
            
            report += "\n"
        
        # Best model
        best_model = max(model_results.items(), 
                        key=lambda x: x[1]["metrics"]["r2"])
        report += "BEST MODEL\n"
        report += "-" * 80 + "\n"
        report += f"Model: {best_model[0]}\n"
        report += f"R² Score: {best_model[1]['metrics']['r2']:.4f}\n"
        report += f"RMSE: {best_model[1]['metrics']['rmse']:.4f}\n"
        report += "\n"
        
        if output_file:
            output_path = self.predictions_dir / output_file
            with open(output_path, "w") as f:
                f.write(report)
            logger.info(f"Report saved to {output_path}")
        
        return report

    def save_predictions(self, model_name: str, y_true: np.ndarray,
                        y_pred: np.ndarray, filename: Optional[str] = None) -> None:
        """Save predictions to CSV"""
        filename = filename or f"{model_name}_predictions.csv"
        
        df = pd.DataFrame({
            "actual": y_true,
            "predicted": y_pred,
            "residual": y_true - y_pred,
            "absolute_error": np.abs(y_true - y_pred),
            "percentage_error": np.abs((y_true - y_pred) / (y_true + 1e-6)) * 100
        })
        
        output_path = self.predictions_dir / filename
        df.to_csv(output_path, index=False)
        logger.info(f"Predictions saved to {output_path}")

    def get_summary(self) -> Dict[str, Any]:
        """Get summary of all evaluations"""
        summary = {
            "total_models_evaluated": len(self.results),
            "models": {}
        }
        
        for model_name, result in self.results.items():
            summary["models"][model_name] = {
                "r2": result["metrics"]["r2"],
                "rmse": result["metrics"]["rmse"],
                "mae": result["metrics"]["mae"],
                "mape": result["metrics"]["mape"]
            }
        
        return summary


def generate_performance_summary(model_results: Dict[str, Dict]) -> pd.DataFrame:
    """Create a summary DataFrame of model performance"""
    summary_data = []
    
    for model_name, result in model_results.items():
        metrics = result["metrics"]
        summary_data.append({
            "Model": model_name,
            "R²": metrics["r2"],
            "RMSE": metrics["rmse"],
            "MAE": metrics["mae"],
            "MAPE": metrics["mape"],
            "Correlation": metrics["correlation"]
        })
    
    df = pd.DataFrame(summary_data)
    df = df.sort_values("R²", ascending=False).reset_index(drop=True)
    
    return df
