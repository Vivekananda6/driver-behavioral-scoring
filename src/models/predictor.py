"""
Prediction module for driver behavioral scoring
Make predictions on new telematics data
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple, List
import logging
import joblib
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BehaviorScorePredictor:
    """Make predictions using trained models"""

    def __init__(self, model_dir: str = "./models"):
        """Initialize predictor with model directory"""
        self.model_dir = Path(model_dir)
        self.models = {}
        self.metadata = {}
        self.feature_names = None

    def load_model(self, model_name: str) -> bool:
        """Load a trained model"""
        model_path = self.model_dir / f"{model_name}_model.pkl"
        metadata_path = self.model_dir / f"{model_name}_metadata.json"
        
        if not model_path.exists():
            logger.error(f"Model not found: {model_path}")
            return False
        
        try:
            self.models[model_name] = joblib.load(model_path)
            
            if metadata_path.exists():
                with open(metadata_path, "r") as f:
                    self.metadata[model_name] = json.load(f)
            
            logger.info(f"Loaded model: {model_name}")
            return True
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False

    def load_all_models(self) -> int:
        """Load all available models"""
        logger.info(f"Loading models from {self.model_dir}")
        
        model_files = list(self.model_dir.glob("*_model.pkl"))
        
        for model_file in model_files:
            model_name = model_file.stem.replace("_model", "")
            self.load_model(model_name)
        
        logger.info(f"Loaded {len(self.models)} models")
        return len(self.models)

    def predict_single(self, model_name: str, features: pd.DataFrame) -> np.ndarray:
        """Make prediction with a single model"""
        if model_name not in self.models:
            logger.error(f"Model not loaded: {model_name}")
            return None
        
        try:
            predictions = self.models[model_name].predict(features)
            return predictions
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return None

    def predict_ensemble(self, features: pd.DataFrame, 
                        weights: Optional[Dict[str, float]] = None) -> np.ndarray:
        """Make ensemble predictions using multiple models"""
        if not self.models:
            logger.error("No models loaded")
            return None
        
        predictions = {}
        
        for model_name in self.models:
            try:
                pred = self.models[model_name].predict(features)
                predictions[model_name] = pred
            except Exception as e:
                logger.warning(f"Error with {model_name}: {e}")
                continue
        
        if not predictions:
            logger.error("No successful predictions")
            return None
        
        # Ensemble with equal or custom weights
        if weights is None:
            weights = {name: 1.0 / len(predictions) for name in predictions}
        
        ensemble_pred = np.zeros(len(features))
        for model_name, pred in predictions.items():
            weight = weights.get(model_name, 1.0 / len(predictions))
            ensemble_pred += weight * pred
        
        return ensemble_pred

    def predict_with_confidence(self, features: pd.DataFrame) -> Dict:
        """Make predictions with confidence intervals"""
        predictions = {}
        
        for model_name in self.models:
            try:
                pred = self.models[model_name].predict(features)
                predictions[model_name] = pred
            except Exception as e:
                logger.warning(f"Error with {model_name}: {e}")
                continue
        
        if not predictions:
            return None
        
        # Convert to array
        pred_array = np.array(list(predictions.values()))
        
        result = {
            "mean": np.mean(pred_array, axis=0),
            "std": np.std(pred_array, axis=0),
            "min": np.min(pred_array, axis=0),
            "max": np.max(pred_array, axis=0),
            "individual_predictions": predictions
        }
        
        return result

    def predict_batch(self, features: pd.DataFrame, model_name: Optional[str] = None,
                     ensemble: bool = True) -> pd.DataFrame:
        """Make batch predictions on multiple samples"""
        if ensemble:
            logger.info(f"Making ensemble predictions on {len(features)} samples...")
            predictions = self.predict_ensemble(features)
        else:
            if model_name is None:
                logger.error("Must specify model name for single model prediction")
                return None
            logger.info(f"Making {model_name} predictions on {len(features)} samples...")
            predictions = self.predict_single(model_name, features)
        
        if predictions is None:
            return None
        
        # Create results dataframe
        results_df = pd.DataFrame({
            "predicted_behavior_score": predictions
        })
        
        # Clip to valid range (0-100)
        results_df["predicted_behavior_score"] = results_df["predicted_behavior_score"].clip(0, 100)
        
        # Add risk category
        results_df["risk_category"] = pd.cut(
            results_df["predicted_behavior_score"],
            bins=[0, 30, 50, 70, 100],
            labels=["High Risk", "Medium Risk", "Low Risk", "Safe"]
        )
        
        logger.info(f"Predictions complete!")
        logger.info(f"Mean score: {results_df['predicted_behavior_score'].mean():.2f}")
        logger.info(f"Std dev: {results_df['predicted_behavior_score'].std():.2f}")
        
        return results_df

    def predict_with_explanation(self, features: pd.DataFrame,
                                model_name: Optional[str] = None) -> Dict:
        """Make prediction with feature importance explanation"""
        if model_name is None:
            # Use best available model
            model_name = list(self.models.keys())[0]
        
        model = self.models[model_name]
        
        # Get prediction
        prediction = model.predict(features)[0]
        
        # Get feature importance if available
        explanation = {
            "model": model_name,
            "prediction": prediction,
            "risk_level": self._get_risk_level(prediction)
        }
        
        # Add feature importance
        if hasattr(model, "feature_importances_"):
            importance = model.feature_importances_
            feature_importance = dict(zip(features.columns, importance))
            feature_importance = dict(sorted(
                feature_importance.items(),
                key=lambda x: abs(x[1]),
                reverse=True
            ))
            explanation["top_factors"] = dict(list(feature_importance.items())[:5])
        
        return explanation

    def _get_risk_level(self, score: float) -> str:
        """Classify risk level based on behavioral score"""
        if score < 30:
            return "High Risk"
        elif score < 50:
            return "Medium Risk"
        elif score < 70:
            return "Low Risk"
        else:
            return "Safe"

    def save_predictions(self, predictions_df: pd.DataFrame, output_path: str) -> None:
        """Save predictions to CSV"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        predictions_df.to_csv(output_path, index=False)
        logger.info(f"Predictions saved to {output_path}")

    def get_model_info(self) -> Dict:
        """Get information about loaded models"""
        info = {
            "total_models": len(self.models),
            "models": list(self.models.keys()),
            "metadata": {}
        }
        
        for model_name, metadata in self.metadata.items():
            info["metadata"][model_name] = {
                "val_r2": metadata.get("val_r2"),
                "train_r2": metadata.get("train_r2")
            }
        
        return info


def predict_on_new_data(data_path: str, model_dir: str = "./models",
                       output_path: Optional[str] = None) -> pd.DataFrame:
    """
    Convenience function to predict on new data
    
    Usage:
    ------
    results = predict_on_new_data("path/to/new_data.csv")
    """
    # Load data
    logger.info(f"Loading data from {data_path}")
    data = pd.read_csv(data_path)
    
    # Initialize predictor
    predictor = BehaviorScorePredictor(model_dir)
    predictor.load_all_models()
    
    if not predictor.models:
        logger.error("No models loaded!")
        return None
    
    # Get model information
    logger.info(f"Using {len(predictor.models)} models for ensemble prediction")
    
    # Make predictions
    predictions = predictor.predict_batch(data, ensemble=True)
    
    # Save if requested
    if output_path:
        predictor.save_predictions(predictions, output_path)
    
    return predictions


if __name__ == "__main__":
    # Example usage
    predictor = BehaviorScorePredictor()
    loaded_count = predictor.load_all_models()
    
    if loaded_count > 0:
        logger.info(f"✓ Loaded {loaded_count} models")
        logger.info(f"Models: {predictor.get_model_info()}")
    else:
        logger.warning("No models found. Train models first using train.py")
