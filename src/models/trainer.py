"""
Model training module for behavioral scoring prediction
Trains and manages multiple ML models
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, Optional
import logging
from pathlib import Path
import json
import joblib

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """Train and manage ML models for driver behavioral scoring"""

    def __init__(self, model_dir: str = "./models"):
        """Initialize model trainer"""
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.models = {}
        self.scalers = {}
        self.training_history = {}

    def train_linear_regression(self, X_train: pd.DataFrame, y_train: pd.Series,
                               X_val: Optional[pd.DataFrame] = None,
                               y_val: Optional[pd.Series] = None) -> Dict[str, Any]:
        """Train linear regression model"""
        logger.info("Training Linear Regression...")
        
        try:
            # Handle NaN values by filling with column means
            fill_values = X_train.mean()
            X_train_clean = X_train.fillna(fill_values)
            X_val_clean = X_val.fillna(fill_values) if X_val is not None else None
            
            model = LinearRegression(fit_intercept=True)
            model.fit(X_train_clean, y_train)
            
            score_train = model.score(X_train_clean, y_train)
            score_val = score_train
            
            if X_val_clean is not None and y_val is not None:
                score_val = model.score(X_val_clean, y_val)
            
            self.models["linear_regression"] = model
            self.training_history["linear_regression"] = {
                "train_r2": score_train,
                "val_r2": score_val
            }
            
            logger.info(f"✓ Linear Regression - Train R²: {score_train:.4f}, Val R²: {score_val:.4f}")
            return {"status": "success", "model": model, "train_r2": score_train, "val_r2": score_val}
        
        except Exception as e:
            logger.error(f"Error training Linear Regression: {e}")
            return {"status": "failed", "error": str(e)}

    def train_random_forest(self, X_train: pd.DataFrame, y_train: pd.Series,
                           X_val: Optional[pd.DataFrame] = None,
                           y_val: Optional[pd.Series] = None,
                           n_estimators: int = 100,
                           max_depth: int = 15) -> Dict[str, Any]:
        """Train random forest model"""
        logger.info("Training Random Forest...")
        
        try:
            model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
            model.fit(X_train, y_train)
            
            score_train = model.score(X_train, y_train)
            score_val = score_train
            
            if X_val is not None and y_val is not None:
                score_val = model.score(X_val, y_val)
            
            self.models["random_forest"] = model
            self.training_history["random_forest"] = {
                "train_r2": score_train,
                "val_r2": score_val,
                "feature_importance": dict(zip(X_train.columns, model.feature_importances_))
            }
            
            logger.info(f"✓ Random Forest - Train R²: {score_train:.4f}, Val R²: {score_val:.4f}")
            return {"status": "success", "model": model, "train_r2": score_train, "val_r2": score_val}
        
        except Exception as e:
            logger.error(f"Error training Random Forest: {e}")
            return {"status": "failed", "error": str(e)}

    def train_xgboost(self, X_train: pd.DataFrame, y_train: pd.Series,
                     X_val: Optional[pd.DataFrame] = None,
                     y_val: Optional[pd.Series] = None,
                     max_depth: int = 6,
                     learning_rate: float = 0.1,
                     n_estimators: int = 100) -> Dict[str, Any]:
        """Train XGBoost model"""
        logger.info("Training XGBoost...")
        
        try:
            eval_set = None
            if X_val is not None and y_val is not None:
                eval_set = [(X_val, y_val)]
            
            model = xgb.XGBRegressor(
                max_depth=max_depth,
                learning_rate=learning_rate,
                n_estimators=n_estimators,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                early_stopping_rounds=10,
                eval_metric="rmse"
            )
            
            model.fit(X_train, y_train, eval_set=eval_set, verbose=False)
            
            score_train = model.score(X_train, y_train)
            score_val = score_train
            
            if X_val is not None and y_val is not None:
                score_val = model.score(X_val, y_val)
            
            self.models["xgboost"] = model
            self.training_history["xgboost"] = {
                "train_r2": score_train,
                "val_r2": score_val,
                "feature_importance": dict(zip(X_train.columns, model.feature_importances_))
            }
            
            logger.info(f"✓ XGBoost - Train R²: {score_train:.4f}, Val R²: {score_val:.4f}")
            return {"status": "success", "model": model, "train_r2": score_train, "val_r2": score_val}
        
        except Exception as e:
            logger.error(f"Error training XGBoost: {e}")
            return {"status": "failed", "error": str(e)}

    def train_lightgbm(self, X_train: pd.DataFrame, y_train: pd.Series,
                      X_val: Optional[pd.DataFrame] = None,
                      y_val: Optional[pd.Series] = None,
                      max_depth: int = 6,
                      learning_rate: float = 0.1,
                      n_estimators: int = 100) -> Dict[str, Any]:
        """Train LightGBM model"""
        logger.info("Training LightGBM...")
        
        try:
            # Handle NaN values by filling with column means
            fill_values = X_train.mean()
            X_train_clean = X_train.fillna(fill_values)
            X_val_clean = X_val.fillna(fill_values) if X_val is not None else None
            
            eval_set = None
            if X_val_clean is not None and y_val is not None:
                eval_set = [(X_val_clean, y_val)]
            
            model = lgb.LGBMRegressor(
                max_depth=max_depth,
                learning_rate=learning_rate,
                n_estimators=n_estimators,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbose=-1
            )
            
            model.fit(X_train_clean, y_train, eval_set=eval_set)
            
            score_train = model.score(X_train_clean, y_train)
            score_val = score_train
            
            if X_val_clean is not None and y_val is not None:
                score_val = model.score(X_val_clean, y_val)
            
            self.models["lightgbm"] = model
            self.training_history["lightgbm"] = {
                "train_r2": score_train,
                "val_r2": score_val,
                "feature_importance": dict(zip(X_train.columns, model.feature_importances_))
            }
            
            logger.info(f"✓ LightGBM - Train R²: {score_train:.4f}, Val R²: {score_val:.4f}")
            return {"status": "success", "model": model, "train_r2": score_train, "val_r2": score_val}
        
        except Exception as e:
            logger.error(f"Error training LightGBM: {e}")
            return {"status": "failed", "error": str(e)}

    def train_gradient_boosting(self, X_train: pd.DataFrame, y_train: pd.Series,
                               X_val: Optional[pd.DataFrame] = None,
                               y_val: Optional[pd.Series] = None,
                               max_depth: int = 5,
                               learning_rate: float = 0.1,
                               n_estimators: int = 100) -> Dict[str, Any]:
        """Train Gradient Boosting model"""
        logger.info("Training Gradient Boosting...")
        
        try:
            # Handle NaN values by filling with column means
            fill_values = X_train.mean()
            X_train_clean = X_train.fillna(fill_values)
            X_val_clean = X_val.fillna(fill_values) if X_val is not None else None
            
            model = GradientBoostingRegressor(
                max_depth=max_depth,
                learning_rate=learning_rate,
                n_estimators=n_estimators,
                subsample=0.8,
                random_state=42
            )
            
            model.fit(X_train_clean, y_train)
            
            score_train = model.score(X_train_clean, y_train)
            score_val = score_train
            
            if X_val_clean is not None and y_val is not None:
                score_val = model.score(X_val_clean, y_val)
            
            self.models["gradient_boosting"] = model
            self.training_history["gradient_boosting"] = {
                "train_r2": score_train,
                "val_r2": score_val,
                "feature_importance": dict(zip(X_train.columns, model.feature_importances_))
            }
            
            logger.info(f"✓ Gradient Boosting - Train R²: {score_train:.4f}, Val R²: {score_val:.4f}")
            return {"status": "success", "model": model, "train_r2": score_train, "val_r2": score_val}
        
        except Exception as e:
            logger.error(f"Error training Gradient Boosting: {e}")
            return {"status": "failed", "error": str(e)}

    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                        X_val: Optional[pd.DataFrame] = None,
                        y_val: Optional[pd.Series] = None) -> Dict[str, Dict]:
        """Train all available models"""
        logger.info("Training all models...")
        results = {}
        
        results["linear_regression"] = self.train_linear_regression(X_train, y_train, X_val, y_val)
        results["random_forest"] = self.train_random_forest(X_train, y_train, X_val, y_val)
        results["xgboost"] = self.train_xgboost(X_train, y_train, X_val, y_val)
        results["lightgbm"] = self.train_lightgbm(X_train, y_train, X_val, y_val)
        results["gradient_boosting"] = self.train_gradient_boosting(X_train, y_train, X_val, y_val)
        
        logger.info("All models trained successfully!")
        return results

    def save_model(self, model_name: str, metadata: Optional[Dict] = None) -> None:
        """Save trained model to disk"""
        if model_name not in self.models:
            logger.error(f"Model {model_name} not found")
            return
        
        model_path = self.model_dir / f"{model_name}_model.pkl"
        joblib.dump(self.models[model_name], model_path)
        
        # Save metadata
        metadata_path = self.model_dir / f"{model_name}_metadata.json"
        if metadata is None:
            metadata = self.training_history.get(model_name, {})
        
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=4, default=str)
        
        logger.info(f"Model saved: {model_path}")

    def save_all_models(self) -> None:
        """Save all trained models"""
        for model_name in self.models:
            self.save_model(model_name)
        logger.info(f"Saved {len(self.models)} models")

    def load_model(self, model_name: str) -> Optional[Any]:
        """Load a trained model from disk"""
        model_path = self.model_dir / f"{model_name}_model.pkl"
        
        if not model_path.exists():
            logger.error(f"Model file not found: {model_path}")
            return None
        
        model = joblib.load(model_path)
        self.models[model_name] = model
        logger.info(f"Model loaded: {model_path}")
        return model

    def get_best_model(self) -> Tuple[str, Any]:
        """Get best performing model based on validation R²"""
        best_model_name = None
        best_score = -float("inf")
        
        for model_name, history in self.training_history.items():
            val_r2 = history.get("val_r2", -float("inf"))
            if val_r2 > best_score:
                best_score = val_r2
                best_model_name = model_name
        
        if best_model_name is None:
            logger.error("No models trained yet")
            return None, None
        
        logger.info(f"Best model: {best_model_name} (R² = {best_score:.4f})")
        return best_model_name, self.models[best_model_name]

    def get_models_summary(self) -> Dict[str, Dict]:
        """Get summary of all trained models"""
        summary = {}
        
        for model_name, history in self.training_history.items():
            summary[model_name] = {
                "train_r2": history.get("train_r2"),
                "val_r2": history.get("val_r2"),
                "saved": (self.model_dir / f"{model_name}_model.pkl").exists()
            }
        
        return summary
