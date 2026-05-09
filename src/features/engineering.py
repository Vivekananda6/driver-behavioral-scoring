"""
Feature engineering module for telematics data
Creates predictive features from raw telematics data
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TelematicsFeatureEngineer:
    """Engineer features from telematics data"""

    def __init__(self, data: pd.DataFrame):
        """Initialize feature engineer with raw data"""
        self.data = data.copy()
        self.features = {}

    def engineer_acceleration_features(self) -> Dict[str, np.ndarray]:
        """Create acceleration-based features"""
        features = {}
        
        if "acceleration" in self.data.columns:
            acc = self.data["acceleration"]
            
            # Basic statistics
            features["acc_mean"] = acc.rolling(window=10, min_periods=1).mean().values
            features["acc_std"] = acc.rolling(window=10, min_periods=1).std().values
            features["acc_max"] = acc.rolling(window=10, min_periods=1).max().values
            features["acc_min"] = acc.rolling(window=10, min_periods=1).min().values
            
            # Harsh acceleration (> 3 m/s²)
            features["harsh_accel_count"] = (acc > 3).rolling(window=10, min_periods=1).sum().values
            features["harsh_accel_ratio"] = features["harsh_accel_count"] / 10
            
            # Acceleration duration
            features["acc_positive_duration"] = (acc > 0.5).rolling(window=10, min_periods=1).sum().values
            
        self.features.update(features)
        logger.info(f"Created {len(features)} acceleration features")
        return features

    def engineer_deceleration_features(self) -> Dict[str, np.ndarray]:
        """Create deceleration-based features"""
        features = {}
        
        if "deceleration" in self.data.columns:
            decel = self.data["deceleration"]
            
            # Basic statistics
            features["decel_mean"] = decel.rolling(window=10, min_periods=1).mean().values
            features["decel_std"] = decel.rolling(window=10, min_periods=1).std().values
            features["decel_max"] = decel.rolling(window=10, min_periods=1).max().values
            
            # Hard braking (> 3 m/s²)
            features["hard_brake_count"] = (decel > 3).rolling(window=10, min_periods=1).sum().values
            features["hard_brake_ratio"] = features["hard_brake_count"] / 10
            
            # Sudden braking events (> 5 m/s²)
            features["severe_brake_count"] = (decel > 5).rolling(window=10, min_periods=1).sum().values
            
        self.features.update(features)
        logger.info(f"Created {len(features)} deceleration features")
        return features

    def engineer_speed_features(self) -> Dict[str, np.ndarray]:
        """Create speed-related features"""
        features = {}
        
        if "speed" in self.data.columns:
            speed = self.data["speed"]
            
            # Speed statistics
            features["speed_mean"] = speed.rolling(window=10, min_periods=1).mean().values
            features["speed_std"] = speed.rolling(window=10, min_periods=1).std().values
            features["speed_max"] = speed.rolling(window=10, min_periods=1).max().values
            features["speed_min"] = speed.rolling(window=10, min_periods=1).min().values
            
            # Speed violations (> 100 km/h)
            features["speed_violation_count"] = (speed > 100).rolling(window=10, min_periods=1).sum().values
            features["excess_speed_ratio"] = features["speed_violation_count"] / 10
            
            # Speed changes
            speed_change = speed.diff().abs()
            features["speed_change_mean"] = speed_change.rolling(window=10, min_periods=1).mean().values
            features["speed_change_max"] = speed_change.rolling(window=10, min_periods=1).max().values
            
            # Steady driving
            features["steady_driving"] = (speed_change < 5).rolling(window=10, min_periods=1).sum().values
            
        self.features.update(features)
        logger.info(f"Created {len(features)} speed features")
        return features

    def engineer_braking_features(self) -> Dict[str, np.ndarray]:
        """Create brake-specific features"""
        features = {}
        
        if "brake_pedal" in self.data.columns:
            brake = self.data["brake_pedal"]
            
            # Brake pressure statistics
            features["brake_mean"] = brake.rolling(window=10, min_periods=1).mean().values
            features["brake_max"] = brake.rolling(window=10, min_periods=1).max().values
            
            # Brake pedal engagement frequency
            features["brake_engagement_count"] = (brake > 0.1).rolling(window=10, min_periods=1).sum().values
            features["brake_engagement_ratio"] = features["brake_engagement_count"] / 10
            
            # Aggressive braking (high pressure)
            features["aggressive_brake_count"] = (brake > 0.7).rolling(window=10, min_periods=1).sum().values
            
        self.features.update(features)
        logger.info(f"Created {len(features)} braking features")
        return features

    def engineer_throttle_features(self) -> Dict[str, np.ndarray]:
        """Create throttle-related features"""
        features = {}
        
        if "throttle_position" in self.data.columns:
            throttle = self.data["throttle_position"]
            
            # Throttle statistics
            features["throttle_mean"] = throttle.rolling(window=10, min_periods=1).mean().values
            features["throttle_std"] = throttle.rolling(window=10, min_periods=1).std().values
            features["throttle_max"] = throttle.rolling(window=10, min_periods=1).max().values
            
            # Full throttle events
            features["full_throttle_count"] = (throttle > 0.9).rolling(window=10, min_periods=1).sum().values
            features["full_throttle_ratio"] = features["full_throttle_count"] / 10
            
            # Smooth throttle control
            throttle_change = throttle.diff().abs()
            features["throttle_change_mean"] = throttle_change.rolling(window=10, min_periods=1).mean().values
            
        self.features.update(features)
        logger.info(f"Created {len(features)} throttle features")
        return features

    def engineer_cornering_features(self) -> Dict[str, np.ndarray]:
        """Create cornering/lateral force features"""
        features = {}
        
        if "cornering_force" in self.data.columns:
            corner = self.data["cornering_force"]
            
            # Cornering force statistics
            features["cornering_mean"] = corner.rolling(window=10, min_periods=1).mean().values
            features["cornering_std"] = corner.rolling(window=10, min_periods=1).std().values
            features["cornering_max"] = np.abs(corner).rolling(window=10, min_periods=1).max().values
            
            # Aggressive cornering (> 0.4g)
            features["aggressive_corner_count"] = (np.abs(corner) > 0.4).rolling(window=10, min_periods=1).sum().values
            features["aggressive_corner_ratio"] = features["aggressive_corner_count"] / 10
            
        self.features.update(features)
        logger.info(f"Created {len(features)} cornering features")
        return features

    def engineer_temporal_features(self) -> Dict[str, np.ndarray]:
        """Create temporal features from timestamp"""
        features = {}
        
        if "timestamp" in self.data.columns:
            ts = pd.to_datetime(self.data["timestamp"])
            
            # Extract time components
            features["hour"] = ts.dt.hour.values / 24  # Normalize to 0-1
            features["day_of_week"] = ts.dt.dayofweek.values / 7
            features["is_peak_hour"] = (((ts.dt.hour >= 7) & (ts.dt.hour <= 9)) | 
                                       ((ts.dt.hour >= 17) & (ts.dt.hour <= 19))).astype(int).values
            
            # Time since start
            features["time_elapsed"] = (ts - ts.min()).dt.total_seconds().values
            max_time_elapsed = features["time_elapsed"].max()
            features["time_elapsed_norm"] = features["time_elapsed"] / max_time_elapsed if max_time_elapsed > 0 else np.zeros_like(features["time_elapsed"])
            
        self.features.update(features)
        logger.info(f"Created {len(features)} temporal features")
        return features

    def engineer_fuel_efficiency_features(self) -> Dict[str, np.ndarray]:
        """Create fuel consumption and efficiency features"""
        features = {}
        
        if "fuel_consumption" in self.data.columns and "speed" in self.data.columns:
            fuel = self.data["fuel_consumption"]
            speed = self.data["speed"]
            
            # Fuel statistics
            features["fuel_mean"] = fuel.rolling(window=10, min_periods=1).mean().values
            features["fuel_std"] = fuel.rolling(window=10, min_periods=1).std().values
            features["fuel_max"] = fuel.rolling(window=10, min_periods=1).max().values
            
            # Fuel efficiency (speed/fuel)
            features["fuel_efficiency"] = (speed / (fuel + 0.1)).rolling(window=10, min_periods=1).mean().values
            
        self.features.update(features)
        logger.info(f"Created {len(features)} fuel efficiency features")
        return features

    def engineer_engine_features(self) -> Dict[str, np.ndarray]:
        """Create engine performance features"""
        features = {}
        
        if "engine_rpm" in self.data.columns:
            rpm = self.data["engine_rpm"]
            
            # RPM statistics
            features["rpm_mean"] = rpm.rolling(window=10, min_periods=1).mean().values
            features["rpm_std"] = rpm.rolling(window=10, min_periods=1).std().values
            features["rpm_max"] = rpm.rolling(window=10, min_periods=1).max().values
            
            # High RPM events (> 4000)
            features["high_rpm_count"] = (rpm > 4000).rolling(window=10, min_periods=1).sum().values
            features["high_rpm_ratio"] = features["high_rpm_count"] / 10
            
        self.features.update(features)
        logger.info(f"Created {len(features)} engine features")
        return features

    def engineer_driver_behavior_score(self) -> Dict[str, np.ndarray]:
        """Create composite driver behavior score features"""
        features = {}
        
        # Aggressive driving index
        aggressive_score = 0
        
        if "harsh_accel_ratio" in self.features:
            aggressive_score += self.features["harsh_accel_ratio"] * 20
        if "hard_brake_ratio" in self.features:
            aggressive_score += self.features["hard_brake_ratio"] * 20
        if "excess_speed_ratio" in self.features:
            aggressive_score += self.features["excess_speed_ratio"] * 20
        if "aggressive_corner_ratio" in self.features:
            aggressive_score += self.features["aggressive_corner_ratio"] * 20
        if "full_throttle_ratio" in self.features:
            aggressive_score += self.features["full_throttle_ratio"] * 20
        
        features["aggressive_driving_score"] = aggressive_score
        
        # Safety score (inverse of aggressive)
        features["safety_score"] = 100 - np.clip(aggressive_score, 0, 100)
        
        self.features.update(features)
        logger.info(f"Created {len(features)} composite behavior features")
        return features

    def get_engineered_features(self) -> pd.DataFrame:
        """Get a DataFrame of all engineered features"""
        features_df = pd.DataFrame(self.features)
        logger.info(f"Total engineered features: {features_df.shape[1]}")
        return features_df

    def engineer_all_features(self) -> pd.DataFrame:
        """Engineer all features at once"""
        logger.info("Starting feature engineering pipeline...")
        
        self.engineer_acceleration_features()
        self.engineer_deceleration_features()
        self.engineer_speed_features()
        self.engineer_braking_features()
        self.engineer_throttle_features()
        self.engineer_cornering_features()
        self.engineer_temporal_features()
        self.engineer_fuel_efficiency_features()
        self.engineer_engine_features()
        self.engineer_driver_behavior_score()
        
        logger.info(f"Feature engineering complete: {len(self.features)} features created")
        return self.get_engineered_features()

    def get_feature_summary(self) -> Dict:
        """Get summary of engineered features"""
        features_df = self.get_engineered_features()
        return {
            "total_features": len(self.features),
            "feature_names": list(self.features.keys()),
            "statistics": features_df.describe().to_dict()
        }
