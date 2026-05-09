"""
Data preprocessing module for telematics data
Handles data cleaning, validation, and transformation
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TelematicsDataPreprocessor:
    """Preprocessor for telematics data"""

    def __init__(self, config: Optional[Dict] = None):
        """Initialize preprocessor with configuration"""
        self.config = config or {}
        self.data = None
        self.original_shape = None

    def load_data(self, file_path: str) -> pd.DataFrame:
        """Load telematics data from file"""
        logger.info(f"Loading data from {file_path}")
        
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if file_path.suffix == ".csv":
            self.data = pd.read_csv(file_path)
        elif file_path.suffix == ".parquet":
            self.data = pd.read_parquet(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")

        self.original_shape = self.data.shape
        logger.info(f"Loaded data shape: {self.data.shape}")
        return self.data

    def validate_columns(self, required_columns: List[str]) -> bool:
        """Validate that all required columns exist"""
        missing = [col for col in required_columns if col not in self.data.columns]
        if missing:
            logger.warning(f"Missing columns: {missing}")
            return False
        logger.info("✓ All required columns present")
        return True

    def handle_missing_values(self, method: str = "mean") -> pd.DataFrame:
        """Handle missing values in the data"""
        missing_before = self.data.isnull().sum().sum()
        
        if missing_before == 0:
            logger.info("No missing values detected")
            return self.data

        logger.info(f"Found {missing_before} missing values")
        
        # For numerical columns
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        
        if method == "mean":
            for col in numeric_cols:
                if self.data[col].isnull().any():
                    self.data[col] = self.data[col].fillna(self.data[col].mean())
        elif method == "forward_fill":
            self.data = self.data.ffill()
        elif method == "drop":
            self.data = self.data.dropna()
        else:
            raise ValueError(f"Unknown method: {method}")

        logger.info(f"Handled missing values. Removed {self.original_shape[0] - len(self.data)} rows")
        return self.data

    def remove_duplicates(self) -> pd.DataFrame:
        """Remove duplicate rows"""
        duplicates_before = self.data.duplicated().sum()
        
        if duplicates_before > 0:
            logger.info(f"Removing {duplicates_before} duplicate rows")
            self.data = self.data.drop_duplicates()
        else:
            logger.info("No duplicates found")

        return self.data

    def remove_outliers(self, columns: Optional[List[str]] = None, 
                       method: str = "iqr", threshold: float = 1.5) -> pd.DataFrame:
        """Remove outliers using IQR or z-score method"""
        if columns is None:
            columns = self.data.select_dtypes(include=[np.number]).columns.tolist()
        
        rows_before = len(self.data)
        
        if method == "iqr":
            for col in columns:
                Q1 = self.data[col].quantile(0.25)
                Q3 = self.data[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                self.data = self.data[(self.data[col] >= lower_bound) & 
                                     (self.data[col] <= upper_bound)]
        
        elif method == "zscore":
            from scipy import stats
            for col in columns:
                z_scores = np.abs(stats.zscore(self.data[col].dropna()))
                self.data = self.data[z_scores < threshold]
        
        rows_removed = rows_before - len(self.data)
        logger.info(f"Removed {rows_removed} outlier rows using {method}")
        
        return self.data

    def convert_timestamp(self, timestamp_col: str = "timestamp") -> pd.DataFrame:
        """Convert timestamp column to datetime"""
        if timestamp_col in self.data.columns:
            self.data[timestamp_col] = pd.to_datetime(self.data[timestamp_col])
            logger.info(f"Converted {timestamp_col} to datetime")
        return self.data

    def sort_by_timestamp(self, timestamp_col: str = "timestamp") -> pd.DataFrame:
        """Sort data by timestamp"""
        if timestamp_col in self.data.columns:
            self.data = self.data.sort_values(timestamp_col).reset_index(drop=True)
            logger.info("Data sorted by timestamp")
        return self.data

    def normalize_columns(self, columns: Optional[List[str]] = None, 
                         method: str = "minmax") -> Tuple[pd.DataFrame, Dict]:
        """Normalize numerical columns"""
        from sklearn.preprocessing import MinMaxScaler, StandardScaler
        
        if columns is None:
            columns = self.data.select_dtypes(include=[np.number]).columns.tolist()
        
        scaling_params = {}
        
        if method == "minmax":
            scaler = MinMaxScaler()
            scaled_data = scaler.fit_transform(self.data[columns])
            self.data[columns] = scaled_data
            
            for i, col in enumerate(columns):
                scaling_params[col] = {
                    "min": scaler.data_min_[i],
                    "max": scaler.data_max_[i]
                }
        
        elif method == "standard":
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(self.data[columns])
            self.data[columns] = scaled_data
            
            for i, col in enumerate(columns):
                scaling_params[col] = {
                    "mean": scaler.mean_[i],
                    "std": scaler.scale_[i]
                }
        
        logger.info(f"Normalized {len(columns)} columns using {method} scaling")
        return self.data, scaling_params

    def save_processed_data(self, output_path: str) -> None:
        """Save processed data to file"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if output_path.suffix == ".csv":
            self.data.to_csv(output_path, index=False)
        elif output_path.suffix == ".parquet":
            self.data.to_parquet(output_path, index=False)
        
        logger.info(f"Processed data saved to {output_path}")

    def get_dataframe(self) -> pd.DataFrame:
        """Get processed data as DataFrame"""
        return self.data.copy()

    def get_summary(self) -> Dict:
        """Get summary statistics of processed data"""
        return {
            "shape": self.data.shape,
            "columns": list(self.data.columns),
            "dtypes": self.data.dtypes.to_dict(),
            "missing_values": self.data.isnull().sum().to_dict(),
            "duplicates": self.data.duplicated().sum(),
            "statistics": self.data.describe().to_dict()
        }


def prepare_dataset(
    file_path: str,
    target_column: str = "behavioral_score",
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Complete pipeline to prepare dataset from raw file
    
    Returns:
    --------
    X_train, X_val, X_test, y_train, y_val, y_test
    """
    from sklearn.model_selection import train_test_split
    
    # Load and preprocess
    preprocessor = TelematicsDataPreprocessor()
    data = preprocessor.load_data(file_path)
    
    # Clean data
    required_cols = ["timestamp", "driver_id", "latitude", "longitude", "speed", 
                    "acceleration", "deceleration", target_column]
    preprocessor.validate_columns(required_cols)
    preprocessor.handle_missing_values(method="mean")
    preprocessor.remove_duplicates()
    preprocessor.remove_outliers(method="iqr", threshold=1.5)
    preprocessor.convert_timestamp()
    preprocessor.sort_by_timestamp()
    
    data = preprocessor.get_dataframe()
    
    # Split features and target
    exclude_cols = ["timestamp", "driver_id", "latitude", "longitude"]
    X = data[[col for col in data.columns if col not in exclude_cols + [target_column]]]
    y = data[target_column]
    
    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Second split: train vs val
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state
    )
    
    logger.info(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test
