"""
Sample data loader and exploration script
Modify based on your actual telematics data format
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Optional


def load_telematics_data(
    file_path: str, file_format: str = "csv"
) -> pd.DataFrame:
    """
    Load telematics data from file
    
    Parameters:
    -----------
    file_path : str
        Path to the data file
    file_format : str
        Format of the file ('csv', 'parquet', 'xlsx')
    
    Returns:
    --------
    pd.DataFrame
        Loaded data
    """
    if file_format == "csv":
        return pd.read_csv(file_path)
    elif file_format == "parquet":
        return pd.read_parquet(file_path)
    elif file_format == "xlsx":
        return pd.read_excel(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_format}")


def validate_telematics_data(data: pd.DataFrame) -> bool:
    """
    Validate telematics data structure
    
    Expected columns (customize based on your data):
    - timestamp
    - driver_id
    - latitude
    - longitude
    - speed
    - acceleration
    - deceleration
    - engine_rpm
    - fuel_consumption
    - brake_pedal
    - throttle_position
    - behavioral_score (target variable)
    """
    required_columns = [
        "timestamp",
        "driver_id",
        "latitude",
        "longitude",
        "speed",
        "acceleration",
        "deceleration",
    ]
    
    missing = [col for col in required_columns if col not in data.columns]
    if missing:
        print(f"Warning: Missing columns - {missing}")
        return False
    
    print(f"✓ Data validation passed!")
    print(f"Shape: {data.shape}")
    print(f"Columns: {list(data.columns)}")
    return True


def prepare_data(
    data: pd.DataFrame,
    target_column: str = "behavioral_score",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Prepare data for modeling with train-test split
    
    Parameters:
    -----------
    data : pd.DataFrame
        Input data
    target_column : str
        Name of target column
    test_size : float
        Proportion of data for testing
    random_state : int
        Random seed
    
    Returns:
    --------
    X_train, X_test, y_train, y_test
    """
    from sklearn.model_selection import train_test_split
    
    X = data.drop(columns=[target_column])
    y = data[target_column]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    return X_train, X_test, y_train, y_test


def create_sample_data(n_samples: int = 1000) -> pd.DataFrame:
    """
    Create sample telematics data for development/testing
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to generate
    
    Returns:
    --------
    pd.DataFrame
        Sample telematics data
    """
    np.random.seed(42)
    
    data = {
        "timestamp": pd.date_range("2023-01-01", periods=n_samples, freq="1s"),
        "driver_id": np.random.randint(1, 51, n_samples),
        "latitude": 40.7128 + np.random.normal(0, 0.01, n_samples),
        "longitude": -74.0060 + np.random.normal(0, 0.01, n_samples),
        "speed": np.random.uniform(0, 120, n_samples),
        "acceleration": np.random.normal(0, 2, n_samples),
        "deceleration": np.random.normal(0, 2, n_samples),
        "engine_rpm": np.random.uniform(800, 6000, n_samples),
        "fuel_consumption": np.random.uniform(5, 20, n_samples),
        "brake_pedal": np.random.uniform(0, 1, n_samples),
        "throttle_position": np.random.uniform(0, 1, n_samples),
        "cornering_force": np.random.normal(0, 0.3, n_samples),
    }
    
    # Generate target variable (behavioral score 0-100)
    data["behavioral_score"] = np.clip(
        90 - (
            np.abs(data["acceleration"]) * 2
            + np.abs(data["deceleration"]) * 2
            + data["brake_pedal"] * 10
            + np.random.normal(0, 5, n_samples)
        ),
        0,
        100,
    )
    
    return pd.DataFrame(data)


if __name__ == "__main__":
    # Create and show sample data
    print("Creating sample telematics data...")
    sample_data = create_sample_data(n_samples=1000)
    
    print("\nData Info:")
    print(sample_data.head())
    print("\nData Statistics:")
    print(sample_data.describe())
    
    print("\nValidating data structure...")
    validate_telematics_data(sample_data)
    
    # Save sample data
    output_dir = Path("./data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_data.to_csv(output_dir / "sample_telematics_data.csv", index=False)
    print(f"\n✓ Sample data saved to {output_dir / 'sample_telematics_data.csv'}")
