"""
Configuration file for model training and data processing
"""

# Data Configuration
DATA_CONFIG = {
    "raw_path": "./data/raw",
    "processed_path": "./data/processed",
    "test_size": 0.2,
    "validation_size": 0.1,
    "random_state": 42,
}

# Feature Engineering Configuration
FEATURE_CONFIG = {
    "acceleration_features": True,
    "deceleration_features": True,
    "speed_features": True,
    "braking_features": True,
    "cornering_features": True,
    "temporal_features": True,
    "normalize": True,
}

# Scikit-Learn Models Configuration
SKLEARN_MODELS = {
    "linear_regression": {
        "fit_intercept": True,
    },
    "random_forest": {
        "n_estimators": 100,
        "max_depth": 15,
        "min_samples_split": 5,
        "random_state": 42,
    },
    "xgboost": {
        "max_depth": 6,
        "learning_rate": 0.1,
        "n_estimators": 100,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
    },
    "lightgbm": {
        "max_depth": 6,
        "learning_rate": 0.1,
        "n_estimators": 100,
        "num_leaves": 31,
        "random_state": 42,
    },
}

# Deep Learning Configuration - TensorFlow/Keras
KERAS_CONFIG = {
    "input_shape": None,  # Will be set based on data
    "layers": [
        {"type": "Dense", "units": 128, "activation": "relu"},
        {"type": "Dropout", "rate": 0.3},
        {"type": "Dense", "units": 64, "activation": "relu"},
        {"type": "Dropout", "rate": 0.2},
        {"type": "Dense", "units": 32, "activation": "relu"},
        {"type": "Dense", "units": 1, "activation": "linear"},
    ],
    "optimizer": "adam",
    "loss": "mse",
    "metrics": ["mae", "mse"],
    "batch_size": 32,
    "epochs": 100,
    "validation_split": 0.2,
    "early_stopping_patience": 10,
}

# Deep Learning Configuration - PyTorch
PYTORCH_CONFIG = {
    "input_size": None,  # Will be set based on data
    "hidden_sizes": [128, 64, 32],
    "output_size": 1,
    "dropout_rate": 0.3,
    "batch_size": 32,
    "epochs": 100,
    "learning_rate": 0.001,
    "weight_decay": 1e-5,
    "early_stopping_patience": 10,
}

# Model Evaluation Configuration
EVALUATION_CONFIG = {
    "metrics": ["mae", "mse", "rmse", "r2", "correlation"],
    "cv_folds": 5,
    "random_state": 42,
}

# Logging Configuration
LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "standard": {
            "format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        },
    },
    "handlers": {
        "default": {
            "level": "INFO",
            "formatter": "standard",
            "class": "logging.StreamHandler",
        },
    },
    "loggers": {
        "": {
            "handlers": ["default"],
            "level": "INFO",
            "propagate": True,
        },
    },
}
