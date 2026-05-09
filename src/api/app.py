"""
FastAPI application for serving behavioral scoring predictions
REST API for model predictions
"""

from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
import pandas as pd
import numpy as np
import logging
import io

from src.models.predictor import BehaviorScorePredictor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Driver Behavioral Scoring API",
    description="ML model API for predicting driver behavioral scores from telematics data",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize predictor (loaded on startup)
predictor = None


@app.on_event("startup")
async def startup_event():
    """Load models on startup"""
    global predictor
    logger.info("Loading models...")
    predictor = BehaviorScorePredictor("./models")
    loaded = predictor.load_all_models()
    logger.info(f"Loaded {loaded} models")


# Define request/response schemas
class TelematicsData(BaseModel):
    """Telematics data input"""
    acceleration: float = Field(..., description="Acceleration (m/s²)")
    deceleration: float = Field(..., description="Deceleration (m/s²)")
    speed: float = Field(..., description="Speed (km/h)")
    engine_rpm: float = Field(..., description="Engine RPM")
    fuel_consumption: float = Field(..., description="Fuel consumption")
    brake_pedal: float = Field(..., description="Brake pedal position (0-1)")
    throttle_position: float = Field(..., description="Throttle position (0-1)")
    cornering_force: float = Field(..., description="Cornering force")


class PredictionResponse(BaseModel):
    """API response with prediction"""
    predicted_score: float = Field(..., description="Predicted behavioral score (0-100)")
    risk_level: str = Field(..., description="Risk classification")
    confidence: Optional[float] = Field(None, description="Prediction confidence")


class BatchPredictionResponse(BaseModel):
    """Batch prediction response"""
    total_records: int
    successful_predictions: int
    mean_score: float
    std_score: float
    predictions: List[Dict]


@app.get("/", tags=["Health"])
async def root():
    """Root endpoint"""
    return {
        "service": "Driver Behavioral Scoring API",
        "version": "1.0.0",
        "status": "operational"
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint"""
    if predictor is None or not predictor.models:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    return {
        "status": "healthy",
        "models_loaded": len(predictor.models),
        "models": list(predictor.models.keys())
    }


@app.get("/models", tags=["Models"])
async def get_models():
    """Get information about loaded models"""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    return predictor.get_model_info()


@app.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
async def predict(data: TelematicsData):
    """
    Make a single prediction
    
    Takes telematics data and returns predicted behavioral score
    """
    if predictor is None or not predictor.models:
        raise HTTPException(status_code=503, detail="Models not available")
    
    try:
        # Convert input to DataFrame
        features_df = pd.DataFrame([data.dict()])
        
        # Make ensemble prediction
        prediction = predictor.predict_ensemble(features_df)[0]
        
        # Clip to valid range
        prediction = max(0, min(100, prediction))
        
        # Determine risk level
        if prediction < 30:
            risk_level = "High Risk"
        elif prediction < 50:
            risk_level = "Medium Risk"
        elif prediction < 70:
            risk_level = "Low Risk"
        else:
            risk_level = "Safe"
        
        return PredictionResponse(
            predicted_score=round(prediction, 2),
            risk_level=risk_level,
            confidence=0.95  # Example confidence
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict-batch", response_model=BatchPredictionResponse, tags=["Predictions"])
async def predict_batch(file: UploadFile = File(...)):
    """
    Make batch predictions from CSV file
    
    Upload a CSV file with telematics data and receive predictions
    """
    if predictor is None or not predictor.models:
        raise HTTPException(status_code=503, detail="Models not available")
    
    try:
        # Read CSV from upload
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
        
        # Make predictions
        predictions_df = predictor.predict_batch(df, ensemble=True)
        
        # Prepare response
        predictions_list = []
        for idx, row in predictions_df.iterrows():
            predictions_list.append({
                "index": idx,
                "score": round(row['predicted_behavior_score'], 2),
                "risk_level": str(row['risk_category'])
            })
        
        return BatchPredictionResponse(
            total_records=len(df),
            successful_predictions=len(predictions_list),
            mean_score=round(predictions_df['predicted_behavior_score'].mean(), 2),
            std_score=round(predictions_df['predicted_behavior_score'].std(), 2),
            predictions=predictions_list
        )
    
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.post("/explain", tags=["Predictions"])
async def explain(data: TelematicsData):
    """
    Get prediction with explanation
    
    Returns prediction and feature importance explanation
    """
    if predictor is None or not predictor.models:
        raise HTTPException(status_code=503, detail="Models not available")
    
    try:
        # Convert input to DataFrame
        features_df = pd.DataFrame([data.dict()])
        
        # Get explanation
        explanation = predictor.predict_with_explanation(features_df)
        
        return {
            "prediction": round(explanation['prediction'], 2),
            "risk_level": explanation['risk_level'],
            "model": explanation['model'],
            "top_factors": explanation.get('top_factors', {})
        }
    
    except Exception as e:
        logger.error(f"Explanation error: {e}")
        raise HTTPException(status_code=500, detail=f"Explanation failed: {str(e)}")


@app.get("/docs", tags=["Documentation"])
async def documentation():
    """Get API documentation"""
    return {
        "endpoints": {
            "GET /": "Root endpoint",
            "GET /health": "Health check",
            "GET /models": "List loaded models",
            "POST /predict": "Single prediction",
            "POST /predict-batch": "Batch predictions from CSV",
            "POST /explain": "Prediction with explanation"
        },
        "example_input": {
            "acceleration": 1.5,
            "deceleration": 2.0,
            "speed": 60,
            "engine_rpm": 2500,
            "fuel_consumption": 8.5,
            "brake_pedal": 0.1,
            "throttle_position": 0.5,
            "cornering_force": 0.2
        }
    }


if __name__ == "__main__":
    import uvicorn
    
    # Run server
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
