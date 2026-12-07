"""
FastAPI application for Student Performance Prediction

Endpoints:
- GET /health: Health check
- GET /models: List available models
- POST /predict: Make prediction
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from api.schemas import (
    PredictionRequest,
    PredictionResponse,
    HealthResponse,
    ModelsResponse,
    ModelInfo
)
from api.prediction import get_model_registry


# Initialize FastAPI app
app = FastAPI(
    title="Student Performance Prediction API",
    description="""
    **Student Performance Prediction System**

    Predicts student final grades (G3) based on demographic, social, and school-related features.

    ## Features
    - Two subjects: Math and Portuguese
    - Two configurations:
        - **Config A**: Uses prior grades (G1, G2) for prediction
        - **Config B**: Predicts without prior grades

    ## Models
    - Uses best-performing models from Stage 4 and Stage 5 hyperparameter tuning
    - Automatically selects optimal model based on validation performance

    ## Data Source
    UCI Student Performance Dataset (Cortez & Silva, 2008)
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv("CORS_ORIGINS", "*").split(",") if origin.strip()],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    """Load models on startup"""
    print("\n" + "="*60)
    print("LOADING MODELS")
    print("="*60)
    get_model_registry()
    print("="*60)
    print("API READY")
    print("="*60 + "\n")


@app.get("/", response_model=dict)
async def root():
    """Root endpoint"""
    return {
        "message": "Student Performance Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "models": "/models",
        "predict": "/predict"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint

    Returns API status and version
    """
    return HealthResponse(
        status="healthy",
        version="1.0.0"
    )


@app.get("/models", response_model=ModelsResponse)
async def list_models():
    """
    List all available prediction models

    Returns information about each model including:
    - Subject (math/portuguese)
    - Configuration (A/B)
    - Model type
    - Performance metrics
    """
    registry = get_model_registry()
    models = registry.list_models()

    model_infos = [
        ModelInfo(
            subject=m['subject'],
            config=m['config'],
            model_type=m['model_type'],
            model_source=m['model_source'],
            performance=m['performance']
        )
        for m in models
    ]

    return ModelsResponse(available_models=model_infos)


@app.post("/predict", response_model=PredictionResponse)
async def predict_grade(request: PredictionRequest):
    """
    Predict student final grade (G3)

    ## Request Body
    - **subject**: "math" or "portuguese"
    - **config**: "A" (with G1/G2) or "B" (without G1/G2)
    - Student demographic and academic features

    ## Response
    - Predicted G3 grade on 0-20 scale
    - Model information
    - Performance disclaimer

    ## Validation
    - All categorical values are validated against dataset categories
    - Numerical values are bounded to realistic ranges
    - G1/G2 required for Config A, forbidden for Config B
    """
    registry = get_model_registry()

    try:
        # Convert request to dictionary
        input_data = request.model_dump()

        # Extract subject and config
        subject = input_data.pop('subject').value
        config = input_data.pop('config').value

        # Remove G1/G2 if None (Config B)
        if input_data.get('G1') is None:
            input_data.pop('G1', None)
        if input_data.get('G2') is None:
            input_data.pop('G2', None)

        # Get model info
        model_info = registry.get_model(subject, config)

        # Make prediction
        predicted_grade = registry.predict(subject, config, input_data)

        # Prepare response
        return PredictionResponse(
            subject=subject,
            config=config,
            predicted_grade=round(predicted_grade, 2),
            model_name=f"{model_info['type']} ({model_info['source']})",
            note="This is an educational prediction estimate, not an actual grade."
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except KeyError as e:
        raise HTTPException(status_code=400, detail=f"Missing required field: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    """Handle validation errors"""
    return JSONResponse(
        status_code=400,
        content={"detail": str(exc)}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
