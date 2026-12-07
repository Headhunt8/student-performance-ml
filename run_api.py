#!/usr/bin/env python
"""
Convenience script to run the Student Performance Prediction API

Usage:
    python run_api.py              # Development mode
    python run_api.py --prod       # Production mode
"""
import sys
import uvicorn

if __name__ == "__main__":
    # Check for production flag
    is_prod = "--prod" in sys.argv or "--production" in sys.argv
    
    if is_prod:
        print("🚀 Starting API in PRODUCTION mode...")
        uvicorn.run(
            "api.main:app",
            host="0.0.0.0",
            port=8000,
            workers=4,
            log_level="info"
        )
    else:
        print("🚀 Starting API in DEVELOPMENT mode...")
        print("📖 Interactive docs available at: http://localhost:8000/docs")
        print("📚 Alternative docs at: http://localhost:8000/redoc")
        print()
        uvicorn.run(
            "api.main:app",
            host="0.0.0.0",
            port=8000,
            reload=True,
            log_level="debug"
        )
