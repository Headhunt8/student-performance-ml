"""
API Tests for Student Performance Prediction System

Tests cover:
1. Health endpoint
2. Models listing
3. Valid predictions (all 4 configurations)
4. Missing fields
5. Invalid categories
6. Invalid numerical values
7. G1/G2 validation for configs
8. Response structure
"""
import pytest
from fastapi.testclient import TestClient
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from api.main import app

client = TestClient(app)


# Sample valid student data for testing
VALID_MATH_CONFIG_A = {
    "subject": "math",
    "config": "A",
    "school": "GP",
    "sex": "F",
    "age": 17,
    "address": "U",
    "famsize": "GT3",
    "Pstatus": "T",
    "Medu": 4,
    "Fedu": 3,
    "Mjob": "teacher",
    "Fjob": "services",
    "reason": "course",
    "guardian": "mother",
    "traveltime": 2,
    "studytime": 2,
    "failures": 0,
    "schoolsup": "yes",
    "famsup": "no",
    "paid": "no",
    "activities": "yes",
    "nursery": "yes",
    "higher": "yes",
    "internet": "yes",
    "romantic": "no",
    "famrel": 4,
    "freetime": 3,
    "goout": 3,
    "Dalc": 1,
    "Walc": 1,
    "health": 3,
    "absences": 4,
    "G1": 15,
    "G2": 14
}


def test_health_endpoint():
    """Test health check endpoint"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "version" in data


def test_root_endpoint():
    """Test root endpoint"""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert "docs" in data


def test_models_listing():
    """Test models listing endpoint"""
    response = client.get("/models")
    assert response.status_code == 200
    data = response.json()
    
    assert "available_models" in data
    assert "subjects" in data
    assert "configurations" in data
    
    # Should have 4 models
    assert len(data["available_models"]) == 4
    
    # Check model structure
    for model in data["available_models"]:
        assert "subject" in model
        assert "config" in model
        assert "model_type" in model
        assert "model_source" in model
        assert "performance" in model
        assert "test_r2" in model["performance"]


def test_valid_math_config_a_prediction():
    """Test valid Math Config A prediction"""
    response = client.post("/predict", json=VALID_MATH_CONFIG_A)
    assert response.status_code == 200
    data = response.json()
    
    assert data["subject"] == "math"
    assert data["config"] == "A"
    assert 0 <= data["predicted_grade"] <= 20
    assert "RandomForest" in data["model_name"]
    assert "note" in data


def test_valid_math_config_b_prediction():
    """Test valid Math Config B prediction (without G1/G2)"""
    request_data = VALID_MATH_CONFIG_A.copy()
    request_data["config"] = "B"
    request_data.pop("G1")
    request_data.pop("G2")
    
    response = client.post("/predict", json=request_data)
    assert response.status_code == 200
    data = response.json()
    
    assert data["subject"] == "math"
    assert data["config"] == "B"
    assert 0 <= data["predicted_grade"] <= 20


def test_valid_portuguese_config_a_prediction():
    """Test valid Portuguese Config A prediction"""
    request_data = VALID_MATH_CONFIG_A.copy()
    request_data["subject"] = "portuguese"
    
    response = client.post("/predict", json=request_data)
    assert response.status_code == 200
    data = response.json()
    
    assert data["subject"] == "portuguese"
    assert data["config"] == "A"
    assert 0 <= data["predicted_grade"] <= 20
    assert "Ridge" in data["model_name"]


def test_valid_portuguese_config_b_prediction():
    """Test valid Portuguese Config B prediction"""
    request_data = VALID_MATH_CONFIG_A.copy()
    request_data["subject"] = "portuguese"
    request_data["config"] = "B"
    request_data.pop("G1")
    request_data.pop("G2")
    
    response = client.post("/predict", json=request_data)
    assert response.status_code == 200
    data = response.json()
    
    assert data["subject"] == "portuguese"
    assert data["config"] == "B"
    assert 0 <= data["predicted_grade"] <= 20
    assert "GradientBoosting" in data["model_name"]


def test_missing_required_field():
    """Test prediction with missing required field"""
    request_data = VALID_MATH_CONFIG_A.copy()
    request_data.pop("age")
    
    response = client.post("/predict", json=request_data)
    assert response.status_code == 422  # Unprocessable Entity


def test_invalid_subject():
    """Test prediction with invalid subject"""
    request_data = VALID_MATH_CONFIG_A.copy()
    request_data["subject"] = "invalid_subject"
    
    response = client.post("/predict", json=request_data)
    assert response.status_code == 422


def test_invalid_config():
    """Test prediction with invalid configuration"""
    request_data = VALID_MATH_CONFIG_A.copy()
    request_data["config"] = "C"
    
    response = client.post("/predict", json=request_data)
    assert response.status_code == 422


def test_invalid_categorical_value():
    """Test prediction with invalid categorical value"""
    request_data = VALID_MATH_CONFIG_A.copy()
    request_data["sex"] = "X"  # Invalid sex
    
    response = client.post("/predict", json=request_data)
    assert response.status_code == 422


def test_invalid_school_value():
    """Test prediction with invalid school value"""
    request_data = VALID_MATH_CONFIG_A.copy()
    request_data["school"] = "INVALID"
    
    response = client.post("/predict", json=request_data)
    assert response.status_code == 422


def test_age_out_of_range_low():
    """Test prediction with age below valid range"""
    request_data = VALID_MATH_CONFIG_A.copy()
    request_data["age"] = 10
    
    response = client.post("/predict", json=request_data)
    assert response.status_code == 422


def test_age_out_of_range_high():
    """Test prediction with age above valid range"""
    request_data = VALID_MATH_CONFIG_A.copy()
    request_data["age"] = 30
    
    response = client.post("/predict", json=request_data)
    assert response.status_code == 422


def test_medu_out_of_range():
    """Test prediction with Medu out of range"""
    request_data = VALID_MATH_CONFIG_A.copy()
    request_data["Medu"] = 10
    
    response = client.post("/predict", json=request_data)
    assert response.status_code == 422


def test_config_a_missing_g1():
    """Test Config A prediction missing G1"""
    request_data = VALID_MATH_CONFIG_A.copy()
    request_data.pop("G1")
    
    response = client.post("/predict", json=request_data)
    # Either 400 (from prediction logic) or 422 (from Pydantic) is acceptable
    assert response.status_code in [400, 422]


def test_config_a_missing_g2():
    """Test Config A prediction missing G2"""
    request_data = VALID_MATH_CONFIG_A.copy()
    request_data.pop("G2")
    
    response = client.post("/predict", json=request_data)
    # Either 400 (from prediction logic) or 422 (from Pydantic) is acceptable
    assert response.status_code in [400, 422]


def test_config_b_with_g1():
    """Test Config B prediction with G1 (should fail)"""
    request_data = VALID_MATH_CONFIG_A.copy()
    request_data["config"] = "B"
    # Keep G1/G2 - should fail validation
    
    response = client.post("/predict", json=request_data)
    assert response.status_code == 422


def test_g1_out_of_range():
    """Test prediction with G1 out of range"""
    request_data = VALID_MATH_CONFIG_A.copy()
    request_data["G1"] = 25
    
    response = client.post("/predict", json=request_data)
    assert response.status_code == 422


def test_response_structure():
    """Test that response has all required fields"""
    response = client.post("/predict", json=VALID_MATH_CONFIG_A)
    assert response.status_code == 200
    data = response.json()
    
    # Check all required fields present
    required_fields = ["subject", "config", "predicted_grade", "model_name", "note"]
    for field in required_fields:
        assert field in data
    
    # Check types
    assert isinstance(data["predicted_grade"], (int, float))
    assert isinstance(data["model_name"], str)
    assert isinstance(data["note"], str)


def test_prediction_bounded():
    """Test that predictions are bounded to 0-20 scale"""
    # Test multiple predictions
    for _ in range(5):
        response = client.post("/predict", json=VALID_MATH_CONFIG_A)
        assert response.status_code == 200
        data = response.json()
        
        # Prediction should be within valid grade range
        assert 0 <= data["predicted_grade"] <= 20


def test_different_input_values():
    """Test predictions with different input values"""
    # Low achiever
    low_achiever = VALID_MATH_CONFIG_A.copy()
    low_achiever.update({
        "studytime": 1,
        "failures": 3,
        "absences": 20,
        "G1": 8,
        "G2": 9
    })
    
    # High achiever
    high_achiever = VALID_MATH_CONFIG_A.copy()
    high_achiever.update({
        "studytime": 4,
        "failures": 0,
        "absences": 2,
        "G1": 18,
        "G2": 19
    })
    
    response_low = client.post("/predict", json=low_achiever)
    response_high = client.post("/predict", json=high_achiever)
    
    assert response_low.status_code == 200
    assert response_high.status_code == 200
    
    # High achiever should generally have higher predicted grade
    # (not guaranteed but likely with G1/G2)
    low_pred = response_low.json()["predicted_grade"]
    high_pred = response_high.json()["predicted_grade"]
    
    assert 0 <= low_pred <= 20
    assert 0 <= high_pred <= 20


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
