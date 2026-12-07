"""
Pydantic schemas for request/response validation
"""
from pydantic import BaseModel, Field, field_validator
from typing import Literal, Optional
from enum import Enum


class SubjectEnum(str, Enum):
    """Available subjects"""
    MATH = "math"
    PORTUGUESE = "portuguese"


class ConfigEnum(str, Enum):
    """Prediction configurations"""
    A = "A"  # With G1/G2
    B = "B"  # Without G1/G2


class PredictionRequest(BaseModel):
    """Student data for prediction"""
    # Subject and configuration
    subject: SubjectEnum = Field(..., description="Subject: math or portuguese")
    config: ConfigEnum = Field(..., description="Configuration: A (with G1/G2) or B (without)")
    
    # Categorical features
    school: Literal["GP", "MS"] = Field(..., description="School")
    sex: Literal["F", "M"] = Field(..., description="Student's sex")
    address: Literal["U", "R"] = Field(..., description="Home address type (U=urban, R=rural)")
    famsize: Literal["LE3", "GT3"] = Field(..., description="Family size (LE3: <=3, GT3: >3)")
    Pstatus: Literal["A", "T"] = Field(..., description="Parent's cohabitation (T=together, A=apart)")
    Mjob: Literal["teacher", "health", "services", "at_home", "other"] = Field(..., description="Mother's job")
    Fjob: Literal["teacher", "health", "services", "at_home", "other"] = Field(..., description="Father's job")
    reason: Literal["home", "reputation", "course", "other"] = Field(..., description="Reason to choose school")
    guardian: Literal["mother", "father", "other"] = Field(..., description="Student's guardian")
    schoolsup: Literal["yes", "no"] = Field(..., description="Extra educational support")
    famsup: Literal["yes", "no"] = Field(..., description="Family educational support")
    paid: Literal["yes", "no"] = Field(..., description="Extra paid classes")
    activities: Literal["yes", "no"] = Field(..., description="Extra-curricular activities")
    nursery: Literal["yes", "no"] = Field(..., description="Attended nursery school")
    higher: Literal["yes", "no"] = Field(..., description="Wants higher education")
    internet: Literal["yes", "no"] = Field(..., description="Internet access at home")
    romantic: Literal["yes", "no"] = Field(..., description="In a romantic relationship")
    
    # Numerical features
    age: int = Field(..., ge=15, le=22, description="Student's age (15-22)")
    Medu: int = Field(..., ge=0, le=4, description="Mother's education (0-4)")
    Fedu: int = Field(..., ge=0, le=4, description="Father's education (0-4)")
    traveltime: int = Field(..., ge=1, le=4, description="Home to school travel time (1-4)")
    studytime: int = Field(..., ge=1, le=4, description="Weekly study time (1-4)")
    failures: int = Field(..., ge=0, le=4, description="Number of past class failures (0-4)")
    famrel: int = Field(..., ge=1, le=5, description="Quality of family relationships (1-5)")
    freetime: int = Field(..., ge=1, le=5, description="Free time after school (1-5)")
    goout: int = Field(..., ge=1, le=5, description="Going out with friends (1-5)")
    Dalc: int = Field(..., ge=1, le=5, description="Workday alcohol consumption (1-5)")
    Walc: int = Field(..., ge=1, le=5, description="Weekend alcohol consumption (1-5)")
    health: int = Field(..., ge=1, le=5, description="Current health status (1-5)")
    absences: int = Field(..., ge=0, le=100, description="Number of school absences (0-100)")
    
    # Optional grade features (required for Config A, must be absent for Config B)
    G1: Optional[int] = Field(None, ge=0, le=20, description="First period grade (0-20, required for Config A)")
    G2: Optional[int] = Field(None, ge=0, le=20, description="Second period grade (0-20, required for Config A)")
    
    @field_validator('G1', 'G2')
    @classmethod
    def validate_grades(cls, v, info):
        """Validate G1/G2 based on configuration"""
        config = info.data.get('config')
        field_name = info.field_name
        
        if config == ConfigEnum.A and v is None:
            raise ValueError(f"{field_name} is required for Configuration A (with prior grades)")
        if config == ConfigEnum.B and v is not None:
            raise ValueError(f"{field_name} must not be provided for Configuration B (without prior grades)")
        
        return v
    
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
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
            ]
        }
    }


class PredictionResponse(BaseModel):
    """Prediction result"""
    subject: str = Field(..., description="Subject")
    config: str = Field(..., description="Configuration used")
    predicted_grade: float = Field(..., description="Predicted G3 grade (0-20 scale)")
    model_name: str = Field(..., description="Model used for prediction")
    note: str = Field(
        default="This is an educational prediction estimate, not an actual grade.",
        description="Disclaimer"
    )
    
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "subject": "math",
                    "config": "A",
                    "predicted_grade": 14.5,
                    "model_name": "RandomForest (Tuned)",
                    "note": "This is an educational prediction estimate, not an actual grade."
                }
            ]
        }
    }


class HealthResponse(BaseModel):
    """Health check response"""
    status: str = Field(..., description="API status")
    version: str = Field(..., description="API version")


class ModelInfo(BaseModel):
    """Information about an available model"""
    subject: str
    config: str
    model_type: str
    model_source: str
    performance: dict


class ModelsResponse(BaseModel):
    """List of available models"""
    available_models: list[ModelInfo]
    subjects: list[str] = ["math", "portuguese"]
    configurations: dict = {
        "A": "With prior grades (G1, G2)",
        "B": "Without prior grades"
    }
