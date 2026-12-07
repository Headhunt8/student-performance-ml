# Student Performance Prediction System

A complete Machine Learning project that predicts student academic performance using the UCI Student Performance dataset.

## 📊 Project Overview

This project demonstrates end-to-end ML development:
- Data analysis and preprocessing
- Model training and comparison
- REST API deployment
- Interactive web interface

## 🛠️ Technology Stack

- **Python 3.12**
- **Data Science**: Pandas, NumPy, Scikit-learn
- **Visualization**: Matplotlib, Seaborn
- **API**: FastAPI
- **Frontend**: Streamlit
- **Version Control**: Git

## 📁 Project Structure

```
student-performance-ml/
├── data/
│   ├── raw/              # Original UCI dataset
│   └── processed/        # Cleaned data ready for modeling
├── notebooks/
│   ├── 01_eda.ipynb     # Exploratory Data Analysis
│   └── 02_modeling.ipynb # Model experiments
├── src/
│   ├── load_data.py           # Data loading
│   ├── data_processing.py     # Cleaning and preprocessing
│   ├── feature_engineering.py # Feature creation
│   ├── model_training.py      # Train models
│   └── model_evaluation.py    # Evaluate and compare
├── models/                     # Saved trained models
├── api/
│   └── main.py                # FastAPI backend
├── app/
│   └── streamlit_app.py       # Streamlit frontend
├── tests/                      # Unit tests
├── requirements.txt
└── README.md
```

## 🚀 Setup Instructions

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd student-performance-ml
   ```

2. **Create virtual environment**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download dataset** (Already included in data/raw/)
   - UCI Student Performance Dataset
   - 395 Math students, 649 Portuguese students
   - 33 features including demographics, social factors, and grades

## 📈 Dataset Features

**Demographics**: Age, sex, address, family size

**Academic**: Study time, failures, school support, extra paid classes

**Social**: Going out, alcohol consumption, romantic relationship

**Family**: Parent education, parent jobs, family support

**Target**: G3 (Final grade, 0-20)

## 🎯 Development Stages

- [x] **Stage 1**: Project setup and data loading
- [x] **Stage 2**: Exploratory Data Analysis (EDA)
- [x] **Stage 3**: Data preprocessing and feature engineering
- [x] **Stage 4**: Model training and evaluation
- [x] **Stage 5**: Hyperparameter tuning and optimization
- [x] **Stage 6**: FastAPI backend development
- [ ] **Stage 7**: Streamlit frontend

## 📊 Current Status: Stage 6 Complete ✅

### Stage 5: Hyperparameter Tuning Results
Tuned 4 best models from Stage 4 using RandomizedSearchCV/GridSearchCV:

**Models Selected for Production:**
- Math Config A: **Tuned** RandomForest (R²=0.821, MAE=1.16) ✅ Improved
- Math Config B: **Tuned** RandomForest (R²=0.246, MAE=3.15) ✅ Improved
- Portuguese Config A: **Tuned** Ridge (R²=0.851, MAE=0.76) ✅ Improved
- Portuguese Config B: **Stage 4** GradientBoosting (R²=0.259, MAE=1.97) ⚠️ Stage 4 better

**Key Findings:**
- 3 out of 4 models improved with tuning
- Portuguese Config A: Overfitting nearly eliminated (0.109 → 0.005)
- Math Config A: Better generalization, reduced overfitting
- Portuguese Config B: Tuning over-regularized; using Stage 4 baseline
- Full report: `reports/stage5_optimization_report.md`
- Visualizations: `reports/figures/stage5_*.png`

### Stage 6: FastAPI Backend
Production-ready REST API with model serving:

**Endpoints:**
- `GET /health` - API health check
- `GET /models` - List available models with performance metrics
- `POST /predict` - Predict student grade

**Features:**
- Automatic model selection (best-performing from Stages 4/5)
- Pydantic validation for all inputs
- Configuration A (with G1/G2) and B (without G1/G2)
- Predictions bounded to 0-20 grade scale
- Comprehensive error handling

**Tests:**
- 67 total tests passing (45 preprocessing/models + 22 API)
- Full endpoint coverage
- Input validation testing
- Response structure verification

## 🚀 Running the API

### Start the API Server

```bash
# Activate virtual environment
source venv/bin/activate

# Start server (development)
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Start server (production)
uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 4
```

### Access the API

- **Interactive Docs**: http://localhost:8000/docs
- **Alternative Docs**: http://localhost:8000/redoc
- **API Root**: http://localhost:8000/

### Example API Requests

**Health Check:**
```bash
curl http://localhost:8000/health
```

**List Models:**
```bash
curl http://localhost:8000/models
```

**Make Prediction (Math Config A):**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

**Example Response:**
```json
{
  "subject": "math",
  "config": "A",
  "predicted_grade": 14.23,
  "model_name": "RandomForest (Stage 5 (Tuned))",
  "note": "This is an educational prediction estimate, not an actual grade."
}
```

## 🧪 Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_api.py -v

# Run with coverage
pytest tests/ --cov=src --cov=api --cov-report=html
```

## 🔜 Next Steps

Proceed to Stage 7: Streamlit Frontend
- Interactive web interface
- Student data input forms
- Visualization of predictions
- Model comparison dashboard

## 📝 License

This project uses the UCI Student Performance dataset, available under CC BY 4.0.

**Citation**: P. Cortez and A. Silva. Using Data Mining to Predict Secondary School Student Performance. In A. Brito and J. Teixeira Eds., Proceedings of 5th FUture BUsiness TEChnology Conference (FUBUTEC 2008) pp. 5-12, Porto, Portugal, April, 2008, EUROSIS, ISBN 978-9077381-39-7.
