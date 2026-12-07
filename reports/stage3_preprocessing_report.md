# Stage 3: Data Preprocessing Report

**Date**: December 7, 2026  
**Status**: Complete ✅

---

## Overview

Built a production-ready preprocessing pipeline for both Math and Portuguese datasets with two feature configurations. All 27 tests passed.

---

## Files Created

| File | Purpose |
|------|---------|
| `src/data_processing.py` | Main preprocessing pipeline (346 lines) |
| `src/feature_engineering.py` | Optional feature engineering utilities (186 lines) |
| `tests/test_preprocessing.py` | Comprehensive unit tests (530 lines, 27 tests) |
| `models/preprocessor_math_with_grades.pkl` | Fitted preprocessor (Math, Config A) |
| `models/preprocessor_math_no_grades.pkl` | Fitted preprocessor (Math, Config B) |
| `models/preprocessor_por_with_grades.pkl` | Fitted preprocessor (Portuguese, Config A) |
| `models/preprocessor_por_no_grades.pkl` | Fitted preprocessor (Portuguese, Config B) |

---

## Feature Configurations

### Configuration A: With G1 and G2 (Past Grades)

**Purpose**: Maximum accuracy for mid-year predictions

**Features**: 41 total after encoding
- 13 numerical: age, Medu, Fedu, traveltime, studytime, failures, famrel, freetime, goout, Dalc, Walc, health, absences
- 2 grade features: G1, G2
- 26 categorical (one-hot encoded): school, sex, address, famsize, Pstatus, Mjob, Fjob, reason, guardian, schoolsup, famsup, paid, activities, nursery, higher, internet, romantic

**Use cases**:
- Predicting final grades mid-semester
- Identifying at-risk students after first/second period
- Intervention planning

### Configuration B: Without G1 and G2

**Purpose**: Predictions for new students or early planning

**Features**: 39 total after encoding
- 13 numerical (same as Config A, excluding G1/G2)
- 26 categorical (same as Config A)

**Use cases**:
- Predicting performance at enrollment
- Admission decisions
- Early resource planning

---

## Train/Test Split

### Math Dataset
- **Original**: 395 students, 33 features
- **Train**: 316 students (80%)
- **Test**: 79 students (20%)
- **Random State**: 42 (reproducible)

### Portuguese Dataset
- **Original**: 649 students, 33 features
- **Train**: 519 students (80%)
- **Test**: 130 students (20%)
- **Random State**: 42 (reproducible)

**Key point**: Same students in train/test across both configurations (using identical random_state=42).

---

## Preprocessing Steps

### 1. Numerical Features
**Method**: StandardScaler
- Transforms to zero mean, unit variance
- Fitted on training data only
- Applied to: age, Medu, Fedu, traveltime, studytime, failures, famrel, freetime, goout, Dalc, Walc, health, absences, (G1, G2 if Config A)

**Why StandardScaler?**
- Many algorithms (Linear Regression, SVM) are sensitive to feature scale
- Ensures all numerical features contribute equally
- Does not change data distribution (preserves outliers)

### 2. Categorical Features
**Method**: OneHotEncoder with drop='first'
- Creates binary (0/1) columns for each category
- Drops first category to avoid multicollinearity (dummy variable trap)
- `handle_unknown='ignore'` for inference safety
- Applied to: school, sex, address, famsize, Pstatus, Mjob, Fjob, reason, guardian, schoolsup, famsup, paid, activities, nursery, higher, internet, romantic

**Example encoding**:
- `sex` → `sex_M` (1 if male, 0 if female)
- `school` → `school_MS` (1 if MS, 0 if GP)

### 3. Pipeline Architecture

```
ColumnTransformer
├── Numerical Pipeline: StandardScaler
│   └── 13 or 15 features (depending on config)
└── Categorical Pipeline: OneHotEncoder
    └── 17 features → 26 columns (after encoding)
```

**Advantages**:
- No data leakage (transformers fitted on train only)
- Reusable for inference (save/load preprocessor)
- Consistent transformations across train/test
- Easy to modify or extend

---

## Column Handling

### Numerical Columns (13 base + 2 optional)

| Column | Type | Range | Transformation |
|--------|------|-------|----------------|
| age | int | 15-22 | StandardScaler |
| Medu | int | 0-4 | StandardScaler |
| Fedu | int | 0-4 | StandardScaler |
| traveltime | int | 1-4 | StandardScaler |
| studytime | int | 1-4 | StandardScaler |
| failures | int | 0-4 | StandardScaler |
| famrel | int | 1-5 | StandardScaler |
| freetime | int | 1-5 | StandardScaler |
| goout | int | 1-5 | StandardScaler |
| Dalc | int | 1-5 | StandardScaler |
| Walc | int | 1-5 | StandardScaler |
| health | int | 1-5 | StandardScaler |
| absences | int | 0-93 | StandardScaler |
| G1 | int | 0-20 | StandardScaler (Config A only) |
| G2 | int | 0-20 | StandardScaler (Config A only) |

### Categorical Columns (17 → 26 after encoding)

| Column | Unique Values | Encoded Columns |
|--------|---------------|-----------------|
| school | 2 (GP, MS) | 1 (school_MS) |
| sex | 2 (F, M) | 1 (sex_M) |
| address | 2 (R, U) | 1 (address_U) |
| famsize | 2 (GT3, LE3) | 1 (famsize_LE3) |
| Pstatus | 2 (A, T) | 1 (Pstatus_T) |
| Mjob | 5 | 4 |
| Fjob | 5 | 4 |
| reason | 4 | 3 |
| guardian | 3 | 2 |
| schoolsup | 2 (yes, no) | 1 |
| famsup | 2 (yes, no) | 1 |
| paid | 2 (yes, no) | 1 |
| activities | 2 (yes, no) | 1 |
| nursery | 2 (yes, no) | 1 |
| higher | 2 (yes, no) | 1 |
| internet | 2 (yes, no) | 1 |
| romantic | 2 (yes, no) | 1 |

**Total encoded columns**: 26 (using drop='first' to avoid multicollinearity)

---

## Data Leakage Prevention

### What is data leakage?
Using test data information during training, leading to overly optimistic performance estimates.

### How we prevented it:

1. **Split before fitting**
   - Train/test split happens FIRST
   - Transformers see only training data

2. **Fit on train only**
   ```python
   preprocessor.fit_transform(X_train)  # Learns from train
   preprocessor.transform(X_test)        # Applies to test (no learning)
   ```

3. **Same preprocessor for inference**
   - Saved fitted preprocessors for deployment
   - API will use exact same transformations

4. **Verified with tests**
   - `test_preprocessor_fitted_on_train_only`: Checks transformer statistics
   - `test_no_test_data_in_training`: Ensures no index overlap

---

## Zero Grade Handling

### Decision: **Keep zero grades**

**Rationale**:
- Zero grades are real data (students who didn't take exam or dropped out)
- Not missing values or errors
- Important for realistic model performance
- Math: 38 zeros (9.6%), Portuguese: 15 zeros (2.3%)

**Verification**:
- Tests confirm zeros preserved through preprocessing
- StandardScaler treats zeros as valid data points (not special)

---

## Test Results

### Test Coverage: 27 tests, 100% pass rate

**Test categories**:

1. **Data Loading** (4 tests)
   - Math/Portuguese loading
   - No missing values
   - All columns present

2. **Feature/Target Split** (3 tests)
   - Split with grades
   - Split without grades
   - Feature counts

3. **Preprocessor** (3 tests)
   - Creation with/without grades
   - Transformation success
   - No NaN in output

4. **Train/Test Split** (3 tests)
   - Split sizes (80/20)
   - Reproducibility
   - Different random states

5. **Data Leakage** (2 tests)
   - Fitted on train only
   - No test data in train

6. **Zero Grades** (2 tests)
   - Math zeros preserved (38)
   - Portuguese zeros preserved (15)

7. **Feature Configurations** (4 tests)
   - Config A has G1/G2
   - Config B excludes G1/G2
   - Same split across configs
   - Exactly 2 feature difference

8. **Both Datasets** (3 tests)
   - Both process successfully
   - Same feature count
   - Different sample counts

9. **Feature Names** (3 tests)
   - Names returned
   - Numerical preserved
   - Categorical encoded

```
============================== 27 passed in 0.28s ==============================
```

---

## Reusability for Inference

### Saved Preprocessors

Each preprocessor is a fitted ColumnTransformer saved with joblib:
- `preprocessor_math_with_grades.pkl`
- `preprocessor_math_no_grades.pkl`
- `preprocessor_por_with_grades.pkl`
- `preprocessor_por_no_grades.pkl`

### Usage in API

```python
import joblib

# Load preprocessor
preprocessor = joblib.load('models/preprocessor_math_with_grades.pkl')

# New student data (DataFrame with 30 or 32 columns depending on config)
new_student = pd.DataFrame({...})

# Transform
X_transformed = preprocessor.transform(new_student)

# Predict with trained model
prediction = model.predict(X_transformed)
```

**Advantages**:
- Same transformations as training
- No code duplication
- Consistent feature engineering
- Safe for production

---

## Key Design Decisions

### 1. Why ColumnTransformer?
- **Handles mixed types**: Numerical and categorical in one pipeline
- **Scikit-learn native**: Integrates with model training
- **Saves/loads easily**: One object for entire preprocessing

### 2. Why OneHotEncoder over LabelEncoder?
- **No ordinal assumption**: LabelEncoder implies order (0 < 1 < 2)
- **Works with tree models**: Decision Trees/Random Forests handle one-hot
- **Standard practice**: Most ML pipelines use one-hot for nominal categories

### 3. Why drop='first' in OneHotEncoder?
- **Avoids multicollinearity**: n-1 columns sufficient for n categories
- **Prevents dummy variable trap**: Perfect collinearity breaks Linear Regression
- **Reduces dimensionality**: 26 columns instead of 43

### 4. Why not remove outliers or zero grades?
- **Real data**: Zeros represent actual outcomes
- **Model robustness**: Models should handle full range
- **Business value**: Identifying at-risk students (zeros) is the goal

### 5. Why two configurations?
- **Different use cases**: Early prediction (no grades) vs mid-year (with grades)
- **Model comparison**: Shows value of G1/G2 features
- **Flexibility**: Choose based on available data

---

## Pipeline Validation

### Input validation checks:
✅ No missing values  
✅ All expected columns present  
✅ Correct data types  
✅ Expected number of samples  

### Output validation checks:
✅ No NaN in transformed data  
✅ Expected number of features  
✅ No data leakage  
✅ Reproducible splits  

### Transformation validation:
✅ StandardScaler statistics from train only  
✅ OneHotEncoder categories from train only  
✅ Same transformation on test data  
✅ Zero grades preserved  

---

## Warnings and Issues

**None identified.**

All preprocessing steps completed successfully with no errors, warnings, or data quality issues.

---

## Summary Statistics

### Configuration A (with G1, G2)

| Dataset | Train Samples | Test Samples | Features | Target Mean (Train) |
|---------|---------------|--------------|----------|---------------------|
| Math | 316 | 79 | 41 | ~10.4 |
| Portuguese | 519 | 130 | 41 | ~11.9 |

### Configuration B (without G1, G2)

| Dataset | Train Samples | Test Samples | Features | Target Mean (Train) |
|---------|---------------|--------------|----------|---------------------|
| Math | 316 | 79 | 39 | ~10.4 |
| Portuguese | 519 | 130 | 39 | ~11.9 |

---

## Next Steps: Stage 4 - Model Training

Ready to train models:
- **Linear Regression**: Baseline model
- **Decision Tree**: Non-linear relationships
- **Random Forest**: Ensemble for robustness

For each:
- Train on both datasets (Math, Portuguese)
- Train on both configurations (with/without G1, G2)
- Evaluate using MAE, RMSE, R²
- Select best model per dataset/configuration
- Save models with joblib

---

## Conclusion

Stage 3 complete. Created a robust, production-ready preprocessing pipeline:

✅ No data leakage  
✅ Reproducible splits  
✅ Reusable preprocessors  
✅ Comprehensive tests  
✅ Clear documentation  
✅ Ready for model training  

**Files ready**:
- 4 fitted preprocessors saved
- 2 processing modules created
- 27 passing tests
- 0 warnings or errors
