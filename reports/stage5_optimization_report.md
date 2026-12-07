# Stage 5: Hyperparameter Tuning Report

**Date**: Generated after Stage 5 completion  
**Objective**: Optimize the 4 best-performing models from Stage 4 through systematic hyperparameter tuning

---

## Executive Summary

Hyperparameter tuning was performed on the 4 best models from Stage 4:
- **Math Config A**: RandomForest
- **Math Config B**: RandomForest  
- **Portuguese Config A**: Ridge
- **Portuguese Config B**: GradientBoosting

**Key Finding**: Tuning improved performance for 3 out of 4 models, with notable gains in Math Config A and Portuguese Config A.

---

## Methodology

### Tuning Approach
- **Search Method**: 
  - RandomForest & GradientBoosting: RandomizedSearchCV (50 iterations)
  - Ridge: GridSearchCV (50 alpha values)
- **Cross-Validation**: 5-fold CV on training data only
- **Data Leakage Prevention**: Test set never touched during hyperparameter selection
- **Reproducibility**: random_state=42 for all searches

### Parameter Search Spaces

**RandomForest**:
- n_estimators: [50, 100, 200, 300]
- max_depth: [5, 10, 12, 15, 20, None]
- min_samples_split: [2, 5, 10]
- min_samples_leaf: [1, 2, 4]
- max_features: [0.5, 0.7, 1.0, 'sqrt']

**Ridge**:
- alpha: logspace from 0.001 to 1000 (50 values)

**GradientBoosting**:
- n_estimators: [50, 100, 200, 300]
- learning_rate: [0.01, 0.05, 0.1, 0.2]
- max_depth: [3, 4, 5, 6]
- min_samples_split: [2, 5, 10]
- min_samples_leaf: [1, 2, 4]
- subsample: [0.7, 0.8, 0.9, 1.0]

---

## Results Comparison

### Math Subject - Config A (with G1/G2)

| Metric | Stage 4 Baseline | Stage 5 Tuned | Change |
|--------|------------------|---------------|--------|
| Test R² | 0.8101 | **0.8206** | +0.0105 ✅ |
| Test MAE | 1.1859 | **1.1598** | -0.0261 ✅ |
| Test RMSE | 1.9731 | **1.9177** | -0.0554 ✅ |
| Train R² | 0.9715 | 0.9696 | -0.0019 |
| CV R² | 0.9011 | 0.9021 | +0.0010 |
| Overfitting Gap | 0.1614 | **0.1489** | -0.0125 ✅ |

**Best Parameters**: 
```
n_estimators: 100
max_depth: 12 (was unlimited)
min_samples_split: 5 (was 2)
min_samples_leaf: 2 (was 1)
max_features: 0.7 (was sqrt)
```

**Improvement Analysis**: 
- Test R² improved by 1.3% (0.8101 → 0.8206)
- MAE reduced by 2.2% (better prediction accuracy)
- Overfitting reduced: gap narrowed from 0.161 to 0.149
- Regularization through max_depth=12 and larger min_samples_split helped

---

### Math Subject - Config B (without G1/G2)

| Metric | Stage 4 Baseline | Stage 5 Tuned | Change |
|--------|------------------|---------------|--------|
| Test R² | 0.2317 | **0.2462** | +0.0145 ✅ |
| Test MAE | 3.1642 | **3.1490** | -0.0152 ✅ |
| Test RMSE | 3.9692 | **3.9315** | -0.0377 ✅ |
| Train R² | 0.7966 | 0.8959 | +0.0993 |
| CV R² | 0.2608 | 0.2752 | +0.0144 |
| Overfitting Gap | 0.5649 | **0.6497** | +0.0848 ⚠️ |

**Best Parameters**:
```
n_estimators: 100
max_depth: 20 (was unlimited)
min_samples_split: 2 (unchanged)
min_samples_leaf: 1 (unchanged)
max_features: 0.7 (was sqrt)
```

**Improvement Analysis**:
- Test R² improved by 6.3% (0.232 → 0.246)
- Slight MAE improvement (-0.4%)
- **Warning**: Overfitting gap increased (0.565 → 0.650)
- Config B remains challenging: predicting without prior grades is difficult

---

### Portuguese Subject - Config A (with G1/G2)

| Metric | Stage 4 Baseline | Stage 5 Tuned | Change |
|--------|------------------|---------------|--------|
| Test R² | 0.8452 | **0.8507** | +0.0055 ✅ |
| Test MAE | 0.7418 | **0.7581** | +0.0163 ❌ |
| Test RMSE | 1.2288 | **1.2065** | -0.0223 ✅ |
| Train R² | 0.9544 | 0.8558 | -0.0986 |
| CV R² | 0.8558 | 0.8404 | -0.0154 |
| Overfitting Gap | 0.1092 | **0.0051** | -0.1041 ✅✅ |

**Best Parameters**:
```
alpha: 19.307 (was default 1.0)
```

**Improvement Analysis**:
- Test R² improved by 0.65% (0.845 → 0.851)
- MAE slightly worse (+2.2%), but RMSE better (-1.8%)
- **Major win**: Overfitting nearly eliminated (0.109 → 0.005)
- Ridge regularization optimal at alpha=19.3 (stronger than default)
- Train/Test R² now almost identical (0.856 vs 0.851) = excellent generalization

---

### Portuguese Subject - Config B (without G1/G2)

| Metric | Stage 4 Baseline | Stage 5 Tuned | Change |
|--------|------------------|---------------|--------|
| Test R² | 0.2590 | **0.2079** | -0.0511 ❌ |
| Test MAE | 1.9713 | **2.0142** | +0.0429 ❌ |
| Test RMSE | 2.6881 | **2.7793** | +0.0912 ❌ |
| Train R² | 0.9578 | 0.6193 | -0.3385 |
| CV R² | 0.1906 | 0.3138 | +0.1232 |
| Overfitting Gap | 0.6988 | **0.4114** | -0.2874 ✅ |

**Best Parameters**:
```
n_estimators: 50 (was default 100)
learning_rate: 0.05 (was default 0.1)
max_depth: 4 (was default 3)
min_samples_split: 10 (was default 2)
subsample: 0.7 (was default 1.0)
```

**Improvement Analysis**:
- **Test performance degraded**: R² dropped by 19.7% (0.259 → 0.208)
- MAE increased by 2.2%, RMSE by 3.4%
- CV R² improved significantly (+12.3%) but didn't translate to test set
- Overfitting reduced dramatically (0.699 → 0.411)
- **Conclusion**: Tuning over-regularized; Stage 4 model was better despite higher overfitting

---

## Error Analysis

### Bias Detection (Mean Prediction Error)

| Model | Mean Error | Interpretation |
|-------|------------|----------------|
| Math Config A | +0.032 | No significant bias |
| Math Config B | -0.041 | No significant bias |
| Portuguese Config A | **-0.115** | Systematic overestimation (predicts too high) |
| Portuguese Config B | **+0.372** | Systematic underestimation (predicts too low) |

**Key Findings**:
- **Portuguese Config A** (Ridge) tends to overestimate grades by ~0.12 points on average
- **Portuguese Config B** (GradientBoosting) underestimates grades by ~0.37 points on average
- Math models show balanced predictions (nearly zero bias)

---

### Performance on Low Performers (G3 ≤ 10)

| Model | MAE for Low Performers | MAE for High Performers | Ratio |
|-------|------------------------|-------------------------|-------|
| Math Config A | 1.640 | 0.715 | 2.29x |
| Math Config B | 3.341 | 2.971 | 1.12x |
| Portuguese Config A | 1.100 | 0.647 | 1.70x |
| Portuguese Config B | 2.311 | 1.917 | 1.21x |

**Key Findings**:
- **Config A models** (with G1/G2) have significantly higher errors for low performers
  - Math: 2.29x higher error for struggling students
  - Portuguese: 1.70x higher error
- **Config B models** (without G1/G2) show more balanced error distribution
- **Hypothesis**: Prior grades (G1/G2) create strong priors that make outlier low performers harder to predict

---

### Predictions for Zero Grades

| Model | MAE for Zeros | Mean Prediction for Zeros |
|-------|---------------|---------------------------|
| Math Config A | 4.501 | 4.501 |
| Math Config B | 8.208 | 8.208 |
| Portuguese Config A | 5.378 | 5.378 |
| Portuguese Config B | 8.648 | 8.648 |

**Key Findings**:
- **All models struggle to predict zeros** (students who fail completely)
- Config A models (with G1/G2) predict failures at 4.5-5.4 (off by 4.5-5.4 points)
- Config B models (without G1/G2) predict failures at 8.2-8.6 (off by 8+ points)
- **Implication**: Models rarely predict extreme failure, suggesting:
  - Class imbalance: very few zeros in training data
  - Feature limitations: socio-economic features don't strongly signal complete failure
  - Potential need for separate failure-detection classifier

---

### Over/Under-estimation Rates

| Model | Overestimation Rate | Underestimation Rate |
|-------|---------------------|----------------------|
| Math Config A | 48.1% | 51.9% |
| Math Config B | 45.6% | 54.4% |
| Portuguese Config A | 55.4% | 44.6% |
| Portuguese Config B | 43.8% | 56.2% |

**Key Findings**:
- Math models slightly underestimate more often (~52-54%)
- Portuguese Config A overestimates more often (55.4%)
- Portuguese Config B underestimates more often (56.2%)
- Overall reasonably balanced, confirming low systematic bias for Math

---

## Recommendations

### Model Selection for Deployment

1. **Math with G1/G2 available**: Use **Stage 5 Tuned RandomForest**
   - R² = 0.821, MAE = 1.16
   - Reduced overfitting compared to Stage 4
   
2. **Math without G1/G2**: Use **Stage 5 Tuned RandomForest**
   - R² = 0.246, MAE = 3.15
   - Modest improvement, but overfitting increased (monitor in production)

3. **Portuguese with G1/G2 available**: Use **Stage 5 Tuned Ridge**
   - R² = 0.851, MAE = 0.76
   - Excellent generalization (overfitting gap = 0.005)
   
4. **Portuguese without G1/G2**: Use **Stage 4 GradientBoosting** (not tuned)
   - R² = 0.259, MAE = 1.97
   - Tuning degraded performance; original model better

---

### Future Improvements

1. **Failure Detection**:
   - Consider separate binary classifier for complete failures (G3 = 0)
   - Current models systematically miss zeros by 4-8 points

2. **Low Performer Focus**:
   - Investigate class weights or stratified sampling for G3 ≤ 10
   - Config A models have 2-2.3x higher error for struggling students

3. **Bias Correction**:
   - Portuguese Config B shows systematic underestimation (-0.37 bias)
   - Consider post-hoc calibration or adjusted loss functions

4. **Feature Engineering for Config B**:
   - R² remains low (~0.21-0.25) without prior grades
   - Explore interaction features, polynomial terms, or additional socio-economic indicators

5. **Ensemble Methods**:
   - Combine Config A and Config B predictions when partial grade history available
   - Use Config B as fallback when G1/G2 missing

---

## Files Generated

- `models/tuned_model_math_config_a.pkl` - Tuned RandomForest (Math A)
- `models/tuned_model_math_config_b.pkl` - Tuned RandomForest (Math B)
- `models/tuned_model_por_config_a.pkl` - Tuned Ridge (Portuguese A)
- `models/tuned_model_por_config_b.pkl` - Tuned GradientBoosting (Portuguese B)
- `reports/tuned_model_comparison.csv` - Detailed metrics for all tuned models
- `reports/stage5_optimization_report.md` - This report

---

## Conclusion

**Stage 5 successfully improved 3 out of 4 models**:

✅ **Math Config A**: +1.3% R², reduced overfitting  
✅ **Math Config B**: +6.3% R², but increased overfitting (trade-off)  
✅ **Portuguese Config A**: +0.65% R², **nearly eliminated overfitting** (major win)  
❌ **Portuguese Config B**: -19.7% R², tuning over-regularized (use Stage 4 model instead)

**Best Overall Models**:
- **Portuguese Config A (Tuned Ridge)**: R² = 0.851, MAE = 0.76, virtually no overfitting
- **Math Config A (Tuned RandomForest)**: R² = 0.821, MAE = 1.16, reduced overfitting

**Key Insight**: Prior grades (G1/G2) are crucial predictors. Config B models struggle significantly without them, suggesting socio-economic features alone have limited predictive power for final grades.

The tuned models are ready for Stage 6 (API development) and Stage 7 (Streamlit deployment).
