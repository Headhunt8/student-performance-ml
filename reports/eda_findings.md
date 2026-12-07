# Stage 2: Exploratory Data Analysis - Findings Report

**Date**: December 7, 2026  
**Analyst**: Kiro  
**Datasets**: UCI Student Performance (Math & Portuguese)

---

## Executive Summary

Analyzed 395 Math and 649 Portuguese student records with 33 features each. Key findings: past grades (G1, G2) strongly predict final grades; Portuguese students score 1.5 points higher on average; past failures correlate with lower performance; study time shows modest positive relationship.

---

## 1. Dataset Overview

| Metric | Math | Portuguese |
|--------|------|------------|
| Students | 395 | 649 |
| Features | 33 | 33 |
| Missing Values | 0 | 0 |
| Numerical Features | 16 | 16 |
| Categorical Features | 17 | 17 |

**Data Quality**: Clean datasets with no missing values. All features documented and encoded consistently.

---

## 2. Final Grade Distribution (G3)

### Math Dataset
- **Mean**: 10.42 / 20
- **Median**: 11.00 / 20
- **Standard Deviation**: 4.58
- **Range**: 0-20
- **Zero Grades**: 38 students (9.6%)

### Portuguese Dataset
- **Mean**: 11.91 / 20
- **Median**: 12.00 / 20
- **Standard Deviation**: 3.23
- **Range**: 0-19
- **Zero Grades**: 15 students (2.3%)

### Key Observations

**Portuguese students score 1.49 points higher on average than Math students.**

Math grades show wider spread (std=4.58) compared to Portuguese (std=3.23). This suggests Math performance is more variable.

Zero grades likely represent students who did not complete the final exam or dropped out. Math has significantly more zeros (9.6% vs 2.3%).

---

## 3. Correlation Analysis

**Important**: Correlation measures linear relationships only. It does NOT prove causation.

### Math - Top Correlations with G3

| Feature | Correlation | Interpretation |
|---------|-------------|----------------|
| G2 (Term 2 grade) | 0.905 | Very strong positive |
| G1 (Term 1 grade) | 0.801 | Strong positive |
| Medu (Mother education) | 0.217 | Weak positive |
| Fedu (Father education) | 0.152 | Very weak positive |
| studytime | 0.097 | Very weak positive |
| failures | -0.360 | Moderate negative |
| age | -0.161 | Very weak negative |
| goout | -0.132 | Very weak negative |

### Portuguese - Top Correlations with G3

| Feature | Correlation | Interpretation |
|---------|-------------|----------------|
| G2 (Term 2 grade) | 0.919 | Very strong positive |
| G1 (Term 1 grade) | 0.826 | Strong positive |
| studytime | 0.250 | Weak positive |
| Medu (Mother education) | 0.212 | Weak positive |
| Fedu (Father education) | 0.166 | Very weak positive |
| failures | -0.407 | Moderate negative |
| goout | -0.157 | Very weak negative |
| Walc (weekend alcohol) | -0.129 | Very weak negative |

### Insights

**G1 and G2 are the strongest predictors** (0.80-0.92 correlation). This makes sense: students who perform well early tend to perform well at the end.

**Past failures strongly predict lower final grades** (-0.36 to -0.41). Students with failures struggle more.

**Parent education shows weak positive correlation** (0.15-0.22). Higher parent education associates with slightly better grades.

**Study time correlation is surprisingly weak** (0.10-0.25). Self-reported study hours may not capture study quality or effectiveness.

---

## 4. Study Time Analysis

**Encoding**:
- 1 = <2 hours per week
- 2 = 2-5 hours per week
- 3 = 5-10 hours per week
- 4 = >10 hours per week

### Math: Study Time vs Mean Final Grade

| Study Time | Mean G3 | Student Count |
|------------|---------|---------------|
| 1 (<2h) | 10.05 | 105 |
| 2 (2-5h) | 10.17 | 198 |
| 3 (5-10h) | 11.40 | 65 |
| 4 (>10h) | 11.26 | 27 |

### Portuguese: Study Time vs Mean Final Grade

| Study Time | Mean G3 | Student Count |
|------------|---------|---------------|
| 1 (<2h) | 10.84 | 85 |
| 2 (2-5h) | 12.09 | 326 |
| 3 (5-10h) | 13.23 | 173 |
| 4 (>10h) | 13.06 | 65 |

### Insights

**Portuguese shows clearer study time benefit**: Students studying 5-10 hours score 2.4 points higher than those studying <2 hours.

**Math shows weaker study time relationship**: Only 1.35 point difference between lowest and highest study groups.

**Most students study moderately**: 2-5 hours/week is the most common category.

**Diminishing returns observed**: Beyond 5-10 hours, additional study time does not improve grades.

---

## 5. Past Failures Impact

### Math: Failures vs Mean Final Grade

| Failures | Mean G3 | Student Count | % of Students |
|----------|---------|---------------|---------------|
| 0 | 11.25 | 312 | 79.0% |
| 1 | 8.12 | 50 | 12.7% |
| 2 | 6.24 | 17 | 4.3% |
| 3 | 5.69 | 16 | 4.1% |

### Portuguese: Failures vs Mean Final Grade

| Failures | Mean G3 | Student Count | % of Students |
|----------|---------|---------------|---------------|
| 0 | 12.51 | 549 | 84.6% |
| 1 | 8.64 | 70 | 10.8% |
| 2 | 8.81 | 16 | 2.5% |
| 3 | 8.07 | 14 | 2.2% |

### Insights

**Strong negative impact**: Each past failure reduces final grade by ~3-4 points on average.

**Portuguese students have fewer failures**: 84.6% have zero failures vs 79.0% in Math.

**Math failures are more damaging**: Students with 3 failures score 5.69 vs 8.07 in Portuguese.

**Most students succeed**: ~80-85% have never failed a course.

---

## 6. School and Family Support

### Findings

**School support (extra educational support)**:
- Math: Small or no visible difference in final grades
- Portuguese: Small or no visible difference in final grades

**Family support (educational support from family)**:
- Math: Minimal impact on grades
- Portuguese: Minimal impact on grades

### Insights

**Support does not correlate with higher grades in this dataset.** This could mean:

1. Support is given to struggling students (reverse causation)
2. Support quality varies
3. Students who need support are already behind
4. The yes/no encoding is too coarse

**We cannot conclude support is ineffective.** The relationship is more complex than simple correlation.

---

## 7. Math vs Portuguese Comparison

| Metric | Math | Portuguese | Difference |
|--------|------|------------|------------|
| Mean G3 | 10.42 | 11.91 | +1.49 |
| Median G3 | 11.00 | 12.00 | +1.00 |
| Std Dev | 4.58 | 3.23 | -1.35 |
| Zero Grades | 9.6% | 2.3% | -7.3% |
| Students with 0 failures | 79.0% | 84.6% | +5.6% |

### Insights

**Portuguese is easier or more accessible**: Higher mean, higher pass rate, fewer failures.

**Math has more variance**: Wider range of outcomes suggests Math ability varies more among students.

**Math has more dropouts/absences**: Nearly 10% zero grades vs 2% in Portuguese.

---

## 8. Outlier Analysis

### Method
Used IQR (Interquartile Range) method: outliers are values below Q1-1.5×IQR or above Q3+1.5×IQR.

### Results

**Math**:
- Lower bound: -1.50
- Upper bound: 22.50
- Outliers: 0 (0%)

**Portuguese**:
- Lower bound: -0.00
- Upper bound: 24.00
- Outliers: 0 (0%)

### Insights

**No statistical outliers in final grades** using the IQR method. The zero grades are within expected range and represent real students (likely did not take exam).

Grade distributions are reasonable with no data quality issues.

---

## 9. Key Takeaways for Modeling

### Strong Predictors (Use These)
1. **G1 and G2**: Past grades are excellent predictors
2. **Failures**: Strong negative indicator
3. **Mother's education**: Weak but consistent predictor
4. **Study time**: Weak but potentially useful (especially for Portuguese)

### Weak or Unclear Features
- School support (reverse causation possible)
- Family support (reverse causation possible)
- Going out frequency (very weak)
- Alcohol consumption (very weak)

### Data Considerations
1. **Zero grades**: Keep them (real data points, not errors)
2. **Categorical features**: Need encoding (one-hot or label encoding)
3. **Feature scaling**: Required for algorithms sensitive to scale
4. **Multicollinearity**: G1, G2, and G3 are highly correlated

### Modeling Strategy

**Option 1**: Use all features including G1 and G2
- **Pro**: Most accurate predictions
- **Con**: Not useful for new students (no G1/G2 yet)

**Option 2**: Exclude G1 and G2
- **Pro**: Can predict for new students
- **Con**: Lower accuracy

**Recommendation**: Build both models. Model with G1/G2 for mid-year interventions. Model without for admission/early prediction.

---

## 10. What We Did NOT Find

**We did NOT find**:
- Strong correlation between support and grades
- Large impact of going out frequency
- Major impact of alcohol consumption
- Strong relationship between internet access and grades
- Clear causation for any feature (correlation ≠ causation)

**This is normal.** Many factors affect grades. Our features capture some variance but not all.

---

## 11. Next Steps: Stage 3 - Data Preprocessing

1. **Encode categorical features** (sex, school, address, etc.)
2. **Handle zero grades decision** (keep or remove?)
3. **Split data**: 80% train, 20% test with random_state=42
4. **Scale numerical features** (StandardScaler)
5. **Create two datasets**:
   - Full features (with G1, G2)
   - Reduced features (without G1, G2)
6. **Save processed data** to data/processed/

---

## Visualizations

All visualizations saved in `/Users/abhimanyutyagi/Developer/student-performance-ml/reports/figures/`:

✅ math_grade_distributions.png  
✅ por_grade_distributions.png  
✅ final_grade_boxplots.png  
✅ math_correlations.png  
✅ por_correlations.png  
✅ studytime_vs_grade.png  
✅ failures_vs_grade.png  
✅ support_vs_grade.png  
✅ math_vs_portuguese.png  

---

## Conclusion

Both datasets are clean and ready for modeling. G1 and G2 are dominant predictors. Past failures strongly indicate struggle. Study time shows modest benefit, especially in Portuguese. Math is harder with more variance. We identified no data quality issues and no true outliers.

**Stage 2 Complete ✅**
