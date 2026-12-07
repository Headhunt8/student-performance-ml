"""
Stage 5: Hyperparameter Tuning and Model Optimization

This module handles:
1. Hyperparameter tuning for the 4 best models from Stage 4
2. RandomizedSearchCV for efficient parameter exploration
3. Comparison with original models
4. Error analysis and bias detection

Models to tune:
- Math Config A: RandomForestRegressor
- Math Config B: RandomForestRegressor  
- Portuguese Config A: Ridge
- Portuguese Config B: GradientBoostingRegressor
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV, train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
import joblib
import os
import sys
from scipy.stats import randint, uniform
import warnings
warnings.filterwarnings('ignore')

# Import from other modules
sys.path.insert(0, os.path.dirname(__file__))
from data_processing import (
    load_dataset,
    split_features_target,
    create_preprocessor
)
from model_training import calculate_metrics


def get_param_distributions():
    """
    Define parameter distributions for RandomizedSearchCV.
    
    Returns:
        Dictionary of model_name -> param_distributions
    """
    param_distributions = {
        'RandomForest': {
            'model__n_estimators': [50, 100, 150, 200, 250],
            'model__max_depth': [5, 8, 10, 12, 15, 20, None],
            'model__min_samples_split': [2, 5, 10, 15, 20],
            'model__min_samples_leaf': [1, 2, 4, 6, 8],
            'model__max_features': ['sqrt', 'log2', None, 0.5, 0.7]
        },
        'Ridge': {
            'model__alpha': np.logspace(-3, 3, 50)  # 0.001 to 1000
        },
        'GradientBoosting': {
            'model__n_estimators': [50, 100, 150, 200, 250],
            'model__learning_rate': [0.01, 0.05, 0.1, 0.15, 0.2],
            'model__max_depth': [3, 4, 5, 6, 7, 8],
            'model__min_samples_split': [2, 5, 10, 15, 20],
            'model__min_samples_leaf': [1, 2, 4, 6, 8],
            'model__subsample': [0.6, 0.7, 0.8, 0.9, 1.0]
        }
    }
    return param_distributions


def tune_model(model_name, base_model, X_train, y_train, X_test, y_test,
               include_grades=True, n_iter=50, cv=5, random_state=42, use_grid=False):
    """
    Tune hyperparameters for a single model.
    
    Args:
        model_name: Name of model ('RandomForest', 'Ridge', 'GradientBoosting')
        base_model: Unfitted model instance
        X_train: Training features (raw DataFrame)
        y_train: Training target
        X_test: Test features (raw DataFrame)
        y_test: Test target
        include_grades: Whether G1/G2 are included
        n_iter: Number of iterations for RandomizedSearchCV
        cv: Number of CV folds
        random_state: Random seed
        use_grid: Use GridSearchCV instead of RandomizedSearchCV (slower but exhaustive)
    
    Returns:
        Dictionary with:
        - best_estimator: Best pipeline
        - best_params: Best hyperparameters
        - cv_results: Cross-validation results
        - test_results: Test set results
        - search_object: The fitted search object
    """
    # Create preprocessor
    preprocessor = create_preprocessor(include_grades=include_grades)
    
    # Create pipeline
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', base_model)
    ])
    
    # Get parameter distribution
    param_dist = get_param_distributions()[model_name]
    
    # Create search object
    if use_grid or model_name == 'Ridge':
        # Use GridSearchCV for Ridge (small param space)
        search = GridSearchCV(
            pipeline,
            param_grid=param_dist,
            cv=cv,
            scoring='r2',
            n_jobs=-1,
            verbose=1,
            return_train_score=True
        )
    else:
        # Use RandomizedSearchCV for tree models (large param space)
        search = RandomizedSearchCV(
            pipeline,
            param_distributions=param_dist,
            n_iter=n_iter,
            cv=cv,
            scoring='r2',
            n_jobs=-1,
            verbose=1,
            random_state=random_state,
            return_train_score=True
        )
    
    print(f'\n   Tuning {model_name}...')
    print(f'   Search type: {"GridSearchCV" if (use_grid or model_name == "Ridge") else "RandomizedSearchCV"}')
    print(f'   Iterations: {len(param_dist["model__alpha"]) if model_name == "Ridge" else n_iter}')
    print(f'   CV folds: {cv}')
    
    # Fit search
    search.fit(X_train, y_train)
    
    print(f'   Best CV R²: {search.best_score_:.4f}')
    print(f'   Best params: {search.best_params_}')
    
    # Get best estimator
    best_pipeline = search.best_estimator_
    
    # Predictions
    y_pred_train = best_pipeline.predict(X_train)
    y_pred_test = best_pipeline.predict(X_test)
    
    # Calculate metrics
    train_metrics = calculate_metrics(y_train, y_pred_train)
    test_metrics = calculate_metrics(y_test, y_pred_test)
    
    # CV results
    cv_results = {
        'mean_cv_score': search.best_score_,
        'std_cv_score': search.cv_results_['std_test_score'][search.best_index_],
        'mean_train_score': search.cv_results_['mean_train_score'][search.best_index_],
        'std_train_score': search.cv_results_['std_train_score'][search.best_index_]
    }
    
    # Also get MAE and RMSE from CV (need to recompute)
    from sklearn.model_selection import cross_val_score
    cv_mae = -cross_val_score(best_pipeline, X_train, y_train, 
                               cv=cv, scoring='neg_mean_absolute_error', n_jobs=-1)
    cv_rmse = np.sqrt(-cross_val_score(best_pipeline, X_train, y_train,
                                       cv=cv, scoring='neg_mean_squared_error', n_jobs=-1))
    
    cv_results['mean_cv_mae'] = cv_mae.mean()
    cv_results['std_cv_mae'] = cv_mae.std()
    cv_results['mean_cv_rmse'] = cv_rmse.mean()
    cv_results['std_cv_rmse'] = cv_rmse.std()
    
    return {
        'best_estimator': best_pipeline,
        'best_params': search.best_params_,
        'cv_results': cv_results,
        'train_metrics': train_metrics,
        'test_metrics': test_metrics,
        'search_object': search,
        'y_pred_train': y_pred_train,
        'y_pred_test': y_pred_test
    }


def analyze_errors(y_true, y_pred, label=''):
    """
    Analyze prediction errors for bias and patterns.
    
    Args:
        y_true: True target values
        y_pred: Predicted values
        label: Label for printing
    
    Returns:
        Dictionary with error analysis
    """
    residuals = y_true - y_pred
    
    # Overall statistics
    mean_error = residuals.mean()
    abs_errors = np.abs(residuals)
    
    # Bias detection
    overestimation_rate = (residuals < 0).sum() / len(residuals)
    underestimation_rate = (residuals > 0).sum() / len(residuals)
    
    # Error by grade range
    low_performers = y_true <= 10
    high_performers = y_true > 10
    
    mae_low = abs_errors[low_performers].mean() if low_performers.any() else 0
    mae_high = abs_errors[high_performers].mean() if high_performers.any() else 0
    
    # Zero grades
    zero_grades = y_true == 0
    if zero_grades.any():
        mae_zeros = abs_errors[zero_grades].mean()
        pred_for_zeros = y_pred[zero_grades]
    else:
        mae_zeros = None
        pred_for_zeros = None
    
    analysis = {
        'mean_error': mean_error,
        'mean_abs_error': abs_errors.mean(),
        'overestimation_rate': overestimation_rate,
        'underestimation_rate': underestimation_rate,
        'mae_low_performers': mae_low,
        'mae_high_performers': mae_high,
        'mae_zeros': mae_zeros,
        'predictions_for_zeros': pred_for_zeros
    }
    
    if label:
        print(f'\n{label} Error Analysis:')
        print(f'  Mean error (bias): {mean_error:.3f}')
        if mean_error > 0.1:
            print(f'    → Systematic UNDERESTIMATION (predicts too low)')
        elif mean_error < -0.1:
            print(f'    → Systematic OVERESTIMATION (predicts too high)')
        else:
            print(f'    → No significant bias')
        
        print(f'  Overestimation rate: {overestimation_rate:.1%}')
        print(f'  Underestimation rate: {underestimation_rate:.1%}')
        print(f'  MAE for low performers (≤10): {mae_low:.3f}')
        print(f'  MAE for high performers (>10): {mae_high:.3f}')
        
        if mae_zeros is not None:
            print(f'  MAE for zero grades: {mae_zeros:.3f}')
            print(f'  Mean prediction for zeros: {pred_for_zeros.mean():.3f}')
    
    return analysis


def run_tuning_experiments():
    """
    Run hyperparameter tuning for all 4 best models.
    """
    print('='*60)
    print('STAGE 5: HYPERPARAMETER TUNING')
    print('='*60)
    
    # Setup paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    data_dir = os.path.join(project_root, 'data', 'raw')
    models_dir = os.path.join(project_root, 'models')
    
    math_path = os.path.join(data_dir, 'student-mat.csv')
    por_path = os.path.join(data_dir, 'student-por.csv')
    
    # Store all results
    all_results = []
    
    # Experiment 1: Math Config A - RandomForest
    print('\n' + '='*60)
    print('EXPERIMENT 1: Math Config A - RandomForest')
    print('='*60)
    
    df = load_dataset(math_path)
    X, y = split_features_target(df, include_grades=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    result1 = tune_model(
        'RandomForest',
        RandomForestRegressor(random_state=42),
        X_train, y_train, X_test, y_test,
        include_grades=True,
        n_iter=50,
        cv=5,
        random_state=42
    )
    
    # Error analysis
    analyze_errors(y_test, result1['y_pred_test'], 'Math Config A')
    
    # Save model
    model_path = os.path.join(models_dir, 'tuned_model_math_config_a.pkl')
    joblib.dump(result1['best_estimator'], model_path)
    print(f'\n✅ Saved tuned model to: {model_path}')
    
    all_results.append({
        'experiment': 'Math Config A',
        'model': 'RandomForest',
        'result': result1
    })
    
    # Experiment 2: Math Config B - RandomForest
    print('\n' + '='*60)
    print('EXPERIMENT 2: Math Config B - RandomForest')
    print('='*60)
    
    X, y = split_features_target(df, include_grades=False)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    result2 = tune_model(
        'RandomForest',
        RandomForestRegressor(random_state=42),
        X_train, y_train, X_test, y_test,
        include_grades=False,
        n_iter=50,
        cv=5,
        random_state=42
    )
    
    analyze_errors(y_test, result2['y_pred_test'], 'Math Config B')
    
    model_path = os.path.join(models_dir, 'tuned_model_math_config_b.pkl')
    joblib.dump(result2['best_estimator'], model_path)
    print(f'\n✅ Saved tuned model to: {model_path}')
    
    all_results.append({
        'experiment': 'Math Config B',
        'model': 'RandomForest',
        'result': result2
    })
    
    # Experiment 3: Portuguese Config A - Ridge
    print('\n' + '='*60)
    print('EXPERIMENT 3: Portuguese Config A - Ridge')
    print('='*60)
    
    df = load_dataset(por_path)
    X, y = split_features_target(df, include_grades=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    result3 = tune_model(
        'Ridge',
        Ridge(random_state=42),
        X_train, y_train, X_test, y_test,
        include_grades=True,
        cv=5,
        random_state=42,
        use_grid=True  # Ridge has small param space
    )
    
    analyze_errors(y_test, result3['y_pred_test'], 'Portuguese Config A')
    
    model_path = os.path.join(models_dir, 'tuned_model_por_config_a.pkl')
    joblib.dump(result3['best_estimator'], model_path)
    print(f'\n✅ Saved tuned model to: {model_path}')
    
    all_results.append({
        'experiment': 'Portuguese Config A',
        'model': 'Ridge',
        'result': result3
    })
    
    # Experiment 4: Portuguese Config B - GradientBoosting
    print('\n' + '='*60)
    print('EXPERIMENT 4: Portuguese Config B - GradientBoosting')
    print('='*60)
    
    X, y = split_features_target(df, include_grades=False)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    result4 = tune_model(
        'GradientBoosting',
        GradientBoostingRegressor(random_state=42),
        X_train, y_train, X_test, y_test,
        include_grades=False,
        n_iter=50,
        cv=5,
        random_state=42
    )
    
    analyze_errors(y_test, result4['y_pred_test'], 'Portuguese Config B')
    
    model_path = os.path.join(models_dir, 'tuned_model_por_config_b.pkl')
    joblib.dump(result4['best_estimator'], model_path)
    print(f'\n✅ Saved tuned model to: {model_path}')
    
    all_results.append({
        'experiment': 'Portuguese Config B',
        'model': 'GradientBoosting',
        'result': result4
    })
    
    # Create comparison dataframe
    comparison_rows = []
    for item in all_results:
        exp = item['experiment']
        model = item['model']
        res = item['result']
        
        row = {
            'Experiment': exp,
            'Model': model,
            'Best_Params': str(res['best_params']),
            'CV_R2_mean': res['cv_results']['mean_cv_score'],
            'CV_R2_std': res['cv_results']['std_cv_score'],
            'CV_MAE_mean': res['cv_results']['mean_cv_mae'],
            'CV_MAE_std': res['cv_results']['std_cv_mae'],
            'CV_RMSE_mean': res['cv_results']['mean_cv_rmse'],
            'CV_RMSE_std': res['cv_results']['std_cv_rmse'],
            'Train_R2': res['train_metrics']['R2'],
            'Train_MAE': res['train_metrics']['MAE'],
            'Train_RMSE': res['train_metrics']['RMSE'],
            'Test_R2': res['test_metrics']['R2'],
            'Test_MAE': res['test_metrics']['MAE'],
            'Test_RMSE': res['test_metrics']['RMSE']
        }
        comparison_rows.append(row)
    
    comparison_df = pd.DataFrame(comparison_rows)
    
    # Save results
    results_path = os.path.join(project_root, 'reports', 'tuned_model_comparison.csv')
    comparison_df.to_csv(results_path, index=False)
    print(f'\n✅ Saved results to: {results_path}')
    
    # Print summary
    print('\n' + '='*60)
    print('TUNING COMPLETE')
    print('='*60)
    print('\nTuned Model Summary:')
    for _, row in comparison_df.iterrows():
        print(f"\n{row['Experiment']}:")
        print(f"  Test R²: {row['Test_R2']:.4f}")
        print(f"  Test MAE: {row['Test_MAE']:.4f}")
        print(f"  Test RMSE: {row['Test_RMSE']:.4f}")
    
    return all_results, comparison_df


if __name__ == '__main__':
    run_tuning_experiments()
