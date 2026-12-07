"""
Stage 4: Model Training and Evaluation

This module handles:
1. Training multiple regression models
2. Cross-validation on training set
3. Evaluation on test set
4. Model comparison and selection
5. Saving trained models

Models trained:
- DummyRegressor (baseline)
- LinearRegression
- Ridge
- RandomForestRegressor
- GradientBoostingRegressor

Metrics calculated:
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- R² (R-squared / Coefficient of Determination)
"""

import pandas as pd
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score, cross_validate
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
import joblib
import os
import sys

# Import from data_processing
sys.path.insert(0, os.path.dirname(__file__))
from data_processing import (
    load_dataset,
    split_features_target,
    create_preprocessor,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    GRADE_FEATURES,
    TARGET
)


def get_models(random_state=42):
    """
    Define regression models to train.
    
    Args:
        random_state: Random seed for reproducibility
    
    Returns:
        Dictionary of model name -> model instance
    """
    models = {
        'DummyRegressor': DummyRegressor(strategy='mean'),
        'LinearRegression': LinearRegression(),
        'Ridge': Ridge(alpha=1.0, random_state=random_state),
        'RandomForest': RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1
        ),
        'GradientBoosting': GradientBoostingRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=random_state
        )
    }
    return models


def create_pipeline(preprocessor, model):
    """
    Create a full pipeline with preprocessing and model.
    
    Args:
        preprocessor: Fitted ColumnTransformer from data_processing
        model: Scikit-learn regression model
    
    Returns:
        Pipeline object
    """
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])
    return pipeline


def calculate_metrics(y_true, y_pred):
    """
    Calculate regression metrics.
    
    Metrics:
    - MAE: Mean of absolute differences (lower is better)
    - RMSE: Root mean squared error (penalizes large errors, lower is better)
    - R²: Proportion of variance explained (higher is better, 1.0 = perfect)
    
    Args:
        y_true: True target values
        y_pred: Predicted target values
    
    Returns:
        Dictionary of metric name -> value
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    return {
        'MAE': mae,
        'RMSE': rmse,
        'R2': r2
    }


def cross_validate_model(pipeline, X, y, cv=5, random_state=42):
    """
    Perform k-fold cross-validation on training set.
    
    Args:
        pipeline: Scikit-learn Pipeline
        X: Training features (raw, before preprocessing)
        y: Training target
        cv: Number of cross-validation folds
        random_state: Random seed
    
    Returns:
        Dictionary with mean and std of each metric
    """
    # Cross-validation scoring
    scoring = {
        'neg_mae': 'neg_mean_absolute_error',
        'neg_rmse': 'neg_root_mean_squared_error',
        'r2': 'r2'
    }
    
    cv_results = cross_validate(
        pipeline, X, y,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
        n_jobs=-1
    )
    
    # Convert negative scores to positive
    mae_scores = -cv_results['test_neg_mae']
    rmse_scores = -cv_results['test_neg_rmse']
    r2_scores = cv_results['test_r2']
    
    results = {
        'MAE_mean': mae_scores.mean(),
        'MAE_std': mae_scores.std(),
        'RMSE_mean': rmse_scores.mean(),
        'RMSE_std': rmse_scores.std(),
        'R2_mean': r2_scores.mean(),
        'R2_std': r2_scores.std()
    }
    
    return results


def train_and_evaluate_model(model_name, model, X_train, y_train, X_test, y_test,
                             include_grades=True, cv=5, random_state=42):
    """
    Train a single model and evaluate it.
    
    Steps:
    1. Create preprocessing + model pipeline
    2. Cross-validate on training set
    3. Train on full training set
    4. Evaluate on test set
    
    Args:
        model_name: Name of the model (for logging)
        model: Scikit-learn model instance
        X_train: Training features (raw DataFrame)
        y_train: Training target
        X_test: Test features (raw DataFrame)
        y_test: Test target
        include_grades: Whether to include G1/G2 in features
        cv: Number of cross-validation folds
        random_state: Random seed
    
    Returns:
        Dictionary with:
        - model_name: Name of model
        - cv_results: Cross-validation metrics
        - test_results: Test set metrics
        - pipeline: Trained pipeline
        - y_pred_train: Training predictions
        - y_pred_test: Test predictions
    """
    # Create preprocessor (not fitted yet)
    preprocessor = create_preprocessor(include_grades=include_grades)
    
    # Create pipeline
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])
    
    # Cross-validation on training set
    print(f'   Cross-validating {model_name}...')
    cv_results = cross_validate_model(pipeline, X_train, y_train, cv=cv, random_state=random_state)
    
    # Train on full training set
    print(f'   Training {model_name}...')
    pipeline.fit(X_train, y_train)
    
    # Predictions
    y_pred_train = pipeline.predict(X_train)
    y_pred_test = pipeline.predict(X_test)
    
    # Evaluate on test set
    test_results = calculate_metrics(y_test, y_pred_test)
    
    # Also get training metrics (to check for overfitting)
    train_results = calculate_metrics(y_train, y_pred_train)
    
    return {
        'model_name': model_name,
        'cv_results': cv_results,
        'test_results': test_results,
        'train_results': train_results,
        'pipeline': pipeline,
        'y_pred_train': y_pred_train,
        'y_pred_test': y_pred_test
    }


def train_all_models(dataset_path, include_grades=True, test_size=0.2, 
                     cv=5, random_state=42):
    """
    Train all models on a dataset configuration.
    
    Args:
        dataset_path: Path to CSV file
        include_grades: Whether to include G1/G2 features
        test_size: Test set proportion
        cv: Number of CV folds
        random_state: Random seed
    
    Returns:
        Dictionary with:
        - results: List of result dictionaries (one per model)
        - X_train, X_test, y_train, y_test: Data splits
    """
    # Load data
    print(f'Loading data from {os.path.basename(dataset_path)}...')
    df = load_dataset(dataset_path)
    
    # Split features and target
    X, y = split_features_target(df, include_grades=include_grades)
    
    # Train/test split
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f'Train: {X_train.shape[0]} samples, Test: {X_test.shape[0]} samples')
    print(f'Features: {X_train.shape[1]} (include_grades={include_grades})')
    
    # Get models
    models = get_models(random_state=random_state)
    
    # Train each model
    results = []
    for model_name, model in models.items():
        print(f'\n{model_name}:')
        result = train_and_evaluate_model(
            model_name, model,
            X_train, y_train,
            X_test, y_test,
            include_grades=include_grades,
            cv=cv,
            random_state=random_state
        )
        results.append(result)
        
        # Print test results
        print(f'   Test MAE:  {result["test_results"]["MAE"]:.4f}')
        print(f'   Test RMSE: {result["test_results"]["RMSE"]:.4f}')
        print(f'   Test R²:   {result["test_results"]["R2"]:.4f}')
    
    return {
        'results': results,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test
    }


def save_model(pipeline, filepath):
    """
    Save trained model pipeline to disk.
    
    Args:
        pipeline: Trained Pipeline
        filepath: Path to save (should end in .pkl)
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(pipeline, filepath)
    print(f'✅ Saved model to: {filepath}')


def load_model(filepath):
    """
    Load trained model from disk.
    
    Args:
        filepath: Path to saved model
    
    Returns:
        Loaded Pipeline
    """
    return joblib.load(filepath)


def get_best_model(results):
    """
    Find best model based on test R² score.
    
    Args:
        results: List of result dictionaries
    
    Returns:
        Best result dictionary
    """
    best = max(results, key=lambda r: r['test_results']['R2'])
    return best


def create_results_dataframe(results, subject, config):
    """
    Create a DataFrame summarizing all model results.
    
    Args:
        results: List of result dictionaries
        subject: 'Math' or 'Portuguese'
        config: 'A' (with grades) or 'B' (without grades)
    
    Returns:
        pandas DataFrame
    """
    rows = []
    for r in results:
        row = {
            'Subject': subject,
            'Config': config,
            'Model': r['model_name'],
            'CV_MAE_mean': r['cv_results']['MAE_mean'],
            'CV_MAE_std': r['cv_results']['MAE_std'],
            'CV_RMSE_mean': r['cv_results']['RMSE_mean'],
            'CV_RMSE_std': r['cv_results']['RMSE_std'],
            'CV_R2_mean': r['cv_results']['R2_mean'],
            'CV_R2_std': r['cv_results']['R2_std'],
            'Train_MAE': r['train_results']['MAE'],
            'Train_RMSE': r['train_results']['RMSE'],
            'Train_R2': r['train_results']['R2'],
            'Test_MAE': r['test_results']['MAE'],
            'Test_RMSE': r['test_results']['RMSE'],
            'Test_R2': r['test_results']['R2']
        }
        rows.append(row)
    
    return pd.DataFrame(rows)


def main():
    """
    Train models on all four experiments:
    1. Math with G1/G2 (Config A)
    2. Math without G1/G2 (Config B)
    3. Portuguese with G1/G2 (Config A)
    4. Portuguese without G1/G2 (Config B)
    """
    print('='*60)
    print('STAGE 4: MODEL TRAINING AND EVALUATION')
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
    
    # Experiment 1: Math with G1/G2
    print('\n' + '='*60)
    print('EXPERIMENT 1: Math Dataset, Configuration A (with G1, G2)')
    print('='*60)
    exp1 = train_all_models(math_path, include_grades=True, random_state=42)
    df1 = create_results_dataframe(exp1['results'], 'Math', 'A')
    all_results.append(df1)
    
    # Save best model
    best1 = get_best_model(exp1['results'])
    save_model(best1['pipeline'], 
               os.path.join(models_dir, 'best_model_math_config_a.pkl'))
    
    # Experiment 2: Math without G1/G2
    print('\n' + '='*60)
    print('EXPERIMENT 2: Math Dataset, Configuration B (without G1, G2)')
    print('='*60)
    exp2 = train_all_models(math_path, include_grades=False, random_state=42)
    df2 = create_results_dataframe(exp2['results'], 'Math', 'B')
    all_results.append(df2)
    
    # Save best model
    best2 = get_best_model(exp2['results'])
    save_model(best2['pipeline'],
               os.path.join(models_dir, 'best_model_math_config_b.pkl'))
    
    # Experiment 3: Portuguese with G1/G2
    print('\n' + '='*60)
    print('EXPERIMENT 3: Portuguese Dataset, Configuration A (with G1, G2)')
    print('='*60)
    exp3 = train_all_models(por_path, include_grades=True, random_state=42)
    df3 = create_results_dataframe(exp3['results'], 'Portuguese', 'A')
    all_results.append(df3)
    
    # Save best model
    best3 = get_best_model(exp3['results'])
    save_model(best3['pipeline'],
               os.path.join(models_dir, 'best_model_por_config_a.pkl'))
    
    # Experiment 4: Portuguese without G1/G2
    print('\n' + '='*60)
    print('EXPERIMENT 4: Portuguese Dataset, Configuration B (without G1, G2)')
    print('='*60)
    exp4 = train_all_models(por_path, include_grades=False, random_state=42)
    df4 = create_results_dataframe(exp4['results'], 'Portuguese', 'B')
    all_results.append(df4)
    
    # Save best model
    best4 = get_best_model(exp4['results'])
    save_model(best4['pipeline'],
               os.path.join(models_dir, 'best_model_por_config_b.pkl'))
    
    # Combine all results
    results_df = pd.concat(all_results, ignore_index=True)
    
    # Save to CSV
    results_path = os.path.join(project_root, 'reports', 'model_comparison.csv')
    results_df.to_csv(results_path, index=False)
    print(f'\n✅ Saved results to: {results_path}')
    
    # Print summary
    print('\n' + '='*60)
    print('TRAINING COMPLETE')
    print('='*60)
    print(f'\nBest models:')
    print(f'  Math Config A:   {best1["model_name"]} (R²={best1["test_results"]["R2"]:.4f})')
    print(f'  Math Config B:   {best2["model_name"]} (R²={best2["test_results"]["R2"]:.4f})')
    print(f'  Portuguese Config A: {best3["model_name"]} (R²={best3["test_results"]["R2"]:.4f})')
    print(f'  Portuguese Config B: {best4["model_name"]} (R²={best4["test_results"]["R2"]:.4f})')
    
    return {
        'exp1': exp1,
        'exp2': exp2,
        'exp3': exp3,
        'exp4': exp4,
        'results_df': results_df
    }


if __name__ == '__main__':
    main()
