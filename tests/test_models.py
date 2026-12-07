"""
Unit tests for model training and evaluation.

Tests cover:
1. Model training
2. Prediction shapes
3. Metric calculations
4. Model serialization
5. No NaN or infinite values
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
import joblib

from model_training import (
    get_models,
    create_pipeline,
    calculate_metrics,
    cross_validate_model,
    train_and_evaluate_model,
    get_best_model,
    load_model,
    save_model
)

from data_processing import (
    load_dataset,
    split_features_target,
    create_preprocessor
)

# Paths
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')
MATH_PATH = os.path.join(DATA_PATH, 'student-mat.csv')
MODELS_PATH = os.path.join(os.path.dirname(__file__), '..', 'models')


class TestModelDefinitions:
    """Test model definitions."""
    
    def test_get_models_returns_dict(self):
        """Test that get_models returns a dictionary."""
        models = get_models(random_state=42)
        assert isinstance(models, dict)
        assert len(models) == 5  # 5 models
    
    def test_all_models_present(self):
        """Test that all expected models are present."""
        models = get_models(random_state=42)
        expected = ['DummyRegressor', 'LinearRegression', 'Ridge', 
                   'RandomForest', 'GradientBoosting']
        for name in expected:
            assert name in models


class TestPipelineCreation:
    """Test pipeline creation."""
    
    def test_create_pipeline(self):
        """Test that create_pipeline returns a Pipeline."""
        preprocessor = create_preprocessor(include_grades=True)
        models = get_models(random_state=42)
        
        pipeline = create_pipeline(preprocessor, models['LinearRegression'])
        assert isinstance(pipeline, Pipeline)
        assert len(pipeline.steps) == 2
    
    def test_pipeline_has_preprocessor_and_model(self):
        """Test that pipeline has correct steps."""
        preprocessor = create_preprocessor(include_grades=True)
        models = get_models(random_state=42)
        
        pipeline = create_pipeline(preprocessor, models['Ridge'])
        step_names = [name for name, _ in pipeline.steps]
        assert 'preprocessor' in step_names
        assert 'model' in step_names


class TestMetricCalculation:
    """Test metric calculation."""
    
    def test_calculate_metrics_returns_dict(self):
        """Test that calculate_metrics returns correct structure."""
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([1.1, 2.2, 2.9, 4.1, 4.8])
        
        metrics = calculate_metrics(y_true, y_pred)
        
        assert isinstance(metrics, dict)
        assert 'MAE' in metrics
        assert 'RMSE' in metrics
        assert 'R2' in metrics
    
    def test_perfect_prediction_metrics(self):
        """Test metrics for perfect prediction."""
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([1, 2, 3, 4, 5])
        
        metrics = calculate_metrics(y_true, y_pred)
        
        assert metrics['MAE'] == pytest.approx(0.0, abs=1e-10)
        assert metrics['RMSE'] == pytest.approx(0.0, abs=1e-10)
        assert metrics['R2'] == pytest.approx(1.0, abs=1e-10)
    
    def test_metric_ranges(self):
        """Test that metrics are in expected ranges."""
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([1.5, 2.5, 3.5, 3.5, 5.5])
        
        metrics = calculate_metrics(y_true, y_pred)
        
        # MAE and RMSE should be positive
        assert metrics['MAE'] >= 0
        assert metrics['RMSE'] >= 0
        
        # R² can be negative, but usually between -inf and 1
        assert metrics['R2'] <= 1


class TestModelTraining:
    """Test model training."""
    
    def test_train_model_completes(self):
        """Test that model training completes without error."""
        df = load_dataset(MATH_PATH)
        X, y = split_features_target(df, include_grades=True)
        
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        models = get_models(random_state=42)
        result = train_and_evaluate_model(
            'LinearRegression', models['LinearRegression'],
            X_train, y_train, X_test, y_test,
            include_grades=True, cv=3, random_state=42
        )
        
        assert result is not None
        assert 'model_name' in result
        assert 'pipeline' in result
        assert isinstance(result['pipeline'], Pipeline)
    
    def test_trained_model_can_predict(self):
        """Test that trained model can make predictions."""
        df = load_dataset(MATH_PATH)
        X, y = split_features_target(df, include_grades=True)
        
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        models = get_models(random_state=42)
        result = train_and_evaluate_model(
            'Ridge', models['Ridge'],
            X_train, y_train, X_test, y_test,
            include_grades=True, cv=3, random_state=42
        )
        
        # Make predictions
        y_pred = result['pipeline'].predict(X_test)
        
        assert len(y_pred) == len(y_test)
        assert isinstance(y_pred, np.ndarray)


class TestPredictionQuality:
    """Test prediction quality."""
    
    def test_predictions_no_nan(self):
        """Test that predictions contain no NaN."""
        df = load_dataset(MATH_PATH)
        X, y = split_features_target(df, include_grades=True)
        
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        models = get_models(random_state=42)
        result = train_and_evaluate_model(
            'RandomForest', models['RandomForest'],
            X_train, y_train, X_test, y_test,
            include_grades=True, cv=3, random_state=42
        )
        
        y_pred = result['y_pred_test']
        assert not np.isnan(y_pred).any()
    
    def test_predictions_no_inf(self):
        """Test that predictions contain no infinite values."""
        df = load_dataset(MATH_PATH)
        X, y = split_features_target(df, include_grades=True)
        
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        models = get_models(random_state=42)
        result = train_and_evaluate_model(
            'GradientBoosting', models['GradientBoosting'],
            X_train, y_train, X_test, y_test,
            include_grades=True, cv=3, random_state=42
        )
        
        y_pred = result['y_pred_test']
        assert not np.isinf(y_pred).any()
    
    def test_predictions_in_reasonable_range(self):
        """Test that predictions are in reasonable range (0-20 for grades)."""
        df = load_dataset(MATH_PATH)
        X, y = split_features_target(df, include_grades=True)
        
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        models = get_models(random_state=42)
        result = train_and_evaluate_model(
            'LinearRegression', models['LinearRegression'],
            X_train, y_train, X_test, y_test,
            include_grades=True, cv=3, random_state=42
        )
        
        y_pred = result['y_pred_test']
        
        # Predictions should be reasonably close to grade range (0-20)
        # Allow some margin for extreme predictions
        assert y_pred.min() >= -5  # Some underprediction allowed
        assert y_pred.max() <= 25  # Some overprediction allowed


class TestModelSerialization:
    """Test model saving and loading."""
    
    def test_save_and_load_model(self, tmp_path):
        """Test that models can be saved and loaded."""
        df = load_dataset(MATH_PATH)
        X, y = split_features_target(df, include_grades=True)
        
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        models = get_models(random_state=42)
        result = train_and_evaluate_model(
            'Ridge', models['Ridge'],
            X_train, y_train, X_test, y_test,
            include_grades=True, cv=3, random_state=42
        )
        
        # Save model
        model_path = tmp_path / "test_model.pkl"
        save_model(result['pipeline'], str(model_path))
        
        # Load model
        loaded_model = load_model(str(model_path))
        
        assert isinstance(loaded_model, Pipeline)
    
    def test_loaded_model_predictions_match(self, tmp_path):
        """Test that loaded model makes same predictions."""
        df = load_dataset(MATH_PATH)
        X, y = split_features_target(df, include_grades=True)
        
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        models = get_models(random_state=42)
        result = train_and_evaluate_model(
            'RandomForest', models['RandomForest'],
            X_train, y_train, X_test, y_test,
            include_grades=True, cv=3, random_state=42
        )
        
        # Original predictions
        y_pred_original = result['pipeline'].predict(X_test)
        
        # Save and load
        model_path = tmp_path / "test_model.pkl"
        save_model(result['pipeline'], str(model_path))
        loaded_model = load_model(str(model_path))
        
        # Loaded model predictions
        y_pred_loaded = loaded_model.predict(X_test)
        
        # Should be identical (within numerical precision)
        np.testing.assert_allclose(y_pred_original, y_pred_loaded, rtol=1e-10, atol=1e-10)


class TestBestModelSelection:
    """Test best model selection."""
    
    def test_get_best_model(self):
        """Test that get_best_model returns highest R² model."""
        # Create mock results
        results = [
            {'model_name': 'Model1', 'test_results': {'R2': 0.5}},
            {'model_name': 'Model2', 'test_results': {'R2': 0.8}},
            {'model_name': 'Model3', 'test_results': {'R2': 0.6}}
        ]
        
        best = get_best_model(results)
        assert best['model_name'] == 'Model2'
        assert best['test_results']['R2'] == 0.8


class TestSavedModels:
    """Test that saved models exist and work."""
    
    def test_best_models_exist(self):
        """Test that best model files exist."""
        expected_models = [
            'best_model_math_config_a.pkl',
            'best_model_math_config_b.pkl',
            'best_model_por_config_a.pkl',
            'best_model_por_config_b.pkl'
        ]
        
        for model_name in expected_models:
            model_path = os.path.join(MODELS_PATH, model_name)
            assert os.path.exists(model_path), f"Model {model_name} not found"
    
    def test_saved_models_can_load(self):
        """Test that all saved models can be loaded."""
        expected_models = [
            'best_model_math_config_a.pkl',
            'best_model_math_config_b.pkl',
            'best_model_por_config_a.pkl',
            'best_model_por_config_b.pkl'
        ]
        
        for model_name in expected_models:
            model_path = os.path.join(MODELS_PATH, model_name)
            model = load_model(model_path)
            assert isinstance(model, Pipeline)
    
    def test_saved_models_can_predict(self):
        """Test that saved models can make predictions."""
        # Load Math Config A model
        model = load_model(os.path.join(MODELS_PATH, 'best_model_math_config_a.pkl'))
        
        # Load test data
        df = load_dataset(MATH_PATH)
        X, y = split_features_target(df, include_grades=True)
        
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        assert len(y_pred) == len(X_test)
        assert not np.isnan(y_pred).any()
        assert not np.isinf(y_pred).any()


def run_all_tests():
    """
    Run all tests and print summary.
    """
    print('='*60)
    print('RUNNING MODEL TESTS')
    print('='*60)
    
    # Run pytest
    pytest_args = [
        __file__,
        '-v',
        '--tb=short',
        '-W', 'ignore::DeprecationWarning'
    ]
    
    exit_code = pytest.main(pytest_args)
    
    if exit_code == 0:
        print('\n' + '='*60)
        print('✅ ALL TESTS PASSED')
        print('='*60)
    else:
        print('\n' + '='*60)
        print('❌ SOME TESTS FAILED')
        print('='*60)
    
    return exit_code


if __name__ == '__main__':
    run_all_tests()
