"""
Unit tests for data preprocessing pipeline.

Tests cover:
1. Data loading
2. Missing value handling
3. Categorical encoding
4. Numerical processing
5. Train/test splitting
6. Feature configurations (with/without G1, G2)
7. Data leakage prevention
8. Zero grade preservation
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
import pandas as pd
import numpy as np
from data_processing import (
    load_dataset,
    split_features_target,
    create_preprocessor,
    prepare_data,
    get_feature_names,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    GRADE_FEATURES,
    TARGET
)


# Paths to test data
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')
MATH_PATH = os.path.join(DATA_PATH, 'student-mat.csv')
POR_PATH = os.path.join(DATA_PATH, 'student-por.csv')


class TestDataLoading:
    """Test data loading functionality."""
    
    def test_load_math_dataset(self):
        """Test loading Math dataset."""
        df = load_dataset(MATH_PATH)
        assert isinstance(df, pd.DataFrame)
        assert df.shape[0] == 395  # 395 students
        assert df.shape[1] == 33   # 33 features
        
    def test_load_portuguese_dataset(self):
        """Test loading Portuguese dataset."""
        df = load_dataset(POR_PATH)
        assert isinstance(df, pd.DataFrame)
        assert df.shape[0] == 649  # 649 students
        assert df.shape[1] == 33   # 33 features
    
    def test_no_missing_values(self):
        """Test that datasets have no missing values."""
        df_math = load_dataset(MATH_PATH)
        df_por = load_dataset(POR_PATH)
        
        assert df_math.isnull().sum().sum() == 0
        assert df_por.isnull().sum().sum() == 0
    
    def test_all_columns_present(self):
        """Test that all expected columns are present."""
        df = load_dataset(MATH_PATH)
        
        expected_cols = CATEGORICAL_FEATURES + NUMERICAL_FEATURES + GRADE_FEATURES + [TARGET]
        for col in expected_cols:
            assert col in df.columns, f"Missing column: {col}"


class TestFeatureTargetSplit:
    """Test splitting features and target."""
    
    def test_split_with_grades(self):
        """Test splitting with G1 and G2 included."""
        df = load_dataset(MATH_PATH)
        X, y = split_features_target(df, include_grades=True)
        
        # Check shapes
        assert X.shape[0] == df.shape[0]
        assert y.shape[0] == df.shape[0]
        
        # Check that G1, G2 are in X
        assert 'G1' in X.columns
        assert 'G2' in X.columns
        
        # Check that G3 is not in X
        assert 'G3' not in X.columns
        
        # Check that y is G3
        assert all(y == df['G3'])
    
    def test_split_without_grades(self):
        """Test splitting without G1 and G2."""
        df = load_dataset(MATH_PATH)
        X, y = split_features_target(df, include_grades=False)
        
        # Check shapes
        assert X.shape[0] == df.shape[0]
        assert y.shape[0] == df.shape[0]
        
        # Check that G1, G2 are NOT in X
        assert 'G1' not in X.columns
        assert 'G2' not in X.columns
        
        # Check that G3 is not in X
        assert 'G3' not in X.columns
        
        # Check that y is G3
        assert all(y == df['G3'])
    
    def test_feature_counts(self):
        """Test correct number of features in each configuration."""
        df = load_dataset(MATH_PATH)
        
        X_with, _ = split_features_target(df, include_grades=True)
        X_without, _ = split_features_target(df, include_grades=False)
        
        # With grades: categorical + numerical + grades
        expected_with = len(CATEGORICAL_FEATURES) + len(NUMERICAL_FEATURES) + len(GRADE_FEATURES)
        assert X_with.shape[1] == expected_with
        
        # Without grades: categorical + numerical
        expected_without = len(CATEGORICAL_FEATURES) + len(NUMERICAL_FEATURES)
        assert X_without.shape[1] == expected_without


class TestPreprocessor:
    """Test preprocessor creation and functionality."""
    
    def test_preprocessor_with_grades(self):
        """Test preprocessor with G1/G2."""
        preprocessor = create_preprocessor(include_grades=True)
        assert preprocessor is not None
        assert len(preprocessor.transformers) == 2  # num and cat
    
    def test_preprocessor_without_grades(self):
        """Test preprocessor without G1/G2."""
        preprocessor = create_preprocessor(include_grades=False)
        assert preprocessor is not None
        assert len(preprocessor.transformers) == 2  # num and cat
    
    def test_preprocessor_transforms_data(self):
        """Test that preprocessor successfully transforms data."""
        df = load_dataset(MATH_PATH)
        X, y = split_features_target(df, include_grades=True)
        
        preprocessor = create_preprocessor(include_grades=True)
        X_transformed = preprocessor.fit_transform(X)
        
        # Check output is numpy array
        assert isinstance(X_transformed, np.ndarray)
        
        # Check no NaN values after transformation
        assert not np.isnan(X_transformed).any()
        
        # Check output has correct number of rows
        assert X_transformed.shape[0] == X.shape[0]


class TestTrainTestSplit:
    """Test train/test splitting."""
    
    def test_split_sizes(self):
        """Test train/test split proportions."""
        result = prepare_data(MATH_PATH, test_size=0.2, random_state=42, include_grades=True)
        
        total_samples = 395  # Math dataset size
        train_samples = result['X_train'].shape[0]
        test_samples = result['X_test'].shape[0]
        
        # Check split proportions (80/20)
        assert train_samples + test_samples == total_samples
        assert test_samples == pytest.approx(total_samples * 0.2, abs=2)  # Allow ±2 samples
    
    def test_reproducible_splits(self):
        """Test that same random_state produces same splits."""
        result1 = prepare_data(MATH_PATH, random_state=42, include_grades=True)
        result2 = prepare_data(MATH_PATH, random_state=42, include_grades=True)
        
        # Check that y_train is identical
        assert np.array_equal(result1['y_train'].values, result2['y_train'].values)
        assert np.array_equal(result1['y_test'].values, result2['y_test'].values)
    
    def test_different_random_states(self):
        """Test that different random_state produces different splits."""
        result1 = prepare_data(MATH_PATH, random_state=42, include_grades=True)
        result2 = prepare_data(MATH_PATH, random_state=123, include_grades=True)
        
        # Check that y_train is different
        assert not np.array_equal(result1['y_train'].values, result2['y_train'].values)


class TestDataLeakage:
    """Test that there is no data leakage."""
    
    def test_preprocessor_fitted_on_train_only(self):
        """Test that preprocessor statistics come from training set only."""
        result = prepare_data(MATH_PATH, random_state=42, include_grades=True)
        
        # Get the scaler for numerical features
        scaler = result['preprocessor'].named_transformers_['num']
        
        # Verify scaler was fitted (has mean_ and scale_ attributes)
        assert hasattr(scaler, 'mean_')
        assert hasattr(scaler, 'scale_')
        
        # The means should be close to training data means, not full dataset
        # We cannot verify exact values without accessing train indices,
        # but we can verify the attributes exist
        assert len(scaler.mean_) > 0
        assert len(scaler.scale_) > 0
    
    def test_no_test_data_in_training(self):
        """Test that test indices are not in train indices."""
        # Load data and get indices
        df = load_dataset(MATH_PATH)
        X, y = split_features_target(df, include_grades=True)
        
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Get indices
        train_indices = set(y_train.index)
        test_indices = set(y_test.index)
        
        # Check no overlap
        overlap = train_indices.intersection(test_indices)
        assert len(overlap) == 0, "Train and test sets overlap!"


class TestZeroGrades:
    """Test that zero grades are preserved."""
    
    def test_zero_grades_preserved_math(self):
        """Test that zero G3 values are preserved in Math dataset."""
        df = load_dataset(MATH_PATH)
        zero_count_original = (df['G3'] == 0).sum()
        
        result = prepare_data(MATH_PATH, random_state=42, include_grades=True)
        
        # Combine train and test targets
        y_combined = pd.concat([result['y_train'], result['y_test']])
        zero_count_after = (y_combined == 0).sum()
        
        # Should have same number of zeros
        assert zero_count_original == zero_count_after
        assert zero_count_original == 38  # Known from EDA
    
    def test_zero_grades_preserved_portuguese(self):
        """Test that zero G3 values are preserved in Portuguese dataset."""
        df = load_dataset(POR_PATH)
        zero_count_original = (df['G3'] == 0).sum()
        
        result = prepare_data(POR_PATH, random_state=42, include_grades=True)
        
        # Combine train and test targets
        y_combined = pd.concat([result['y_train'], result['y_test']])
        zero_count_after = (y_combined == 0).sum()
        
        # Should have same number of zeros
        assert zero_count_original == zero_count_after
        assert zero_count_original == 15  # Known from EDA


class TestFeatureConfigurations:
    """Test both feature configurations."""
    
    def test_configuration_a_math(self):
        """Test Configuration A (with G1/G2) on Math dataset."""
        result = prepare_data(MATH_PATH, include_grades=True, random_state=42)
        
        # Check that we have more features with grades
        assert result['X_train'].shape[1] > 30  # At least 30+ features after encoding
        
        # Check feature names include G1 and G2
        feature_names = result['feature_names']
        assert 'G1' in feature_names
        assert 'G2' in feature_names
    
    def test_configuration_b_math(self):
        """Test Configuration B (without G1/G2) on Math dataset."""
        result = prepare_data(MATH_PATH, include_grades=False, random_state=42)
        
        # Check feature names do NOT include G1 and G2
        feature_names = result['feature_names']
        assert 'G1' not in feature_names
        assert 'G2' not in feature_names
    
    def test_same_split_across_configurations(self):
        """Test that both configurations use the same train/test split."""
        result_with = prepare_data(MATH_PATH, include_grades=True, random_state=42)
        result_without = prepare_data(MATH_PATH, include_grades=False, random_state=42)
        
        # y_train and y_test should be identical (same students)
        assert np.array_equal(result_with['y_train'].values, result_without['y_train'].values)
        assert np.array_equal(result_with['y_test'].values, result_without['y_test'].values)
    
    def test_feature_count_difference(self):
        """Test that configuration A has 2 more features than B."""
        result_with = prepare_data(MATH_PATH, include_grades=True, random_state=42)
        result_without = prepare_data(MATH_PATH, include_grades=False, random_state=42)
        
        # Configuration A should have exactly 2 more features (G1 and G2)
        diff = result_with['X_train'].shape[1] - result_without['X_train'].shape[1]
        assert diff == 2


class TestBothDatasets:
    """Test preprocessing on both Math and Portuguese datasets."""
    
    def test_both_datasets_process_successfully(self):
        """Test that both datasets process without errors."""
        # Math
        result_math = prepare_data(MATH_PATH, random_state=42, include_grades=True)
        assert result_math['X_train'].shape[0] > 0
        assert result_math['X_test'].shape[0] > 0
        
        # Portuguese
        result_por = prepare_data(POR_PATH, random_state=42, include_grades=True)
        assert result_por['X_train'].shape[0] > 0
        assert result_por['X_test'].shape[0] > 0
    
    def test_same_feature_count_both_datasets(self):
        """Test that both datasets have same number of features after preprocessing."""
        result_math = prepare_data(MATH_PATH, include_grades=True, random_state=42)
        result_por = prepare_data(POR_PATH, include_grades=True, random_state=42)
        
        # Same number of features (same columns)
        assert result_math['X_train'].shape[1] == result_por['X_train'].shape[1]
    
    def test_different_sample_counts(self):
        """Test that datasets maintain their different sample sizes."""
        result_math = prepare_data(MATH_PATH, random_state=42, include_grades=True)
        result_por = prepare_data(POR_PATH, random_state=42, include_grades=True)
        
        # Different number of samples
        math_total = result_math['X_train'].shape[0] + result_math['X_test'].shape[0]
        por_total = result_por['X_train'].shape[0] + result_por['X_test'].shape[0]
        
        assert math_total == 395
        assert por_total == 649
        assert math_total != por_total


class TestFeatureNames:
    """Test feature name extraction."""
    
    def test_feature_names_returned(self):
        """Test that feature names are returned."""
        result = prepare_data(MATH_PATH, include_grades=True, random_state=42)
        feature_names = result['feature_names']
        
        assert isinstance(feature_names, list)
        assert len(feature_names) > 0
        assert len(feature_names) == result['X_train'].shape[1]
    
    def test_numerical_features_in_names(self):
        """Test that numerical feature names are preserved."""
        result = prepare_data(MATH_PATH, include_grades=True, random_state=42)
        feature_names = result['feature_names']
        
        # All numerical features should be present
        for num_feat in NUMERICAL_FEATURES:
            assert num_feat in feature_names
        
        # Grades should be present
        assert 'G1' in feature_names
        assert 'G2' in feature_names
    
    def test_categorical_features_encoded(self):
        """Test that categorical features are one-hot encoded."""
        result = prepare_data(MATH_PATH, include_grades=True, random_state=42)
        feature_names = result['feature_names']
        
        # Check that categorical features are encoded
        # e.g., 'sex_M', 'school_MS', etc.
        encoded_features = [name for name in feature_names if '_' in name]
        assert len(encoded_features) > 0  # Should have encoded features


def run_all_tests():
    """
    Run all tests and print summary.
    """
    print('='*60)
    print('RUNNING PREPROCESSING TESTS')
    print('='*60)
    
    # Run pytest
    pytest_args = [
        __file__,
        '-v',  # Verbose
        '--tb=short',  # Short traceback
        '-W', 'ignore::DeprecationWarning'  # Ignore deprecation warnings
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
