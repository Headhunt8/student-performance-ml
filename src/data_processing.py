"""
Stage 3: Data Preprocessing Pipeline

This module handles:
1. Train/test splitting with reproducible random state
2. Categorical feature encoding (OneHotEncoder)
3. Numerical feature standardization (StandardScaler)
4. Two feature configurations: with G1/G2 and without G1/G2

Key principles:
- No data leakage: fit transformers only on training data
- Preserve original data
- Reusable for inference (API deployment)
- Keep zero grades (not missing values)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import os


# Column definitions based on UCI Student Performance dataset
CATEGORICAL_FEATURES = [
    'school',      # School (GP or MS)
    'sex',         # Student's sex (F or M)
    'address',     # Home address type (U=urban, R=rural)
    'famsize',     # Family size (LE3: <=3, GT3: >3)
    'Pstatus',     # Parent's cohabitation status (T=together, A=apart)
    'Mjob',        # Mother's job
    'Fjob',        # Father's job
    'reason',      # Reason to choose this school
    'guardian',    # Student's guardian
    'schoolsup',   # Extra educational support (yes/no)
    'famsup',      # Family educational support (yes/no)
    'paid',        # Extra paid classes (yes/no)
    'activities',  # Extra-curricular activities (yes/no)
    'nursery',     # Attended nursery school (yes/no)
    'higher',      # Wants higher education (yes/no)
    'internet',    # Internet access at home (yes/no)
    'romantic'     # In a romantic relationship (yes/no)
]

NUMERICAL_FEATURES = [
    'age',         # Student's age (15-22)
    'Medu',        # Mother's education (0-4)
    'Fedu',        # Father's education (0-4)
    'traveltime',  # Home to school travel time (1-4)
    'studytime',   # Weekly study time (1-4)
    'failures',    # Number of past class failures (0-4)
    'famrel',      # Quality of family relationships (1-5)
    'freetime',    # Free time after school (1-5)
    'goout',       # Going out with friends (1-5)
    'Dalc',        # Workday alcohol consumption (1-5)
    'Walc',        # Weekend alcohol consumption (1-5)
    'health',      # Current health status (1-5)
    'absences'     # Number of school absences (0-93)
]

# Past grade features (optional depending on configuration)
GRADE_FEATURES = ['G1', 'G2']

# Target variable
TARGET = 'G3'


def load_dataset(filepath):
    """
    Load UCI Student Performance dataset.
    
    Args:
        filepath: Path to CSV file (semicolon-separated)
    
    Returns:
        pandas DataFrame
    """
    df = pd.read_csv(filepath, sep=';')
    return df


def split_features_target(df, include_grades=True):
    """
    Split DataFrame into features (X) and target (y).
    
    Args:
        df: Input DataFrame
        include_grades: If True, include G1 and G2; if False, exclude them
    
    Returns:
        X: Features DataFrame
        y: Target Series (G3)
    """
    if include_grades:
        feature_cols = CATEGORICAL_FEATURES + NUMERICAL_FEATURES + GRADE_FEATURES
    else:
        feature_cols = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
    
    X = df[feature_cols].copy()
    y = df[TARGET].copy()
    
    return X, y


def create_preprocessor(include_grades=True):
    """
    Create preprocessing pipeline using ColumnTransformer.
    
    Transformations:
    - Categorical features: OneHotEncoder (drop='first' to avoid multicollinearity)
    - Numerical features: StandardScaler (zero mean, unit variance)
    - Grade features: StandardScaler (if include_grades=True)
    
    Args:
        include_grades: If True, include G1/G2 in numerical features
    
    Returns:
        ColumnTransformer pipeline
    """
    # Define numerical features based on configuration
    if include_grades:
        numerical_features = NUMERICAL_FEATURES + GRADE_FEATURES
    else:
        numerical_features = NUMERICAL_FEATURES
    
    # Create preprocessing steps
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'),
             CATEGORICAL_FEATURES)
        ],
        remainder='drop'  # Drop any other columns
    )
    
    return preprocessor


def prepare_data(filepath, test_size=0.2, random_state=42, include_grades=True):
    """
    Complete preprocessing pipeline for one dataset.
    
    Steps:
    1. Load data
    2. Split features and target
    3. Train/test split (stratification not used to preserve distribution)
    4. Create and fit preprocessor on training data only
    5. Transform both train and test sets
    
    Args:
        filepath: Path to CSV file
        test_size: Proportion of test set (default 0.2 = 20%)
        random_state: Random seed for reproducibility (default 42)
        include_grades: Include G1/G2 features (default True)
    
    Returns:
        Dictionary with:
        - X_train: Transformed training features
        - X_test: Transformed test features
        - y_train: Training target
        - y_test: Test target
        - preprocessor: Fitted preprocessor (for saving/reuse)
        - feature_names: Names of transformed features
    """
    # Load dataset
    df = load_dataset(filepath)
    
    # Split features and target
    X, y = split_features_target(df, include_grades=include_grades)
    
    # Train/test split
    # Note: We use the same random_state for both configurations to ensure
    # the same students are in train/test across configurations
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Create preprocessor
    preprocessor = create_preprocessor(include_grades=include_grades)
    
    # Fit on training data ONLY (avoid data leakage)
    X_train_transformed = preprocessor.fit_transform(X_train)
    
    # Transform test data using the fitted preprocessor
    X_test_transformed = preprocessor.transform(X_test)
    
    # Get feature names after transformation
    feature_names = get_feature_names(preprocessor, include_grades=include_grades)
    
    return {
        'X_train': X_train_transformed,
        'X_test': X_test_transformed,
        'y_train': y_train,
        'y_test': y_test,
        'preprocessor': preprocessor,
        'feature_names': feature_names,
        'original_shape': df.shape,
        'train_shape': (X_train.shape[0], X_train_transformed.shape[1]),
        'test_shape': (X_test.shape[0], X_test_transformed.shape[1])
    }


def get_feature_names(preprocessor, include_grades=True):
    """
    Extract feature names from fitted preprocessor.
    
    Args:
        preprocessor: Fitted ColumnTransformer
        include_grades: Whether G1/G2 were included
    
    Returns:
        List of feature names
    """
    feature_names = []
    
    # Numerical features (scaled)
    if include_grades:
        numerical_features = NUMERICAL_FEATURES + GRADE_FEATURES
    else:
        numerical_features = NUMERICAL_FEATURES
    
    feature_names.extend(numerical_features)
    
    # Categorical features (one-hot encoded)
    # OneHotEncoder with drop='first' creates n-1 columns per feature
    cat_encoder = preprocessor.named_transformers_['cat']
    cat_feature_names = cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES)
    feature_names.extend(cat_feature_names)
    
    return feature_names


def save_preprocessor(preprocessor, filepath):
    """
    Save fitted preprocessor to disk.
    
    Args:
        preprocessor: Fitted ColumnTransformer
        filepath: Path to save (should end in .pkl or .joblib)
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(preprocessor, filepath)
    print(f'✅ Saved preprocessor to: {filepath}')


def load_preprocessor(filepath):
    """
    Load preprocessor from disk.
    
    Args:
        filepath: Path to saved preprocessor
    
    Returns:
        Loaded ColumnTransformer
    """
    preprocessor = joblib.load(filepath)
    return preprocessor


def preprocess_inference(data, preprocessor):
    """
    Preprocess new data for inference (API/prediction).
    
    Args:
        data: DataFrame with same columns as training data
        preprocessor: Fitted ColumnTransformer
    
    Returns:
        Transformed feature array
    """
    return preprocessor.transform(data)


def main():
    """
    Demonstrate preprocessing pipeline on both datasets and configurations.
    """
    print('='*60)
    print('STAGE 3: DATA PREPROCESSING')
    print('='*60)
    
    # Paths - use absolute paths from script location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    math_path = os.path.join(project_root, 'data', 'raw', 'student-mat.csv')
    por_path = os.path.join(project_root, 'data', 'raw', 'student-por.csv')
    
    # Configuration A: With G1 and G2
    print('\n--- CONFIGURATION A: With G1 and G2 ---')
    
    print('\n1. Processing Math dataset...')
    math_with_grades = prepare_data(math_path, include_grades=True, random_state=42)
    print(f'   Original: {math_with_grades["original_shape"]}')
    print(f'   Train: {math_with_grades["train_shape"]}')
    print(f'   Test: {math_with_grades["test_shape"]}')
    print(f'   Features: {len(math_with_grades["feature_names"])}')
    
    print('\n2. Processing Portuguese dataset...')
    por_with_grades = prepare_data(por_path, include_grades=True, random_state=42)
    print(f'   Original: {por_with_grades["original_shape"]}')
    print(f'   Train: {por_with_grades["train_shape"]}')
    print(f'   Test: {por_with_grades["test_shape"]}')
    print(f'   Features: {len(por_with_grades["feature_names"])}')
    
    # Configuration B: Without G1 and G2
    print('\n--- CONFIGURATION B: Without G1 and G2 ---')
    
    print('\n3. Processing Math dataset...')
    math_without_grades = prepare_data(math_path, include_grades=False, random_state=42)
    print(f'   Original: {math_without_grades["original_shape"]}')
    print(f'   Train: {math_without_grades["train_shape"]}')
    print(f'   Test: {math_without_grades["test_shape"]}')
    print(f'   Features: {len(math_without_grades["feature_names"])}')
    
    print('\n4. Processing Portuguese dataset...')
    por_without_grades = prepare_data(por_path, include_grades=False, random_state=42)
    print(f'   Original: {por_without_grades["original_shape"]}')
    print(f'   Train: {por_without_grades["train_shape"]}')
    print(f'   Test: {por_without_grades["test_shape"]}')
    print(f'   Features: {len(por_without_grades["feature_names"])}')
    
    # Save preprocessors
    print('\n--- SAVING PREPROCESSORS ---')
    models_dir = os.path.join(project_root, 'models')
    
    save_preprocessor(math_with_grades['preprocessor'], 
                     os.path.join(models_dir, 'preprocessor_math_with_grades.pkl'))
    save_preprocessor(math_without_grades['preprocessor'], 
                     os.path.join(models_dir, 'preprocessor_math_no_grades.pkl'))
    save_preprocessor(por_with_grades['preprocessor'], 
                     os.path.join(models_dir, 'preprocessor_por_with_grades.pkl'))
    save_preprocessor(por_without_grades['preprocessor'], 
                     os.path.join(models_dir, 'preprocessor_por_no_grades.pkl'))
    
    print('\n' + '='*60)
    print('PREPROCESSING COMPLETE ✅')
    print('='*60)
    print('\nKey Points:')
    print('  - Train/test split: 80/20 with random_state=42')
    print('  - Zero grades preserved (not treated as missing)')
    print('  - Transformers fitted on training data only')
    print('  - Same train/test split across configurations')
    print('  - Preprocessors saved for model training and API inference')


if __name__ == '__main__':
    main()
