"""
Stage 3: Feature Engineering

This module provides optional feature engineering transformations.
Currently implements basic feature extraction; can be extended later.

Note: For this project, we use the original features as-is based on EDA findings.
Feature engineering can be added in future iterations if needed.
"""

import pandas as pd
import numpy as np


def create_interaction_features(df):
    """
    Create interaction features (optional, not used in current pipeline).
    
    Example interactions that could be useful:
    - studytime * failures: Study effort given past struggles
    - Medu * Fedu: Combined parent education
    - goout * Dalc * Walc: Social/alcohol behavior index
    
    Args:
        df: Input DataFrame
    
    Returns:
        DataFrame with additional interaction features
    """
    df_copy = df.copy()
    
    # Parent education average
    if 'Medu' in df_copy.columns and 'Fedu' in df_copy.columns:
        df_copy['parent_edu_avg'] = (df_copy['Medu'] + df_copy['Fedu']) / 2
    
    # Study effort indicator (high study time, low failures)
    if 'studytime' in df_copy.columns and 'failures' in df_copy.columns:
        df_copy['study_effort'] = df_copy['studytime'] * (5 - df_copy['failures'])
    
    # Social behavior index
    if all(col in df_copy.columns for col in ['goout', 'Dalc', 'Walc']):
        df_copy['social_index'] = (df_copy['goout'] + df_copy['Dalc'] + df_copy['Walc']) / 3
    
    return df_copy


def encode_binary_features(df):
    """
    Manually encode binary yes/no features to 1/0.
    
    Note: This is alternative to OneHotEncoder. 
    Current pipeline uses OneHotEncoder for all categorical features.
    
    Args:
        df: Input DataFrame
    
    Returns:
        DataFrame with binary features encoded as 0/1
    """
    df_copy = df.copy()
    
    binary_features = ['schoolsup', 'famsup', 'paid', 'activities', 
                      'nursery', 'higher', 'internet', 'romantic']
    
    for feature in binary_features:
        if feature in df_copy.columns:
            df_copy[feature] = df_copy[feature].map({'yes': 1, 'no': 0})
    
    return df_copy


def create_grade_features(df):
    """
    Create derived features from grades G1 and G2 (if present).
    
    Examples:
    - Grade improvement: G2 - G1
    - Grade trend: Whether grades are improving
    - Average grade: (G1 + G2) / 2
    
    Args:
        df: Input DataFrame
    
    Returns:
        DataFrame with grade-derived features
    """
    df_copy = df.copy()
    
    if 'G1' in df_copy.columns and 'G2' in df_copy.columns:
        # Grade improvement from term 1 to term 2
        df_copy['grade_improvement'] = df_copy['G2'] - df_copy['G1']
        
        # Average of G1 and G2
        df_copy['grade_avg'] = (df_copy['G1'] + df_copy['G2']) / 2
        
        # Binary: Did grades improve?
        df_copy['grades_improved'] = (df_copy['G2'] > df_copy['G1']).astype(int)
    
    return df_copy


def get_feature_importance_names():
    """
    Return human-readable names for important features based on EDA.
    
    This mapping can be used for model interpretation.
    """
    feature_descriptions = {
        # Grades
        'G1': 'First period grade',
        'G2': 'Second period grade',
        'G3': 'Final grade (target)',
        
        # Demographics
        'school': 'School (GP or MS)',
        'sex': 'Student sex',
        'age': 'Student age',
        'address': 'Home address (urban/rural)',
        'famsize': 'Family size',
        'Pstatus': 'Parent cohabitation status',
        
        # Family background
        'Medu': "Mother's education (0-4)",
        'Fedu': "Father's education (0-4)",
        'Mjob': "Mother's job",
        'Fjob': "Father's job",
        'guardian': 'Student guardian',
        
        # School-related
        'reason': 'Reason for choosing school',
        'traveltime': 'Travel time to school',
        'studytime': 'Weekly study time',
        'failures': 'Number of past failures',
        'schoolsup': 'Extra educational support',
        'famsup': 'Family educational support',
        'paid': 'Extra paid classes',
        'activities': 'Extra-curricular activities',
        'nursery': 'Attended nursery school',
        'higher': 'Wants higher education',
        
        # Social/Lifestyle
        'internet': 'Internet at home',
        'romantic': 'In romantic relationship',
        'famrel': 'Family relationship quality (1-5)',
        'freetime': 'Free time after school (1-5)',
        'goout': 'Going out with friends (1-5)',
        'Dalc': 'Workday alcohol consumption (1-5)',
        'Walc': 'Weekend alcohol consumption (1-5)',
        'health': 'Health status (1-5)',
        'absences': 'Number of absences'
    }
    
    return feature_descriptions


def analyze_feature_distributions(df):
    """
    Analyze feature distributions for quality checks.
    
    Args:
        df: Input DataFrame
    
    Returns:
        Dictionary with distribution statistics
    """
    stats = {}
    
    for col in df.columns:
        if df[col].dtype in [np.int64, np.float64]:
            stats[col] = {
                'mean': df[col].mean(),
                'median': df[col].median(),
                'std': df[col].std(),
                'min': df[col].min(),
                'max': df[col].max(),
                'zeros': (df[col] == 0).sum(),
                'missing': df[col].isna().sum()
            }
        else:
            stats[col] = {
                'unique_values': df[col].nunique(),
                'most_common': df[col].mode()[0] if len(df[col].mode()) > 0 else None,
                'missing': df[col].isna().sum()
            }
    
    return stats


def main():
    """
    Demonstrate feature engineering capabilities.
    """
    print('='*60)
    print('FEATURE ENGINEERING MODULE')
    print('='*60)
    
    print('\nThis module provides optional feature engineering.')
    print('Current pipeline uses original features based on EDA findings.')
    print('\nAvailable functions:')
    print('  - create_interaction_features(): Parent edu, study effort, social index')
    print('  - encode_binary_features(): Manual yes/no to 1/0 encoding')
    print('  - create_grade_features(): Grade improvement, averages, trends')
    print('  - get_feature_importance_names(): Human-readable feature descriptions')
    print('  - analyze_feature_distributions(): Distribution statistics')
    
    print('\nNote: These are optional. The main pipeline uses:')
    print('  - StandardScaler for numerical features')
    print('  - OneHotEncoder for categorical features')
    print('  - No feature creation or selection (all 33 original features used)')


if __name__ == '__main__':
    main()
