"""
Stage 1: Data Loading and Initial Inspection
Loads the UCI Student Performance dataset and displays basic information.
"""

import pandas as pd
import os

# Define paths
RAW_DATA_PATH = os.path.join('data', 'raw')
MATH_FILE = os.path.join(RAW_DATA_PATH, 'student-mat.csv')
PORTUGUESE_FILE = os.path.join(RAW_DATA_PATH, 'student-por.csv')


def load_dataset(filepath, subject):
    """
    Load a single dataset and return as DataFrame.
    
    Args:
        filepath: Path to CSV file
        subject: Name of subject (Math or Portuguese)
    
    Returns:
        pandas DataFrame
    """
    # UCI dataset uses semicolon as separator
    df = pd.read_csv(filepath, sep=';')
    print(f"\n{'='*60}")
    print(f"DATASET: {subject}")
    print(f"{'='*60}")
    return df


def inspect_dataset(df, subject):
    """
    Display comprehensive information about the dataset.
    
    Args:
        df: pandas DataFrame
        subject: Name of subject (Math or Portuguese)
    """
    print(f"\n--- Shape ---")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    
    print(f"\n--- Column Names ---")
    print(df.columns.tolist())
    
    print(f"\n--- Data Types ---")
    print(df.dtypes)
    
    print(f"\n--- Missing Values ---")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("No missing values found!")
    else:
        print(missing[missing > 0])
    
    print(f"\n--- First 5 Rows ---")
    print(df.head())
    
    print(f"\n--- Basic Statistics ---")
    print(df.describe())
    
    print(f"\n--- Target Variable (G3 - Final Grade) ---")
    print(f"Mean: {df['G3'].mean():.2f}")
    print(f"Median: {df['G3'].median():.2f}")
    print(f"Min: {df['G3'].min()}")
    print(f"Max: {df['G3'].max()}")
    print(f"Std Dev: {df['G3'].std():.2f}")


def main():
    """Main function to load and inspect both datasets."""
    
    # Load Math dataset
    df_math = load_dataset(MATH_FILE, 'Mathematics')
    inspect_dataset(df_math, 'Mathematics')
    
    # Load Portuguese dataset
    df_portuguese = load_dataset(PORTUGUESE_FILE, 'Portuguese')
    inspect_dataset(df_portuguese, 'Portuguese')
    
    print(f"\n{'='*60}")
    print("STAGE 1 COMPLETE")
    print(f"{'='*60}")
    print(f"\nDatasets loaded successfully:")
    print(f"  - Math: {df_math.shape[0]} students, {df_math.shape[1]} features")
    print(f"  - Portuguese: {df_portuguese.shape[0]} students, {df_portuguese.shape[1]} features")
    print(f"\nOriginal datasets preserved in: {RAW_DATA_PATH}")


if __name__ == "__main__":
    main()
