"""
Stage 4: Model Evaluation and Visualization

This module creates visualizations and analysis for trained models:
1. Model comparison charts
2. Actual vs Predicted scatter plots
3. Residual distribution plots
4. Feature importance for tree models
5. Configuration and subject comparisons
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
import joblib

# Import from other modules
sys.path.insert(0, os.path.dirname(__file__))
from model_training import load_model, get_models, train_all_models


def plot_model_comparison(results_df, metric='Test_R2', save_path=None):
    """
    Create bar chart comparing models across experiments.
    
    Args:
        results_df: DataFrame with model results
        metric: Metric to plot
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    experiments = [
        ('Math', 'A', axes[0, 0]),
        ('Math', 'B', axes[0, 1]),
        ('Portuguese', 'A', axes[1, 0]),
        ('Portuguese', 'B', axes[1, 1])
    ]
    
    for subject, config, ax in experiments:
        df_subset = results_df[
            (results_df['Subject'] == subject) & 
            (results_df['Config'] == config)
        ]
        
        models = df_subset['Model']
        values = df_subset[metric]
        
        colors = ['red' if m == 'DummyRegressor' else 'steelblue' for m in models]
        
        ax.barh(range(len(models)), values, color=colors, alpha=0.7, edgecolor='black')
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels(models)
        ax.set_xlabel(metric)
        ax.set_title(f'{subject} - Config {config}')
        ax.grid(True, alpha=0.3, axis='x')
        
        # Add value labels
        for i, v in enumerate(values):
            ax.text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        print(f'✅ Saved: {os.path.basename(save_path)}')
    
    plt.close()


def plot_actual_vs_predicted(y_true, y_pred, title, save_path=None):
    """
    Create scatter plot of actual vs predicted values.
    
    Args:
        y_true: True target values
        y_pred: Predicted values
        title: Plot title
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Scatter plot
    ax.scatter(y_true, y_pred, alpha=0.6, s=50, edgecolor='black', linewidth=0.5)
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    
    ax.set_xlabel('Actual Grade (G3)', fontsize=12)
    ax.set_ylabel('Predicted Grade', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Calculate R²
    from sklearn.metrics import r2_score
    r2 = r2_score(y_true, y_pred)
    ax.text(0.05, 0.95, f'R² = {r2:.4f}', 
            transform=ax.transAxes, fontsize=12,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        print(f'✅ Saved: {os.path.basename(save_path)}')
    
    plt.close()


def plot_residuals(y_true, y_pred, title, save_path=None):
    """
    Create residual distribution plot.
    
    Args:
        y_true: True target values
        y_pred: Predicted values
        title: Plot title
        save_path: Path to save figure
    """
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    axes[0].hist(residuals, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0].axvline(0, color='red', linestyle='--', linewidth=2)
    axes[0].set_xlabel('Residual (Actual - Predicted)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title(f'{title} - Residual Distribution')
    axes[0].grid(True, alpha=0.3)
    
    # Add statistics
    axes[0].text(0.05, 0.95, 
                f'Mean: {residuals.mean():.3f}\nStd: {residuals.std():.3f}',
                transform=axes[0].transAxes,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Residuals vs Predicted
    axes[1].scatter(y_pred, residuals, alpha=0.6, s=50, edgecolor='black', linewidth=0.5)
    axes[1].axhline(0, color='red', linestyle='--', linewidth=2)
    axes[1].set_xlabel('Predicted Grade')
    axes[1].set_ylabel('Residual (Actual - Predicted)')
    axes[1].set_title(f'{title} - Residuals vs Predicted')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        print(f'✅ Saved: {os.path.basename(save_path)}')
    
    plt.close()


def plot_feature_importance(model, feature_names, title, top_n=15, save_path=None):
    """
    Plot feature importance for tree-based models.
    
    Args:
        model: Trained model (must have feature_importances_)
        feature_names: List of feature names
        title: Plot title
        top_n: Number of top features to show
        save_path: Path to save figure
    """
    if not hasattr(model, 'feature_importances_'):
        print(f'Model does not have feature_importances_ attribute')
        return
    
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    
    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = ['green' if 'G1' in f or 'G2' in f else 'steelblue' for f in top_features]
    ax.barh(range(len(top_features)), top_importances, color=colors, alpha=0.7, edgecolor='black')
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features)
    ax.set_xlabel('Feature Importance', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        print(f'✅ Saved: {os.path.basename(save_path)}')
    
    plt.close()


def plot_config_comparison(results_df, save_path=None):
    """
    Compare Configuration A vs B for each subject.
    
    Args:
        results_df: DataFrame with model results
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    subjects = ['Math', 'Portuguese']
    
    for idx, subject in enumerate(subjects):
        df_subject = results_df[results_df['Subject'] == subject]
        
        # Get best model per config
        config_a = df_subject[df_subject['Config'] == 'A'].sort_values('Test_R2', ascending=False).iloc[0]
        config_b = df_subject[df_subject['Config'] == 'B'].sort_values('Test_R2', ascending=False).iloc[0]
        
        metrics = ['Test_MAE', 'Test_RMSE', 'Test_R2']
        x_pos = np.arange(len(metrics))
        width = 0.35
        
        values_a = [config_a[m] for m in metrics]
        values_b = [config_b[m] for m in metrics]
        
        axes[idx].bar(x_pos - width/2, values_a, width, label=f'Config A ({config_a["Model"]})', 
                     alpha=0.7, edgecolor='black', color='green')
        axes[idx].bar(x_pos + width/2, values_b, width, label=f'Config B ({config_b["Model"]})', 
                     alpha=0.7, edgecolor='black', color='coral')
        
        axes[idx].set_ylabel('Score', fontsize=12)
        axes[idx].set_title(f'{subject}: Best Models Comparison', fontsize=14)
        axes[idx].set_xticks(x_pos)
        axes[idx].set_xticklabels(['MAE ↓', 'RMSE ↓', 'R² ↑'])
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for i, (va, vb) in enumerate(zip(values_a, values_b)):
            axes[idx].text(i - width/2, va + 0.05, f'{va:.3f}', ha='center', va='bottom', fontsize=9)
            axes[idx].text(i + width/2, vb + 0.05, f'{vb:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        print(f'✅ Saved: {os.path.basename(save_path)}')
    
    plt.close()


def plot_subject_comparison(results_df, save_path=None):
    """
    Compare Math vs Portuguese for best models.
    
    Args:
        results_df: DataFrame with model results
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    configs = ['A', 'B']
    
    for idx, config in enumerate(configs):
        df_config = results_df[results_df['Config'] == config]
        
        # Get best model per subject
        math = df_config[df_config['Subject'] == 'Math'].sort_values('Test_R2', ascending=False).iloc[0]
        por = df_config[df_config['Subject'] == 'Portuguese'].sort_values('Test_R2', ascending=False).iloc[0]
        
        metrics = ['Test_MAE', 'Test_RMSE', 'Test_R2']
        x_pos = np.arange(len(metrics))
        width = 0.35
        
        values_math = [math[m] for m in metrics]
        values_por = [por[m] for m in metrics]
        
        axes[idx].bar(x_pos - width/2, values_math, width, label=f'Math ({math["Model"]})', 
                     alpha=0.7, edgecolor='black', color='steelblue')
        axes[idx].bar(x_pos + width/2, values_por, width, label=f'Portuguese ({por["Model"]})', 
                     alpha=0.7, edgecolor='black', color='coral')
        
        axes[idx].set_ylabel('Score', fontsize=12)
        axes[idx].set_title(f'Config {config}: Math vs Portuguese', fontsize=14)
        axes[idx].set_xticks(x_pos)
        axes[idx].set_xticklabels(['MAE ↓', 'RMSE ↓', 'R² ↑'])
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for i, (vm, vp) in enumerate(zip(values_math, values_por)):
            axes[idx].text(i - width/2, vm + 0.05, f'{vm:.3f}', ha='center', va='bottom', fontsize=9)
            axes[idx].text(i + width/2, vp + 0.05, f'{vp:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        print(f'✅ Saved: {os.path.basename(save_path)}')
    
    plt.close()


def create_all_visualizations():
    """
    Create all visualizations for Stage 4.
    """
    print('='*60)
    print('CREATING VISUALIZATIONS')
    print('='*60)
    
    # Setup paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    figures_dir = os.path.join(project_root, 'reports', 'figures')
    models_dir = os.path.join(project_root, 'models')
    reports_dir = os.path.join(project_root, 'reports')
    
    # Load results
    results_path = os.path.join(reports_dir, 'model_comparison.csv')
    results_df = pd.read_csv(results_path)
    
    print('\n1. Model comparison charts...')
    plot_model_comparison(results_df, metric='Test_R2',
                         save_path=os.path.join(figures_dir, 'model_comparison_r2.png'))
    plot_model_comparison(results_df, metric='Test_MAE',
                         save_path=os.path.join(figures_dir, 'model_comparison_mae.png'))
    
    print('\n2. Configuration comparison...')
    plot_config_comparison(results_df,
                          save_path=os.path.join(figures_dir, 'config_comparison.png'))
    
    print('\n3. Subject comparison...')
    plot_subject_comparison(results_df,
                           save_path=os.path.join(figures_dir, 'subject_comparison.png'))
    
    print('\n4. Best model predictions and residuals...')
    
    # We need to reload data and get predictions
    # This is a simplified version - in practice, we'd store predictions
    from model_training import train_all_models
    from data_processing import load_dataset, split_features_target
    from sklearn.model_selection import train_test_split
    
    data_dir = os.path.join(project_root, 'data', 'raw')
    
    # Math Config A
    math_path = os.path.join(data_dir, 'student-mat.csv')
    df = load_dataset(math_path)
    X, y = split_features_target(df, include_grades=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = load_model(os.path.join(models_dir, 'best_model_math_config_a.pkl'))
    y_pred = model.predict(X_test)
    
    plot_actual_vs_predicted(y_test, y_pred, 'Math Config A - Best Model',
                            save_path=os.path.join(figures_dir, 'predictions_math_a.png'))
    plot_residuals(y_test, y_pred, 'Math Config A',
                  save_path=os.path.join(figures_dir, 'residuals_math_a.png'))
    
    # Feature importance for Math Config A (if tree-based)
    if hasattr(model.named_steps['model'], 'feature_importances_'):
        feature_names = model.named_steps['preprocessor'].get_feature_names_out()
        plot_feature_importance(model.named_steps['model'], feature_names,
                               'Math Config A - Feature Importance',
                               save_path=os.path.join(figures_dir, 'importance_math_a.png'))
    
    # Portuguese Config A
    por_path = os.path.join(data_dir, 'student-por.csv')
    df = load_dataset(por_path)
    X, y = split_features_target(df, include_grades=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = load_model(os.path.join(models_dir, 'best_model_por_config_a.pkl'))
    y_pred = model.predict(X_test)
    
    plot_actual_vs_predicted(y_test, y_pred, 'Portuguese Config A - Best Model',
                            save_path=os.path.join(figures_dir, 'predictions_por_a.png'))
    plot_residuals(y_test, y_pred, 'Portuguese Config A',
                  save_path=os.path.join(figures_dir, 'residuals_por_a.png'))
    
    print('\n' + '='*60)
    print('VISUALIZATIONS COMPLETE')
    print('='*60)


if __name__ == '__main__':
    create_all_visualizations()
