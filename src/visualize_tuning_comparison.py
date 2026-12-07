"""
Visualize Stage 4 (baseline) vs Stage 5 (tuned) model comparison
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)

# Load Stage 4 baseline results
stage4_df = pd.read_csv('reports/model_comparison.csv')

# Load Stage 5 tuned results
stage5_df = pd.read_csv('reports/tuned_model_comparison.csv')

# Extract the 4 best models from Stage 4
best_models = {
    'Math A': stage4_df[(stage4_df['Subject'] == 'Math') & 
                        (stage4_df['Config'] == 'A') & 
                        (stage4_df['Model'] == 'RandomForest')].iloc[0],
    'Math B': stage4_df[(stage4_df['Subject'] == 'Math') & 
                        (stage4_df['Config'] == 'B') & 
                        (stage4_df['Model'] == 'RandomForest')].iloc[0],
    'Por A': stage4_df[(stage4_df['Subject'] == 'Portuguese') & 
                       (stage4_df['Config'] == 'A') & 
                       (stage4_df['Model'] == 'Ridge')].iloc[0],
    'Por B': stage4_df[(stage4_df['Subject'] == 'Portuguese') & 
                       (stage4_df['Config'] == 'B') & 
                       (stage4_df['Model'] == 'GradientBoosting')].iloc[0],
}

# Create comparison dataframe
comparison_data = []
for idx, row in stage5_df.iterrows():
    exp_name = row['Experiment']
    
    if 'Math Config A' in exp_name:
        key = 'Math A'
        label = 'Math\nConfig A'
    elif 'Math Config B' in exp_name:
        key = 'Math B'
        label = 'Math\nConfig B'
    elif 'Portuguese Config A' in exp_name:
        key = 'Por A'
        label = 'Portuguese\nConfig A'
    else:
        key = 'Por B'
        label = 'Portuguese\nConfig B'
    
    stage4 = best_models[key]
    
    comparison_data.append({
        'Model': label,
        'Stage': 'Stage 4\n(Baseline)',
        'Test_R2': stage4['Test_R2'],
        'Test_MAE': stage4['Test_MAE'],
        'Test_RMSE': stage4['Test_RMSE'],
        'Overfitting_Gap': stage4['Train_R2'] - stage4['Test_R2'],
    })
    
    comparison_data.append({
        'Model': label,
        'Stage': 'Stage 5\n(Tuned)',
        'Test_R2': row['Test_R2'],
        'Test_MAE': row['Test_MAE'],
        'Test_RMSE': row['Test_RMSE'],
        'Overfitting_Gap': row['Train_R2'] - row['Test_R2'],
    })

comp_df = pd.DataFrame(comparison_data)

# Create figure with 4 subplots
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Stage 4 (Baseline) vs Stage 5 (Tuned) Model Comparison', 
             fontsize=16, fontweight='bold', y=0.995)

# Color palette
colors = ['#3498db', '#e74c3c']

# Plot 1: Test R² Comparison
ax1 = axes[0, 0]
x_pos = np.arange(len(comp_df['Model'].unique()))
width = 0.35

for i, stage in enumerate(['Stage 4\n(Baseline)', 'Stage 5\n(Tuned)']):
    data = comp_df[comp_df['Stage'] == stage]
    bars = ax1.bar(x_pos + i*width, data['Test_R2'], width, 
                   label=stage, color=colors[i], alpha=0.8)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=9)

ax1.set_xlabel('Model', fontweight='bold')
ax1.set_ylabel('Test R² Score', fontweight='bold')
ax1.set_title('Test R² Score Comparison', fontweight='bold', pad=10)
ax1.set_xticks(x_pos + width/2)
ax1.set_xticklabels(comp_df['Model'].unique())
ax1.legend()
ax1.grid(axis='y', alpha=0.3)
ax1.set_ylim(0, 1)

# Plot 2: Test MAE Comparison
ax2 = axes[0, 1]
for i, stage in enumerate(['Stage 4\n(Baseline)', 'Stage 5\n(Tuned)']):
    data = comp_df[comp_df['Stage'] == stage]
    bars = ax2.bar(x_pos + i*width, data['Test_MAE'], width, 
                   label=stage, color=colors[i], alpha=0.8)
    
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}',
                ha='center', va='bottom', fontsize=9)

ax2.set_xlabel('Model', fontweight='bold')
ax2.set_ylabel('Test MAE', fontweight='bold')
ax2.set_title('Test MAE Comparison (Lower is Better)', fontweight='bold', pad=10)
ax2.set_xticks(x_pos + width/2)
ax2.set_xticklabels(comp_df['Model'].unique())
ax2.legend()
ax2.grid(axis='y', alpha=0.3)

# Plot 3: Test RMSE Comparison
ax3 = axes[1, 0]
for i, stage in enumerate(['Stage 4\n(Baseline)', 'Stage 5\n(Tuned)']):
    data = comp_df[comp_df['Stage'] == stage]
    bars = ax3.bar(x_pos + i*width, data['Test_RMSE'], width, 
                   label=stage, color=colors[i], alpha=0.8)
    
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}',
                ha='center', va='bottom', fontsize=9)

ax3.set_xlabel('Model', fontweight='bold')
ax3.set_ylabel('Test RMSE', fontweight='bold')
ax3.set_title('Test RMSE Comparison (Lower is Better)', fontweight='bold', pad=10)
ax3.set_xticks(x_pos + width/2)
ax3.set_xticklabels(comp_df['Model'].unique())
ax3.legend()
ax3.grid(axis='y', alpha=0.3)

# Plot 4: Overfitting Gap Comparison
ax4 = axes[1, 1]
for i, stage in enumerate(['Stage 4\n(Baseline)', 'Stage 5\n(Tuned)']):
    data = comp_df[comp_df['Stage'] == stage]
    bars = ax4.bar(x_pos + i*width, data['Overfitting_Gap'], width, 
                   label=stage, color=colors[i], alpha=0.8)
    
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=9)

ax4.set_xlabel('Model', fontweight='bold')
ax4.set_ylabel('Overfitting Gap (Train R² - Test R²)', fontweight='bold')
ax4.set_title('Overfitting Gap Comparison (Lower is Better)', fontweight='bold', pad=10)
ax4.set_xticks(x_pos + width/2)
ax4.set_xticklabels(comp_df['Model'].unique())
ax4.legend()
ax4.grid(axis='y', alpha=0.3)
ax4.axhline(y=0.1, color='red', linestyle='--', alpha=0.5, label='Target (<0.1)')

plt.tight_layout()
plt.savefig('reports/figures/stage5_tuning_comparison.png', dpi=300, bbox_inches='tight')
print("✅ Saved: reports/figures/stage5_tuning_comparison.png")

# Create R² improvement chart
fig2, ax = plt.subplots(figsize=(12, 6))

# Calculate R² changes
r2_improvements = []
model_labels = []
for idx, row in stage5_df.iterrows():
    exp_name = row['Experiment']
    if 'Math Config A' in exp_name:
        key = 'Math A'
        label = 'Math Config A'
    elif 'Math Config B' in exp_name:
        key = 'Math B'
        label = 'Math Config B'
    elif 'Portuguese Config A' in exp_name:
        key = 'Por A'
        label = 'Portuguese Config A'
    else:
        key = 'Por B'
        label = 'Portuguese Config B'
    
    stage4 = best_models[key]
    r2_change = row['Test_R2'] - stage4['Test_R2']
    r2_improvements.append(r2_change)
    model_labels.append(label)

# Create bar chart
colors_improvements = ['#27ae60' if x > 0 else '#e74c3c' for x in r2_improvements]
bars = ax.barh(model_labels, r2_improvements, color=colors_improvements, alpha=0.8)

# Add value labels
for i, (bar, val) in enumerate(zip(bars, r2_improvements)):
    x = bar.get_width()
    sign = '+' if val >= 0 else ''
    ax.text(x, bar.get_y() + bar.get_height()/2, f'{sign}{val:.4f}',
            ha='left' if val > 0 else 'right', va='center', fontweight='bold', fontsize=11,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

ax.axvline(x=0, color='black', linestyle='-', linewidth=1)
ax.set_xlabel('R² Change (Stage 5 - Stage 4)', fontweight='bold', fontsize=12)
ax.set_title('Hyperparameter Tuning Impact on Test R²', fontweight='bold', fontsize=14, pad=15)
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('reports/figures/stage5_r2_improvement.png', dpi=300, bbox_inches='tight')
print("✅ Saved: reports/figures/stage5_r2_improvement.png")

plt.close('all')

print("\n" + "="*60)
print("VISUALIZATION COMPLETE")
print("="*60)
print("\nGenerated files:")
print("  1. reports/figures/stage5_tuning_comparison.png")
print("  2. reports/figures/stage5_r2_improvement.png")

