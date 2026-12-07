"""
Model loading and prediction logic
"""
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any
import sys
import os

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from data_processing import CATEGORICAL_FEATURES, NUMERICAL_FEATURES, GRADE_FEATURES


class ModelRegistry:
    """Registry for loading and managing trained models"""

    def __init__(self, models_dir: str = "models"):
        self.models_dir = Path(models_dir)
        self.models = {}
        self.load_models()

    def load_models(self):
        """Load all available models"""
        # Model selection based on Stage 5 results:
        # - Math A: Use tuned (R²=0.821 > 0.810)
        # - Math B: Use tuned (R²=0.246 > 0.232)
        # - Portuguese A: Use tuned (R²=0.851 > 0.845)
        # - Portuguese B: Use Stage 4 (R²=0.259 > 0.208 tuned)

        model_configs = {
            'math_A': {
                'path': self.models_dir / 'tuned_model_math_config_a.pkl',
                'preprocessor_path': self.models_dir / 'preprocessor_math_with_grades.pkl',
                'type': 'RandomForest',
                'source': 'Stage 5 (Tuned)',
                'performance': {'test_r2': 0.8206, 'test_mae': 1.1598, 'test_rmse': 1.9177}
            },
            'math_B': {
                'path': self.models_dir / 'tuned_model_math_config_b.pkl',
                'preprocessor_path': self.models_dir / 'preprocessor_math_no_grades.pkl',
                'type': 'RandomForest',
                'source': 'Stage 5 (Tuned)',
                'performance': {'test_r2': 0.2462, 'test_mae': 3.1490, 'test_rmse': 3.9315}
            },
            'portuguese_A': {
                'path': self.models_dir / 'tuned_model_por_config_a.pkl',
                'preprocessor_path': self.models_dir / 'preprocessor_por_with_grades.pkl',
                'type': 'Ridge',
                'source': 'Stage 5 (Tuned)',
                'performance': {'test_r2': 0.8507, 'test_mae': 0.7581, 'test_rmse': 1.2065}
            },
            'portuguese_B': {
                'path': self.models_dir / 'best_model_por_config_b.pkl',
                'preprocessor_path': self.models_dir / 'preprocessor_por_no_grades.pkl',
                'type': 'GradientBoosting',
                'source': 'Stage 4 (Baseline)',
                'performance': {'test_r2': 0.2590, 'test_mae': 1.9713, 'test_rmse': 2.6881}
            }
        }

        for key, config in model_configs.items():
            try:
                # Load model (Pipeline with preprocessor and model)
                model_pipeline = joblib.load(config['path'])

                self.models[key] = {
                    'pipeline': model_pipeline,
                    'type': config['type'],
                    'source': config['source'],
                    'performance': config['performance']
                }

                print(f"✅ Loaded {key}: {config['type']} from {config['source']}")
            except FileNotFoundError:
                print(f"⚠️ Model not found: {config['path']}")
            except Exception as e:
                print(f"❌ Error loading {key}: {e}")

    def get_model(self, subject: str, config: str) -> Dict[str, Any]:
        """Get model for subject and configuration"""
        key = f"{subject}_{config}"
        if key not in self.models:
            raise ValueError(f"Model not available for {subject} Config {config}")
        return self.models[key]

    def list_models(self) -> list:
        """List all available models"""
        result = []
        for key, model_info in self.models.items():
            subject, config = key.split('_')
            result.append({
                'subject': subject,
                'config': config,
                'model_type': model_info['type'],
                'model_source': model_info['source'],
                'performance': model_info['performance']
            })
        return result

    def predict(self, subject: str, config: str, input_data: Dict[str, Any]) -> float:
        """
        Make prediction for given subject and configuration

        Args:
            subject: 'math' or 'portuguese'
            config: 'A' or 'B'
            input_data: Dictionary with student features

        Returns:
            Predicted G3 grade (bounded to 0-20 scale)
        """
        # Get model
        model_info = self.get_model(subject, config)
        pipeline = model_info['pipeline']

        # Prepare input dataframe
        df = self._prepare_input(input_data, config)

        # Make prediction
        prediction = pipeline.predict(df)[0]

        # Bound prediction to valid grade range (0-20)
        prediction = np.clip(prediction, 0, 20)

        return float(prediction)

    def _prepare_input(self, input_data: Dict[str, Any], config: str) -> pd.DataFrame:
        """
        Prepare input data as DataFrame with correct feature order

        Args:
            input_data: Raw input dictionary
            config: 'A' or 'B'

        Returns:
            DataFrame with features in correct order
        """
        # Determine which features to include
        if config == 'A':
            # Configuration A: with G1/G2
            features = CATEGORICAL_FEATURES + NUMERICAL_FEATURES + GRADE_FEATURES
        else:
            # Configuration B: without G1/G2
            features = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

        # Extract values in correct order
        data = {}
        for feature in features:
            if feature not in input_data:
                raise ValueError(f"Missing required feature: {feature}")
            data[feature] = [input_data[feature]]

        # Create DataFrame
        df = pd.DataFrame(data, columns=features)

        return df


# Global model registry (singleton)
_model_registry = None


def get_model_registry() -> ModelRegistry:
    """Get or create model registry"""
    global _model_registry
    if _model_registry is None:
        _model_registry = ModelRegistry()
    return _model_registry
