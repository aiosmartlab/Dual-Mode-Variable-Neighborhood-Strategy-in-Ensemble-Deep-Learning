"""Classification models and ensemble."""
from .models import build_model, MODEL_BUILDERS
from .data_loader import load_dataset
from .augmentation import generate_augmented_data, compute_weights, AUG_FUNCTIONS
from .train import train_single_model, quick_evaluate
from .ensemble import ensemble_predict, ensemble_accuracy
from .evaluate import (
    compute_metrics,
    print_classification_report,
    plot_confusion_matrix,
    plot_training_history,
    plot_vansas_convergence,
    build_comparison_table,
)

__all__ = [
    'build_model',
    'MODEL_BUILDERS',
    'load_dataset',
    'generate_augmented_data',
    'compute_weights',
    'AUG_FUNCTIONS',
    'train_single_model',
    'quick_evaluate',
    'ensemble_predict',
    'ensemble_accuracy',
    'compute_metrics',
    'print_classification_report',
    'plot_confusion_matrix',
    'plot_training_history',
    'plot_vansas_convergence',
    'build_comparison_table',
]
