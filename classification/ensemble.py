"""
Ensemble prediction: weighted average of CNN softmax outputs.
"""

import numpy as np
from tensorflow.keras.models import load_model

import config
from models import build_model


def ensemble_predict(
    models: list,
    X: np.ndarray,
    model_weights: np.ndarray = None,
) -> np.ndarray:
    """Weighted ensemble prediction from multiple CNN models.

    Args:
        models: List of trained Keras models.
        X: Input images (N, H, W, 3). NOTE: all models except InceptionV3
           expect 224x224; InceptionV3 expects 299x299. When using mixed sizes,
           pass data at model-specific sizes via ensemble_predict_mixed().
        model_weights: Weight for each model's prediction. If None, equal weights.

    Returns:
        predictions: (N, num_classes) weighted average softmax probabilities.
    """
    n_models = len(models)
    if model_weights is None:
        model_weights = np.ones(n_models) / n_models
    else:
        model_weights = np.array(model_weights)
        model_weights = model_weights / model_weights.sum()

    weighted_preds = None
    for i, model in enumerate(models):
        preds = model.predict(X, verbose=0)
        if weighted_preds is None:
            weighted_preds = model_weights[i] * preds
        else:
            weighted_preds += model_weights[i] * preds

    return weighted_preds


def ensemble_predict_mixed(
    models: list,
    model_names: list,
    X_dict: dict,
    model_weights: np.ndarray = None,
) -> np.ndarray:
    """Ensemble prediction supporting different input sizes per model.

    Args:
        models: List of trained Keras models.
        model_names: List of model name strings (matching config.MODEL_NAMES).
        X_dict: Dict mapping model_name -> X array at the correct input size.
        model_weights: Weight for each model. If None, equal weights.

    Returns:
        predictions: (N, num_classes) weighted average softmax probabilities.
    """
    n_models = len(models)
    if model_weights is None:
        model_weights = np.ones(n_models) / n_models
    else:
        model_weights = np.array(model_weights)
        model_weights = model_weights / model_weights.sum()

    weighted_preds = None
    for i, (model, name) in enumerate(zip(models, model_names)):
        X = X_dict[name]
        preds = model.predict(X, verbose=0)
        if weighted_preds is None:
            weighted_preds = model_weights[i] * preds
        else:
            weighted_preds += model_weights[i] * preds

    return weighted_preds


def ensemble_accuracy(
    models: list,
    X: np.ndarray,
    y_true: np.ndarray,
    model_weights: np.ndarray = None,
) -> float:
    """Compute ensemble accuracy.

    Args:
        y_true: One-hot encoded true labels.
    """
    preds = ensemble_predict(models, X, model_weights)
    y_pred = np.argmax(preds, axis=1)
    y_true_cls = np.argmax(y_true, axis=1)
    return np.mean(y_pred == y_true_cls)
