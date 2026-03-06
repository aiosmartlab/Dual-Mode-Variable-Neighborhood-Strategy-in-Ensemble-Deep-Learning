import os
import random
import numpy as np
import tensorflow as tf


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_img_size(model_name: str):
    """Return (H, W) input size for a given model name."""
    if model_name == "InceptionV3":
        return (299, 299)
    return (224, 224)
