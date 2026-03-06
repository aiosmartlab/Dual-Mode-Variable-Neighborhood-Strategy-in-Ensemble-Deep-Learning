import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from PIL import Image
from tqdm import tqdm

from utils import config
from utils.utils import get_img_size


def _load_images_from_dir(dataset_dir: str, img_size: tuple):
    """Load images from class-subfolder structure.

    Args:
        dataset_dir: Root directory containing one subfolder per class.
        img_size: (H, W) to resize images.

    Returns:
        images (np.ndarray), labels (np.ndarray), class_names (list[str])
    """
    class_names = sorted(
        [d for d in os.listdir(dataset_dir)
         if os.path.isdir(os.path.join(dataset_dir, d))]
    )
    images, labels = [], []
    for idx, cls_name in enumerate(class_names):
        cls_dir = os.path.join(dataset_dir, cls_name)
        for fname in os.listdir(cls_dir):
            fpath = os.path.join(cls_dir, fname)
            try:
                img = Image.open(fpath).convert("RGB")
                img = img.resize(img_size)
                images.append(np.array(img, dtype=np.float32))
                labels.append(idx)
            except Exception:
                continue
    return np.array(images), np.array(labels), class_names


def load_dataset(model_name: str = "ResNet50", dataset_dir: str = None):
    """Load and split the cannabis leaf dataset.

    Returns:
        (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names
        Images are scaled to [0, 1]. Labels are one-hot encoded.
    """
    if dataset_dir is None:
        dataset_dir = config.DATASET_DIR

    img_size = get_img_size(model_name)
    print(f"[data_loader] Loading dataset from {dataset_dir} | size={img_size}")
    images, labels, class_names = _load_images_from_dir(dataset_dir, img_size)

    # Normalize to [0, 1]
    images = images / 255.0

    # Split: train / (val+test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        images, labels,
        test_size=(config.VAL_RATIO + config.TEST_RATIO),
        stratify=labels,
        random_state=config.RANDOM_SEED,
    )
    # Split val / test
    val_fraction = config.VAL_RATIO / (config.VAL_RATIO + config.TEST_RATIO)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=(1 - val_fraction),
        stratify=y_temp,
        random_state=config.RANDOM_SEED,
    )

    # One-hot encode
    y_train = to_categorical(y_train, config.NUM_CLASSES)
    y_val = to_categorical(y_val, config.NUM_CLASSES)
    y_test = to_categorical(y_test, config.NUM_CLASSES)

    print(f"[data_loader] Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    print(f"[data_loader] Classes ({len(class_names)}): {class_names}")
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names
