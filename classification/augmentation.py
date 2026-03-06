import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import tensorflow as tf

from utils import config


def aug_rotation(img: np.ndarray) -> np.ndarray:
    angle = np.random.uniform(-30, 30)
    pil = Image.fromarray((img * 255).astype(np.uint8))
    pil = pil.rotate(angle, resample=Image.BILINEAR, fillcolor=(0, 0, 0))
    return np.array(pil, dtype=np.float32) / 255.0


def aug_horizontal_flip(img: np.ndarray) -> np.ndarray:
    return np.fliplr(img).copy()


def aug_vertical_flip(img: np.ndarray) -> np.ndarray:
    return np.flipud(img).copy()


def aug_zoom(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    scale = np.random.uniform(0.8, 1.2)
    new_h, new_w = int(h * scale), int(w * scale)
    pil = Image.fromarray((img * 255).astype(np.uint8))
    pil = pil.resize((new_w, new_h), Image.BILINEAR)
    pil = pil.resize((w, h), Image.BILINEAR)
    return np.array(pil, dtype=np.float32) / 255.0


def aug_brightness(img: np.ndarray) -> np.ndarray:
    factor = np.random.uniform(0.7, 1.3)
    pil = Image.fromarray((img * 255).astype(np.uint8))
    pil = ImageEnhance.Brightness(pil).enhance(factor)
    return np.array(pil, dtype=np.float32) / 255.0


def aug_contrast(img: np.ndarray) -> np.ndarray:
    factor = np.random.uniform(0.7, 1.3)
    pil = Image.fromarray((img * 255).astype(np.uint8))
    pil = ImageEnhance.Contrast(pil).enhance(factor)
    return np.array(pil, dtype=np.float32) / 255.0


def aug_shear(img: np.ndarray) -> np.ndarray:
    shear_factor = np.random.uniform(-0.2, 0.2)
    h, w = img.shape[:2]
    pil = Image.fromarray((img * 255).astype(np.uint8))
    pil = pil.transform(
        (w, h), Image.AFFINE,
        (1, shear_factor, 0, 0, 1, 0),
        resample=Image.BILINEAR,
    )
    return np.array(pil, dtype=np.float32) / 255.0


def aug_translation(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    tx = np.random.randint(-int(w * 0.1), int(w * 0.1) + 1)
    ty = np.random.randint(-int(h * 0.1), int(h * 0.1) + 1)
    pil = Image.fromarray((img * 255).astype(np.uint8))
    pil = pil.transform(
        (w, h), Image.AFFINE,
        (1, 0, tx, 0, 1, ty),
        resample=Image.BILINEAR,
    )
    return np.array(pil, dtype=np.float32) / 255.0


def aug_gaussian_noise(img: np.ndarray) -> np.ndarray:
    sigma = np.random.uniform(0.01, 0.05)
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(img + noise, 0.0, 1.0)


# Registry: order must match config.AUGMENTATION_METHODS
AUG_FUNCTIONS = [
    aug_rotation,
    aug_horizontal_flip,
    aug_vertical_flip,
    aug_zoom,
    aug_brightness,
    aug_contrast,
    aug_shear,
    aug_translation,
    aug_gaussian_noise,
]



def compute_weights(Y: np.ndarray) -> np.ndarray:
    """Eq. (1): w_jt = Y_jt / sum(Y_kt)"""
    Y_abs = np.abs(Y) + 1e-10  # ensure positive
    return Y_abs / np.sum(Y_abs)


def compute_aug_counts(weights: np.ndarray, N_t: int) -> np.ndarray:
    """Eq. (2): A_jt = w_jt * N_t  (integer counts)."""
    counts = (weights * N_t).astype(int)
    # Ensure at least N_t total by distributing remainder
    remainder = N_t - counts.sum()
    if remainder > 0:
        top_idx = np.argsort(-weights)[:remainder]
        counts[top_idx] += 1
    return counts


def generate_augmented_data(
    X: np.ndarray,
    y: np.ndarray,
    Y_vector: np.ndarray,
    N_t: int = None,
):
    """Generate augmented images using weights from a VaNSAS solution vector.

    Args:
        X: Original images (N, H, W, 3) in [0, 1].
        y: One-hot labels (N, C).
        Y_vector: VaNSAS solution vector of length J.
        N_t: Total augmented images to generate. Defaults to config.VANSAS_NT.

    Returns:
        X_aug (np.ndarray), y_aug (np.ndarray)  – augmented images and labels.
    """
    if N_t is None:
        N_t = config.VANSAS_NT

    weights = compute_weights(Y_vector)
    counts = compute_aug_counts(weights, N_t)

    aug_images, aug_labels = [], []
    n_orig = len(X)

    for j, (count, aug_fn) in enumerate(zip(counts, AUG_FUNCTIONS)):
        for _ in range(count):
            idx = np.random.randint(0, n_orig)
            aug_img = aug_fn(X[idx])
            aug_images.append(aug_img)
            aug_labels.append(y[idx])

    if len(aug_images) == 0:
        return X.copy(), y.copy()

    X_aug = np.concatenate([X, np.array(aug_images)], axis=0)
    y_aug = np.concatenate([y, np.array(aug_labels)], axis=0)

    # Shuffle
    perm = np.random.permutation(len(X_aug))
    return X_aug[perm], y_aug[perm]
