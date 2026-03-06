
import os
import json
import numpy as np
import matplotlib.pyplot as plt

from utils import config
from utils.utils import set_seed
from segmentation.segmentation_models import build_segmentation_model
from segmentation.segmentation_train import (
    train_segmentation_model,
    quick_seg_evaluate,
    compute_seg_metrics,
    dice_coefficient,
    iou_metric,
    bce_dice_loss,
)
from segmentation.segmentation_data import load_segmentation_dataset
from vansas.pop_vansas import PopVaNSAS


# ============================================================
# Ensemble prediction
# ============================================================

def ensemble_seg_predict(
    models: list,
    X: np.ndarray,
    weights: np.ndarray = None,
) -> np.ndarray:
    """Weighted average of segmentation model outputs.

    Args:
        models: List of trained segmentation Keras models.
        X: Input images (N, H, W, 3).
        weights: Fusion weights for each model. If None, equal weights.

    Returns:
        fused_masks: (N, H, W, 1) probability masks.
    """
    n_models = len(models)
    if weights is None:
        weights = np.ones(n_models) / n_models
    else:
        weights = np.array(weights)
        weights = weights / weights.sum()

    fused = None
    for i, model in enumerate(models):
        pred = model.predict(X, verbose=0)
        if fused is None:
            fused = weights[i] * pred
        else:
            fused += weights[i] * pred

    return fused


# ============================================================
# pop-VaNSAS fitness function for segmentation fusion
# ============================================================

def make_seg_fitness_fn(models, X_val, M_val):
    """Create fitness function that evaluates fusion weights.

    The weight vector Y has length = number of segmentation models.
    Each element determines the relative contribution of that model's
    output to the final fused mask.

    Fitness = Dice coefficient on validation set.
    """
    # Pre-compute all model predictions on validation set to avoid
    # recomputing during optimization
    cached_preds = []
    print("[ensemble_seg] Pre-computing model predictions for VaNSAS fitness...")
    for i, model in enumerate(models):
        pred = model.predict(X_val, verbose=0)
        cached_preds.append(pred)
        print(f"  Model {i}: pred shape = {pred.shape}")

    def fitness(Y_vector):
        # Normalize weights
        w = np.abs(Y_vector) + 1e-10
        w = w / w.sum()

        # Weighted fusion
        fused = np.zeros_like(cached_preds[0])
        for i, pred in enumerate(cached_preds):
            fused += w[i] * pred

        # Compute Dice coefficient
        metrics = compute_seg_metrics(M_val, fused)
        return metrics["dice"]

    return fitness


# ============================================================
# Full ensemble segmentation pipeline
# ============================================================

def run_ensemble_segmentation(
    image_dir: str = None,
    mask_dir: str = None,
):
    """End-to-end ensemble segmentation pipeline.

    Steps:
        1. Load segmentation data
        2. Train U-Net, Mask R-CNN, DeepLabV3+
        3. Run pop-VaNSAS to find optimal fusion weights
        4. Evaluate individual models + ensemble

    Returns:
        dict with models, weights, metrics, predictions
    """
    set_seed(config.RANDOM_SEED)

    # ----------------------------------------------------------
    # 1. Load segmentation data
    # ----------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 1: Loading segmentation data")
    print("=" * 60)

    (X_train, M_train), (X_val, M_val), (X_test, M_test) = \
        load_segmentation_dataset(image_dir, mask_dir)

    # ----------------------------------------------------------
    # 2. Train individual segmentation models
    # ----------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 2: Training segmentation models")
    print("=" * 60)

    seg_models = {}
    seg_histories = {}
    seg_metrics = {}

    for model_name in config.SEG_MODEL_NAMES:
        print(f"\n{'#' * 50}")
        print(f"# Training {model_name}")
        print(f"{'#' * 50}")

        save_path = os.path.join(
            config.MODEL_SAVE_DIR, f"{model_name}_seg_best.keras"
        )

        model, history = train_segmentation_model(
            model_name=model_name,
            X_train=X_train,
            M_train=M_train,
            X_val=X_val,
            M_val=M_val,
            save_path=save_path,
        )

        # Evaluate on test set
        preds = model.predict(X_test, verbose=0)
        metrics = compute_seg_metrics(M_test, preds)

        seg_models[model_name] = model
        seg_histories[model_name] = history
        seg_metrics[model_name] = metrics

        print(
            f"[{model_name}] Test Dice: {metrics['dice']:.4f} | "
            f"IoU: {metrics['iou']:.4f} | "
            f"Pixel Acc: {metrics['pixel_accuracy']:.4f}"
        )

    # ----------------------------------------------------------
    # 3. pop-VaNSAS optimization for fusion weights
    # ----------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 3: pop-VaNSAS Segmentation Fusion Optimization")
    print("=" * 60)

    model_list = [seg_models[name] for name in config.SEG_MODEL_NAMES]
    fitness_fn = make_seg_fitness_fn(model_list, X_val, M_val)

    pop_optimizer = PopVaNSAS(
        fitness_fn=fitness_fn,
        J=config.NUM_SEG_MODELS,  # 3 weights (one per seg model)
        L=config.SEG_VANSAS_MAX_ITER,
    )
    vansas_result = pop_optimizer.optimize()

    # Normalize optimal weights
    optimal_weights = np.abs(vansas_result["best_vector"])
    optimal_weights = optimal_weights / optimal_weights.sum()

    print(f"\nOptimal fusion weights:")
    for name, w in zip(config.SEG_MODEL_NAMES, optimal_weights):
        print(f"  {name:20s}: {w:.4f}")

    # Save weights
    weights_save = {
        name: float(w) for name, w in zip(config.SEG_MODEL_NAMES, optimal_weights)
    }
    weights_path = os.path.join(config.RESULTS_DIR, "seg_fusion_weights.json")
    with open(weights_path, "w") as f:
        json.dump(weights_save, f, indent=2)

    # ----------------------------------------------------------
    # 4. Evaluate ensemble
    # ----------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 4: Ensemble Segmentation Evaluation")
    print("=" * 60)

    # Ensemble with optimized weights
    ensemble_preds = ensemble_seg_predict(model_list, X_test, optimal_weights)
    ensemble_metrics = compute_seg_metrics(M_test, ensemble_preds)
    seg_metrics["Ensemble_popVaNSAS"] = ensemble_metrics

    # Ensemble with equal weights (baseline)
    equal_preds = ensemble_seg_predict(model_list, X_test, None)
    equal_metrics = compute_seg_metrics(M_test, equal_preds)
    seg_metrics["Ensemble_equal"] = equal_metrics

    print(f"\nResults:")
    print(f"{'Method':<25s} {'Dice':>8s} {'IoU':>8s} {'PixelAcc':>10s}")
    print("-" * 55)
    for name, m in seg_metrics.items():
        print(f"{name:<25s} {m['dice']:>8.4f} {m['iou']:>8.4f} {m['pixel_accuracy']:>10.4f}")

    # ----------------------------------------------------------
    # 5. Visualization
    # ----------------------------------------------------------
    _plot_seg_results(
        X_test, M_test, model_list, config.SEG_MODEL_NAMES,
        optimal_weights, ensemble_preds,
    )
    _plot_seg_convergence(vansas_result["history"])

    print("\n" + "=" * 60)
    print("ENSEMBLE SEGMENTATION COMPLETE")
    print(f"Results saved to: {config.RESULTS_DIR}")
    print("=" * 60)

    return {
        "models": seg_models,
        "optimal_weights": optimal_weights,
        "metrics": seg_metrics,
        "vansas_result": vansas_result,
        "ensemble_preds": ensemble_preds,
    }


# ============================================================
# Visualization
# ============================================================

def _plot_seg_results(
    X_test, M_test, models, model_names, weights, ensemble_preds,
    num_samples=4,
):
    """Visualize segmentation results: original, GT mask, individual models, ensemble."""
    n_models = len(models)
    n_cols = 3 + n_models  # image, GT, per-model, ensemble
    indices = np.random.choice(len(X_test), size=min(num_samples, len(X_test)), replace=False)

    fig, axes = plt.subplots(len(indices), n_cols, figsize=(4 * n_cols, 4 * len(indices)))
    if len(indices) == 1:
        axes = axes[np.newaxis, :]

    headers = ["Image", "Ground Truth"] + model_names + ["Ensemble"]

    for row, idx in enumerate(indices):
        # Image
        axes[row, 0].imshow(X_test[idx])
        axes[row, 0].set_title(headers[0] if row == 0 else "")
        axes[row, 0].axis("off")

        # Ground truth
        axes[row, 1].imshow(M_test[idx, :, :, 0], cmap="gray")
        axes[row, 1].set_title(headers[1] if row == 0 else "")
        axes[row, 1].axis("off")

        # Individual models
        for m_i, model in enumerate(models):
            pred = model.predict(X_test[idx:idx + 1], verbose=0)
            axes[row, 2 + m_i].imshow(pred[0, :, :, 0], cmap="gray")
            axes[row, 2 + m_i].set_title(headers[2 + m_i] if row == 0 else "")
            axes[row, 2 + m_i].axis("off")

        # Ensemble
        axes[row, -1].imshow(ensemble_preds[idx, :, :, 0], cmap="gray")
        axes[row, -1].set_title(headers[-1] if row == 0 else "")
        axes[row, -1].axis("off")

    plt.suptitle("Ensemble Segmentation Results (pop-VaNSAS fusion)", fontsize=14)
    plt.tight_layout()
    save_path = os.path.join(config.RESULTS_DIR, "seg_ensemble_samples.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[seg] Sample visualization saved: {save_path}")
    plt.close(fig)


def _plot_seg_convergence(history):
    """Plot pop-VaNSAS convergence for segmentation fusion."""
    iterations = [h["iteration"] for h in history]
    best_dice = [h.get("best_accuracy", 0) for h in history]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(iterations, best_dice, "b-o", markersize=4, label="Best Dice")

    if "mean_accuracy" in history[0]:
        mean_dice = [h["mean_accuracy"] for h in history]
        ax.plot(iterations, mean_dice, "r--s", markersize=3, label="Mean Dice")

    ax.set_title("pop-VaNSAS Segmentation Fusion Convergence")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Dice Coefficient")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_path = os.path.join(config.RESULTS_DIR, "seg_vansas_convergence.png")
    plt.savefig(save_path, dpi=150)
    print(f"[seg] Convergence plot saved: {save_path}")
    plt.close(fig)


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    run_ensemble_segmentation()
