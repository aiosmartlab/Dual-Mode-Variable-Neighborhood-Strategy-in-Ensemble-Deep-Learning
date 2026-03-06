
import os
import json
import numpy as np
from functools import partial

from utils import config
from utils.utils import set_seed, get_img_size
from classification.data_loader import load_dataset
from classification.train import train_single_model, quick_evaluate
from vansas import NpVaNSAS, PopVaNSAS
from classification.ensemble import ensemble_predict, ensemble_accuracy
from classification.evaluate import (
    compute_metrics,
    print_classification_report,
    plot_confusion_matrix,
    plot_training_history,
    plot_vansas_convergence,
    build_comparison_table,
)


# Fitness function factory for VaNSAS
def make_fitness_fn(model_name, X_train, y_train, X_val, y_val):
    """Create a fitness function that evaluates augmentation weights."""
    def fitness(Y_vector):
        acc = quick_evaluate(
            model_name=model_name,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            aug_weights=Y_vector,
        )
        return acc
    return fitness


# Run experiment for a single model with given augmentation weights
def run_single_model_experiment(
    model_name, X_train, y_train, X_val, y_val, X_test, y_test,
    aug_weights=None, tag="baseline",
):
    """Train and evaluate a single model. Returns (model, metrics, history)."""
    print(f"\n{'#' * 60}")
    print(f"# Training {model_name} [{tag}]")
    print(f"{'#' * 60}")

    save_path = os.path.join(
        config.MODEL_SAVE_DIR, f"{model_name}_{tag}_best.keras"
    )

    model, history = train_single_model(
        model_name=model_name,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        aug_weights=aug_weights,
        save_path=save_path,
    )

    # Plot training curves
    plot_training_history(
        history, f"{model_name}_{tag}",
        save_dir=config.RESULTS_DIR,
    )

    # Evaluate on test set
    preds = model.predict(X_test, verbose=0)
    metrics = compute_metrics(y_test, preds)
    print(f"[{model_name} {tag}] Test accuracy: {metrics['accuracy']:.4f}")

    return model, metrics, preds


# Main experiment

def main():
    set_seed(config.RANDOM_SEED)

    # 1. Load datasets for each input size
    print("\n" + "=" * 60)
    print("STEP 1: Loading datasets")
    print("=" * 60)

    # Load at 224x224 (used by most models)
    (X_train_224, y_train), (X_val_224, y_val), (X_test_224, y_test), class_names = \
        load_dataset(model_name="ResNet50")

    # Load at 299x299 (for InceptionV3)
    (X_train_299, _), (X_val_299, _), (X_test_299, _), _ = \
        load_dataset(model_name="InceptionV3")

    def get_data(model_name):
        """Return (X_train, X_val, X_test) at the correct image size."""
        if model_name == "InceptionV3":
            return X_train_299, X_val_299, X_test_299
        return X_train_224, X_val_224, X_test_224

    # 2. Baseline: Train all models WITHOUT augmentation optimization
    print("\n" + "=" * 60)
    print("STEP 2: Baseline – No augmentation optimization")
    print("=" * 60)

    baseline_models = {}
    baseline_metrics = {}
    baseline_preds = {}

    for model_name in config.MODEL_NAMES:
        X_tr, X_v, X_te = get_data(model_name)
        model, metrics, preds = run_single_model_experiment(
            model_name, X_tr, y_train, X_v, y_val, X_te, y_test,
            aug_weights=None, tag="baseline",
        )
        baseline_models[model_name] = model
        baseline_metrics[model_name] = metrics
        baseline_preds[model_name] = preds

    # Baseline ensemble (equal weights)
    all_baseline_preds = np.mean(
        [baseline_preds[m] for m in config.MODEL_NAMES], axis=0
    )
    baseline_ensemble_metrics = compute_metrics(y_test, all_baseline_preds)
    baseline_metrics["Ensemble_baseline"] = baseline_ensemble_metrics
    print(f"\n[Baseline Ensemble] Test accuracy: {baseline_ensemble_metrics['accuracy']:.4f}")

    # 3. np-VaNSAS optimization
    print("\n" + "=" * 60)
    print("STEP 3: np-VaNSAS Augmentation Optimization")
    print("=" * 60)

    # Use a representative model for fitness evaluation
    fitness_model = "MobileNetV2"  # fast model for optimization
    X_tr_fit, X_v_fit, _ = get_data(fitness_model)
    fitness_fn_np = make_fitness_fn(fitness_model, X_tr_fit, y_train, X_v_fit, y_val)

    np_optimizer = NpVaNSAS(fitness_fn=fitness_fn_np)
    np_result = np_optimizer.optimize()

    plot_vansas_convergence(
        np_result["history"],
        "np-VaNSAS Convergence",
        save_path=os.path.join(config.RESULTS_DIR, "np_vansas_convergence.png"),
    )

    # Save np-VaNSAS results
    np_result_save = {
        "best_weights": np_result["best_weights"].tolist(),
        "best_accuracy": float(np_result["best_accuracy"]),
    }
    with open(os.path.join(config.RESULTS_DIR, "np_vansas_result.json"), "w") as f:
        json.dump(np_result_save, f, indent=2)

    # Train all models with np-VaNSAS augmentation
    np_models = {}
    np_metrics = {}
    np_preds = {}

    for model_name in config.MODEL_NAMES:
        X_tr, X_v, X_te = get_data(model_name)
        model, metrics, preds = run_single_model_experiment(
            model_name, X_tr, y_train, X_v, y_val, X_te, y_test,
            aug_weights=np_result["best_vector"], tag="np_vansas",
        )
        np_models[model_name] = model
        np_metrics[model_name] = metrics
        np_preds[model_name] = preds

    # np-VaNSAS ensemble (optimized weights from augmentation performance)
    all_np_preds = np.mean(
        [np_preds[m] for m in config.MODEL_NAMES], axis=0
    )
    np_ensemble_metrics = compute_metrics(y_test, all_np_preds)
    np_metrics["Ensemble_np_VaNSAS"] = np_ensemble_metrics
    print(f"\n[np-VaNSAS Ensemble] Test accuracy: {np_ensemble_metrics['accuracy']:.4f}")

    # 4. pop-VaNSAS optimization
    print("\n" + "=" * 60)
    print("STEP 4: pop-VaNSAS Augmentation Optimization")
    print("=" * 60)

    fitness_fn_pop = make_fitness_fn(fitness_model, X_tr_fit, y_train, X_v_fit, y_val)

    pop_optimizer = PopVaNSAS(fitness_fn=fitness_fn_pop)
    pop_result = pop_optimizer.optimize()

    plot_vansas_convergence(
        pop_result["history"],
        "pop-VaNSAS Convergence",
        save_path=os.path.join(config.RESULTS_DIR, "pop_vansas_convergence.png"),
    )

    # Save pop-VaNSAS results
    pop_result_save = {
        "best_weights": pop_result["best_weights"].tolist(),
        "best_accuracy": float(pop_result["best_accuracy"]),
    }
    with open(os.path.join(config.RESULTS_DIR, "pop_vansas_result.json"), "w") as f:
        json.dump(pop_result_save, f, indent=2)

    # Train all models with pop-VaNSAS augmentation
    pop_models = {}
    pop_metrics = {}
    pop_preds = {}

    for model_name in config.MODEL_NAMES:
        X_tr, X_v, X_te = get_data(model_name)
        model, metrics, preds = run_single_model_experiment(
            model_name, X_tr, y_train, X_v, y_val, X_te, y_test,
            aug_weights=pop_result["best_vector"], tag="pop_vansas",
        )
        pop_models[model_name] = model
        pop_metrics[model_name] = metrics
        pop_preds[model_name] = preds

    # pop-VaNSAS ensemble
    all_pop_preds = np.mean(
        [pop_preds[m] for m in config.MODEL_NAMES], axis=0
    )
    pop_ensemble_metrics = compute_metrics(y_test, all_pop_preds)
    pop_metrics["Ensemble_pop_VaNSAS"] = pop_ensemble_metrics
    print(f"\n[pop-VaNSAS Ensemble] Test accuracy: {pop_ensemble_metrics['accuracy']:.4f}")

    # ----------------------------------------------------------
    # 5. Comparison and evaluation
    # ----------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 5: Final Comparison")
    print("=" * 60)

    # Build comparison table
    all_results = {}

    # Individual baseline models
    for m in config.MODEL_NAMES:
        all_results[f"{m}_baseline"] = baseline_metrics[m]
    all_results["Ensemble_baseline"] = baseline_ensemble_metrics

    # Individual np-VaNSAS models
    for m in config.MODEL_NAMES:
        all_results[f"{m}_np_VaNSAS"] = np_metrics[m]
    all_results["Ensemble_np_VaNSAS"] = np_ensemble_metrics

    # Individual pop-VaNSAS models
    for m in config.MODEL_NAMES:
        all_results[f"{m}_pop_VaNSAS"] = pop_metrics[m]
    all_results["Ensemble_pop_VaNSAS"] = pop_ensemble_metrics

    comparison_df = build_comparison_table(
        all_results,
        save_path=os.path.join(config.RESULTS_DIR, "comparison_table.csv"),
    )

    # Confusion matrices for ensembles
    for tag, preds_arr, label in [
        ("baseline", all_baseline_preds, "Ensemble Baseline"),
        ("np_vansas", all_np_preds, "Ensemble np-VaNSAS"),
        ("pop_vansas", all_pop_preds, "Ensemble pop-VaNSAS"),
    ]:
        print_classification_report(y_test, preds_arr, class_names, title=label)
        plot_confusion_matrix(
            y_test, preds_arr, class_names,
            title=f"Confusion Matrix – {label}",
            save_path=os.path.join(config.RESULTS_DIR, f"cm_{tag}.png"),
        )

    # ----------------------------------------------------------
    # 6. Ensemble Segmentation (U-Net + Mask R-CNN + DeepLabV3+)
    # ----------------------------------------------------------
    print("\n" + "=" * 60)
    print("STEP 6: Ensemble Image Segmentation with pop-VaNSAS")
    print("=" * 60)

    from segmentation import run_ensemble_segmentation
    seg_results = run_ensemble_segmentation()

    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETE")
    print(f"Results saved to: {config.RESULTS_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
