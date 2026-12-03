import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GridSearchCV

from data_preprocessing import OUTPUT_NPZ_PATH, TARGET_LABELS, run_preprocessing
from mlp import build_mlp

warnings.filterwarnings("ignore", category=ConvergenceWarning)

PLOTS_DIR = Path(__file__).resolve().parent / "plots"
PLOT_COLOR = "#1f4e79"
PARAM_LABELS = {
    "hidden_layer_sizes": "Neurony w warstwie ukrytej",
    "activation": "Aktywacja",
    "learning_rate_init": "Learning rate",
    "alpha": "Alpha (L2)",
    "solver": "Solver",
}

PARAM_GRID = {
    "hidden_layer_sizes": [(32,), (64,), (100,)],
    "activation": ["relu", "tanh"],
    "learning_rate_init": [0.01, 0.001],
    "alpha": [1e-4, 1e-3],
    "solver": ["adam", "sgd"],
}
CV_FOLDS = 3


def load_splits():
    if not OUTPUT_NPZ_PATH.is_file():
        run_preprocessing()
    data = np.load(OUTPUT_NPZ_PATH)
    return (
        data["x_train"],
        data["y_train"],
        data["x_val"],
        data["y_val"],
        data["x_test"],
        data["y_test"],
    )


def search_hyperparameters(x_train, y_train):
    model = build_mlp(max_iter=200)
    model.set_params(early_stopping=True, n_iter_no_change=10, validation_fraction=0.1)
    search = GridSearchCV(
        estimator=model,
        param_grid=PARAM_GRID,
        cv=CV_FOLDS,
        scoring="accuracy",
        n_jobs=-1,
        refit=True,
        verbose=1,
    )
    search.fit(x_train, y_train)
    return search


def print_best_params(search):
    print("Najlepsze hiperparametry:")
    for name, value in search.best_params_.items():
        print(f"  {name}: {value}")
    print(f"Dokładność CV: {search.best_score_ * 100:.2f}%")


def same_param(left, right):
    if isinstance(right, tuple):
        return tuple(left) == tuple(right)
    return left == right


def format_param(value):
    if isinstance(value, tuple):
        return str(value[0]) if len(value) == 1 else str(value)
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def scores_for_param(search, name, value):
    results = search.cv_results_
    return np.array([
        score
        for params, score in zip(results["params"], results["mean_test_score"])
        if same_param(params[name], value)
    ])


def print_parameter_summary(search):
    print("\nWpływ hiperparametrów (dokładność CV):")
    for name, values in PARAM_GRID.items():
        print(f"{PARAM_LABELS[name]}:")
        for value in values:
            scores = scores_for_param(search, name, value)
            print(
                f"  {format_param(value)}: "
                f"średnia {scores.mean() * 100:.2f}%, "
                f"najlepsza {scores.max() * 100:.2f}%"
            )


def save_figure(fig, file_name):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOTS_DIR / file_name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wykres: {path}")


def plot_learning_curve(model):
    validation_scores = getattr(model, "validation_scores_", None)
    has_validation = validation_scores is not None and len(validation_scores) > 0
    fig, axes = plt.subplots(1, 2 if has_validation else 1, figsize=(10 if has_validation else 6, 4), squeeze=False)
    loss_iterations = np.arange(1, len(model.loss_curve_) + 1)
    axes[0, 0].plot(loss_iterations, model.loss_curve_, color=PLOT_COLOR)
    axes[0, 0].set_title("Strata treningowa")
    axes[0, 0].set_xlabel("Iteracja")
    axes[0, 0].set_ylabel("Strata")
    if has_validation:
        validation_iterations = np.arange(1, len(validation_scores) + 1)
        axes[0, 1].plot(validation_iterations, validation_scores, color=PLOT_COLOR)
        axes[0, 1].set_title("Wewnętrzna walidacja")
        axes[0, 1].set_xlabel("Iteracja")
        axes[0, 1].set_ylabel("Dokładność")
    save_figure(fig, "learning_curve.png")


def plot_split_scores(model, x_train, y_train, x_val, y_val, x_test, y_test):
    names = ["Trening", "Walidacja", "Test"]
    scores = np.array([
        model.score(x_train, y_train),
        model.score(x_val, y_val),
        model.score(x_test, y_test),
    ]) * 100
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(names, scores, color=["#1f4e79", "#4f81bd", "#8fb4d9"])
    ax.bar_label(bars, fmt="%.2f%%", padding=3)
    ax.set_ylim(min(80, scores.min() - 5), 100)
    ax.set_ylabel("Dokładność [%]")
    ax.set_title("Dokładność najlepszego modelu")
    save_figure(fig, "split_accuracy.png")


def print_precision_and_f1(y, predictions):
    report = classification_report(
        y,
        predictions,
        target_names=TARGET_LABELS,
        digits=3,
        output_dict=True,
    )
    row_names = (*TARGET_LABELS, "accuracy", "avg")
    name_width = max(len(name) for name in row_names)
    print(f"{'':>{name_width}}{'precision':>11}{'f1-score':>11}")
    for name in TARGET_LABELS:
        row = report[name]
        print(f"{name:>{name_width}}{row['precision']:11.3f}{row['f1-score']:11.3f}")
    print(f"{'accuracy':>{name_width}}{'':>11}{report['accuracy']:11.3f}")
    row = report["macro avg"]
    print(f"{'avg':>{name_width}}{row['precision']:11.3f}{row['f1-score']:11.3f}")


def save_confusion_matrix(y, predictions, split_name):
    matrix = confusion_matrix(y, predictions)
    fig, ax = plt.subplots(figsize=(8, 7))
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=TARGET_LABELS)
    display.plot(ax=ax, cmap="Blues", colorbar=True, xticks_rotation=45)
    ax.set_title(f"Macierz pomyłek — {split_name}")
    fig.tight_layout()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOTS_DIR / f"{split_name.lower()}_confusion_matrix.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Macierz pomyłek: {path}")


def assess_split(model, x, y, split_name):
    predictions = model.predict(x)
    accuracy = accuracy_score(y, predictions)
    print(f"\n{split_name}")
    print(f"Dokładność: {accuracy * 100:.2f}%")
    save_confusion_matrix(y, predictions, split_name)
    print_precision_and_f1(y, predictions)
    return accuracy


def train_and_assess():
    x_train, y_train, x_val, y_val, x_test, y_test = load_splits()
    search = search_hyperparameters(x_train, y_train)
    print_best_params(search)
    print_parameter_summary(search)
    model = search.best_estimator_
    plot_learning_curve(model)
    plot_split_scores(model, x_train, y_train, x_val, y_val, x_test, y_test)
    assess_split(model, x_val, y_val, "Walidacja")
    assess_split(model, x_test, y_test, "Test")


if __name__ == "__main__":
    train_and_assess()
