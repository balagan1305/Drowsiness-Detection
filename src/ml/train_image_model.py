from pathlib import Path
import re

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from skimage.feature import hog


DATA_DIR = Path("data/ml")
MODEL_DIR = Path("models/ml")
OUTPUT_DIR = Path("outputs/ml")

RANDOM_STATE = 42


def get_group(path):
    filename = Path(path).stem
    return re.sub(r"\d+", "", filename).lower()


def load_dataset():
    features = []
    labels = []
    groups = []

    for batch_file in sorted(DATA_DIR.glob("image_batch_*.npz")):
        with np.load(batch_file) as batch:
            images = batch["X"]
            batch_labels = batch["y"]
            paths = batch["paths"]

            for image, label, path in zip(
                images, batch_labels, paths
            ):
                image = image.reshape(64, 64, 3)
                gray = (
                    image[:, :, 0] * 0.299
                    + image[:, :, 1] * 0.587
                    + image[:, :, 2] * 0.114
                )

                descriptor = hog(
                    gray,
                    orientations=9,
                    pixels_per_cell=(8, 8),
                    cells_per_block=(2, 2),
                    feature_vector=True,
                )

                features.append(descriptor)
                labels.append(int(label))
                groups.append(get_group(path))

    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(labels, dtype=np.int8),
        np.asarray(groups),
    )


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading images and extracting HOG features...")
    X, y, groups = load_dataset()

    print("Feature matrix:", X.shape)
    print("Images:", len(y))
    print("Sequence groups:", len(np.unique(groups)))

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=RANDOM_STATE,
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    print("Training images:", len(y_train))
    print("Testing images:", len(y_test))
    print(
        "Train groups:",
        sorted(set(groups[train_idx]))
    )
    print(
        "Test groups:",
        sorted(set(groups[test_idx]))
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=2,
    )

    print("\nTraining Random Forest...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    results = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "f1_score": float(f1_score(y_test, predictions)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix": confusion_matrix(
            y_test, predictions
        ).tolist(),
        "classification_report": classification_report(
            y_test,
            predictions,
            target_names=["Non Drowsy", "Drowsy"],
            output_dict=True,
            zero_division=0,
        ),
        "train_groups": sorted(set(groups[train_idx])),
        "test_groups": sorted(set(groups[test_idx])),
    }

    joblib.dump(
        model,
        MODEL_DIR / "drowsiness_image_classifier.pkl",
    )

    import json

    with open(
        OUTPUT_DIR / "image_model_results.json",
        "w",
    ) as file:
        json.dump(results, file, indent=4)

    print("\nEvaluation results")
    print("Accuracy:", round(results["accuracy"], 4))
    print("F1 score:", round(results["f1_score"], 4))
    print("ROC-AUC:", round(results["roc_auc"], 4))
    print("\nConfusion matrix:")
    print(results["confusion_matrix"])
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Non Drowsy", "Drowsy"],
            zero_division=0,
        )
    )

    print("\nModel saved successfully.")


if __name__ == "__main__":
    main()
