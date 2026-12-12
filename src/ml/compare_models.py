from pathlib import Path
import re
import numpy as np

from skimage.feature import hog
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    roc_auc_score,
)

DATA_DIR = Path("data/ml")


def load_data():
    X, y, groups = [], [], []

    for file in sorted(DATA_DIR.glob("image_batch_*.npz")):
        with np.load(file) as batch:
            for image, label, path in zip(
                batch["X"], batch["y"], batch["paths"]
            ):
                image = image.reshape(64, 64, 3)
                gray = (
                    image[:, :, 0] * 0.299
                    + image[:, :, 1] * 0.587
                    + image[:, :, 2] * 0.114
                )

                X.append(hog(
                    gray,
                    orientations=9,
                    pixels_per_cell=(8, 8),
                    cells_per_block=(2, 2),
                ))
                y.append(int(label))
                groups.append(
                    re.sub(r"\d+", "", Path(path).stem).lower()
                )

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y),
        np.asarray(groups),
    )


X, y, groups = load_data()

splitter = GroupShuffleSplit(
    n_splits=1, test_size=0.25, random_state=42
)
train, test = next(splitter.split(X, y, groups))

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=2,
    ),
    "Linear SVM": LinearSVC(
        C=0.1,
        class_weight="balanced",
        random_state=42,
        dual="auto",
        max_iter=5000,
    ),
}

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X[train], y[train])

    predictions = model.predict(X[test])
    scores = (
        model.predict_proba(X[test])[:, 1]
        if hasattr(model, "predict_proba")
        else model.decision_function(X[test])
    )

    print("Accuracy:", round(accuracy_score(y[test], predictions), 4))
    print("Balanced accuracy:", round(
        balanced_accuracy_score(y[test], predictions), 4
    ))
    print("ROC-AUC:", round(roc_auc_score(y[test], scores), 4))
    print(classification_report(
        y[test],
        predictions,
        target_names=["Non Drowsy", "Drowsy"],
        zero_division=0,
    ))
