from pathlib import Path
import cv2
import numpy as np
import pandas as pd

DATASET_PATH = (
    Path.home()
    / "Downloads"
    / "Driver Drowsiness Dataset (DDD)"
)

OUTPUT_PATH = Path("data/ml")
IMAGE_SIZE = (64, 64)
BATCH_SIZE = 500

CLASS_LABELS = {
    "Non Drowsy": 0,
    "Drowsy": 1,
}


def extract_image_features(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        return None

    resized = cv2.resize(image, IMAGE_SIZE)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    return (rgb.astype(np.float32) / 255.0).flatten()


def prepare_dataset():
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    batch_features = []
    batch_labels = []
    batch_paths = []

    batch_number = 0
    skipped = 0

    for category, label in CLASS_LABELS.items():
        category_path = DATASET_PATH / category

        if not category_path.exists():
            raise FileNotFoundError(
                f"Missing dataset folder: {category_path}"
            )

        image_paths = sorted(category_path.glob("*.png"))

        print(f"\nProcessing {category}: {len(image_paths)} images")

        for index, image_path in enumerate(image_paths, start=1):
            features = extract_image_features(image_path)

            if features is None:
                skipped += 1
                continue

            batch_features.append(features)
            batch_labels.append(label)
            batch_paths.append(
                f"{category}/{image_path.name}"
            )

            if len(batch_features) >= BATCH_SIZE:
                save_batch(
                    batch_features,
                    batch_labels,
                    batch_paths,
                    batch_number,
                )

                batch_features.clear()
                batch_labels.clear()
                batch_paths.clear()

                batch_number += 1

            if index % 2000 == 0:
                print(f"  Processed {index}/{len(image_paths)}")

    if batch_features:
        save_batch(
            batch_features,
            batch_labels,
            batch_paths,
            batch_number,
        )

    print("\nDataset preparation completed.")
    print(f"Saved batches: {batch_number + 1}")
    print(f"Skipped images: {skipped}")


def save_batch(features, labels, paths, batch_number):
    feature_array = np.asarray(features, dtype=np.float32)
    label_array = np.asarray(labels, dtype=np.int8)

    np.savez_compressed(
        OUTPUT_PATH / f"image_batch_{batch_number:03d}.npz",
        X=feature_array,
        y=label_array,
        paths=np.asarray(paths),
    )

    print(f"  Saved batch {batch_number:03d}")


if __name__ == "__main__":
    prepare_dataset()
