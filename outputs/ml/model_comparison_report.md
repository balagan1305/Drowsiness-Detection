# DRIVEGUARD AI – Machine Learning Model Comparison

## 1. Objective

Evaluate traditional machine learning approaches for classifying driver drowsiness using facial image features.

Two models were compared:
- Random Forest Classifier
- Linear Support Vector Machine (Linear SVM)

## 2. Dataset

- Dataset: Driver Drowsiness Dataset (DDD)
- Total images: 41,793
- Drowsy images: 22,348
- Non-Drowsy images: 19,445
- Image dimensions: 227 × 227 pixels
- Preprocessing: Resize to 64 × 64 and normalize pixel values.
- Feature extraction: Histogram of Oriented Gradients (HOG).
- HOG feature dimensions: 1,764.

## 3. Evaluation Method

- GroupShuffleSplit was used.
- Training proportion: 75%
- Testing proportion: 25%
- Random state: 42
- Training images: 30,493
- Testing images: 11,300
- Training groups: b, c, d, e, f, g, h, k, l, n, o, p, q, s, t, u, w, x, y, zb, zc
- Testing groups: a, i, j, m, r, v, za

The filename-prefix groups are not verified driver identities. Therefore, this evaluation does not establish driver-independent generalization.

## 4. Model Comparison

| Metric | Random Forest | Linear SVM |
|---|---:|---:|
| Accuracy | 57.15% | 45.98% |
| Balanced Accuracy | 59.09% | 47.85% |
| ROC-AUC | 64.87% | 47.27% |
| Drowsy Recall | 85.56% | 73.00% |

## 5. Random Forest Classification Report

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Non-Drowsy | 72.36% | 32.63% | 44.98% |
| Drowsy | 52.29% | 85.56% | 64.91% |

Confusion matrix:

| Actual / Predicted | Non-Drowsy | Drowsy |
|---|---:|---:|
| Non-Drowsy | 1,979 | 4,086 |
| Drowsy | 756 | 4,479 |

## 6. Observations

- Random Forest outperformed Linear SVM across the reported metrics.
- Random Forest identified a high proportion of drowsy images.
- However, its Non-Drowsy recall was low, resulting in many false-positive classifications.
- Linear SVM did not demonstrate satisfactory classification performance.
- Some filename groups contained only one class, indicating possible group-related sampling bias.

## 7. Conclusion

Random Forest was the stronger of the two experimental image classifiers. However, neither model achieved sufficiently balanced performance to justify integration into the live drowsiness-monitoring system.

The image dataset contains individual labelled frames rather than verified continuous driving sequences. It cannot directly train or validate temporal signals such as blink frequency, eye-closure duration, yawn duration, and head movement.

The image classifier is therefore retained as an experimental component, not as a validated real-time drowsiness detector.

## 8. Limitations

- Dataset licence is currently listed as unknown.
- Filename groups are not confirmed driver identities.
- Results are specific to this dataset and split.
- Real-world driving performance has not been established.
- No automotive safety certification or real-world safety claim is made.
