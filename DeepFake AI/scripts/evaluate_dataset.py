"""
Dataset Evaluation Script for Multimodel DeepFake Detection Platform.

This script allows you to evaluate any directory of labelled test images
organized in standard benchmark format:
    dataset/
        real/
            image1.jpg
            image2.png
        fake/
            deepfake1.jpg
            deepfake2.png

It calculates:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix (TP, FP, TN, FN)
- Per-class accuracy
"""

import sys
import argparse
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from services.model_service import predict_image


def evaluate_directory(dataset_dir: Path):
    real_dir = dataset_dir / "real"
    fake_dir = dataset_dir / "fake"

    if not real_dir.exists() and not fake_dir.exists():
        print(f"Error: Dataset directory {dataset_dir} must contain 'real/' and/or 'fake/' subdirectories.")
        return

    tp = 0  # True Positive (Actual Fake, Predicted Fake)
    fp = 0  # False Positive (Actual Real, Predicted Fake)
    tn = 0  # True Negative (Actual Real, Predicted Real)
    fn = 0  # False Negative (Actual Fake, Predicted Real)

    real_images = list(real_dir.glob("*.*")) if real_dir.exists() else []
    fake_images = list(fake_dir.glob("*.*")) if fake_dir.exists() else []

    total_images = len(real_images) + len(fake_images)
    print(f"Starting Evaluation on {total_images} samples ({len(real_images)} Real, {len(fake_images)} Fake)...")
    print("-" * 70)

    # 1. Evaluate REAL samples
    for img_path in real_images:
        res = predict_image(img_path)
        if not res.get("success"):
            print(f"  [SKIP] Could not read {img_path.name}: {res.get('error')}")
            continue
        
        pred = res["prediction"]
        if pred == "REAL":
            tn += 1
            print(f"  [TN] {img_path.name} -> Correctly Predicted REAL ({res['confidence']}%)")
        else:
            fp += 1
            print(f"  [FP] {img_path.name} -> Falsely Flagged as FAKE ({res['confidence']}%)")

    # 2. Evaluate FAKE samples
    for img_path in fake_images:
        res = predict_image(img_path)
        if not res.get("success"):
            print(f"  [SKIP] Could not read {img_path.name}: {res.get('error')}")
            continue

        pred = res["prediction"]
        if pred == "FAKE":
            tp += 1
            print(f"  [TP] {img_path.name} -> Correctly Detected FAKE ({res['confidence']}%)")
        else:
            fn += 1
            print(f"  [FN] {img_path.name} -> Missed Deepfake as REAL ({res['confidence']}%)")

    total_evaluated = tp + fp + tn + fn
    if total_evaluated == 0:
        print("No images were successfully evaluated.")
        return

    # Compute Metrics
    accuracy = (tp + tn) / total_evaluated
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    print("=" * 70)
    print("EVALUATION METRICS SUMMARY")
    print("=" * 70)
    print(f"Total Samples Evaluated: {total_evaluated}")
    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"F1-Score:  {f1 * 100:.2f}%")
    print("-" * 70)
    print("CONFUSION MATRIX:")
    print(f"  True Positives  (TP - Caught Fakes): {tp}")
    print(f"  False Positives (FP - False Alarms): {fp}")
    print(f"  True Negatives  (TN - Verified Real): {tn}")
    print(f"  False Negatives (FN - Missed Fakes): {fn}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate deepfake model against a labelled dataset directory.")
    parser.add_argument("--dataset", type=str, required=True, help="Path to dataset directory containing real/ and fake/ folders")
    args = parser.parse_args()
    evaluate_directory(Path(args.dataset))
