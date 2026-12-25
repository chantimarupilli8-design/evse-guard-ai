"""Standalone script to generate the 5,000-record synthetic dataset and train the Transformer model."""

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
VENDOR_DIR = BASE_DIR / ".vendor"
if VENDOR_DIR.exists():
    sys.path.insert(0, str(VENDOR_DIR))
sys.path.insert(0, str(BASE_DIR))

from app.dataset_gen import ensure_datasets


def main():
    print("[EVSE Guard AI] Ensuring synthetic datasets (5,000 records + 50-record sample)...")
    ensure_datasets()
    try:
        import torch  # noqa: F401
        from app.model import train_model

        print("[EVSE Guard AI] Training PyTorch Transformer Encoder (2 layers, 4 heads, dim 64, 20 epochs)...")
        result = train_model()
    except Exception as exc:
        print(f"[EVSE Guard AI] PyTorch unavailable ({exc}); training from-scratch NumPy Transformer Encoder...")
        from app.numpy_transformer import train_numpy_model

        result = train_numpy_model()

    m = result["metrics"]
    print(
        f"[EVSE Guard AI] Done in {result['training_seconds']}s | Framework: {result['framework']} | "
        f"Test Accuracy: {m['accuracy']}% | "
        f"Macro P: {m['precision_macro']}% | R: {m['recall_macro']}% | F1: {m['f1_macro']}% | "
        f"Correct: {m['correct_predictions']}/{m['total_test_records']}"
    )


if __name__ == "__main__":
    main()
