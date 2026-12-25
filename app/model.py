"""PyTorch Transformer Encoder model with Multi-Head Self-Attention.

Matches Report Chapter 4 (Algorithms 4.3, 4.4, 4.5, 4.6) and Table 5.2.4:
- Feature embedding + learned feature position encoding
- 2 Transformer Encoder layers
- 4 Multi-Head Self-Attention heads
- Embedding dimension: 64
- Dropout: 0.1
- Optimizer: Adam (lr=0.001)
- Batch size: 32, Epochs: 20
- Output classes: 5
"""

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from app.config import (
    CLASS_NAMES,
    CLASS_SEVERITY,
    CLASS_SHORT_NAMES,
    DEFAULT_MODEL_CONFIG,
    EVAL_PATH,
    FEATURE_COLUMNS,
    MODEL_PATH,
    SCALER_PATH,
    SYNTHETIC_CSV,
)
from app.preprocessing import (
    fit_scaler,
    load_scaler,
    parse_csv_text,
    save_scaler,
    stratified_split,
    transform_rows,
)


class TransformerEncoderBlock(nn.Module):
    """Single Transformer encoder layer that exposes attention weights for visualization."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, need_weights: bool = False):
        attn_out, attn_weights = self.attn(
            x, x, x,
            need_weights=need_weights,
            average_attn_weights=False,
        )
        x = self.norm1(x + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x, attn_weights


class EVSETransformerClassifier(nn.Module):
    """Feature-tokenized Transformer classifier for EVSE network traffic intrusion detection."""

    def __init__(
        self,
        num_features: int = len(FEATURE_COLUMNS),
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        num_classes: int = 5,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_features = num_features
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.num_classes = num_classes

        # Per-feature scalar projection + learned feature-identity/position encoding
        self.feature_weight = nn.Parameter(torch.randn(num_features, embed_dim) * 0.08)
        self.feature_bias = nn.Parameter(torch.zeros(num_features, embed_dim))
        self.pos_encoding = nn.Parameter(torch.randn(1, num_features, embed_dim) * 0.04)
        self.input_norm = nn.LayerNorm(embed_dim)

        self.layers = nn.ModuleList([
            TransformerEncoderBlock(embed_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])

        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        # x: (batch, num_features) -> (batch, num_features, embed_dim)
        e = x.unsqueeze(-1) * self.feature_weight.unsqueeze(0) + self.feature_bias.unsqueeze(0)
        e = self.input_norm(e + self.pos_encoding)

        all_attns = []
        for layer in self.layers:
            e, attn_w = layer(e, need_weights=return_attention)
            if return_attention and attn_w is not None:
                all_attns.append(attn_w)

        pooled = e.mean(dim=1)
        logits = self.head(pooled)
        if return_attention:
            return logits, all_attns
        return logits


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 5) -> dict:
    """Compute Accuracy, Confusion Matrix, and per-class & macro Precision/Recall/F1."""
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1

    total = int(cm.sum())
    correct = int(np.trace(cm))
    accuracy = round((correct / total * 100.0) if total > 0 else 0.0, 2)

    per_class = []
    precisions, recalls, f1s = [], [], []
    for c in range(num_classes):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        tn = int(total - tp - fp - fn)
        prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        per_class.append({
            "class_id": c,
            "name": CLASS_NAMES[c],
            "short_name": CLASS_SHORT_NAMES[c],
            "precision": round(prec, 2),
            "recall": round(rec, 2),
            "f1": round(f1, 2),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "support": int(cm[c, :].sum()),
        })

    return {
        "total_test_records": total,
        "correct_predictions": correct,
        "misclassified": total - correct,
        "accuracy": accuracy,
        "precision_macro": round(float(np.mean(precisions)), 2),
        "recall_macro": round(float(np.mean(recalls)), 2),
        "f1_macro": round(float(np.mean(f1s)), 2),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "class_distribution": [int(cm[c, :].sum()) for c in range(num_classes)],
    }


def train_model(
    csv_path: Path = SYNTHETIC_CSV,
    epochs: int = DEFAULT_MODEL_CONFIG["epochs"],
    batch_size: int = DEFAULT_MODEL_CONFIG["batch_size"],
    learning_rate: float = DEFAULT_MODEL_CONFIG["learning_rate"],
    embed_dim: int = DEFAULT_MODEL_CONFIG["embedding_dim"],
    num_heads: int = DEFAULT_MODEL_CONFIG["attention_heads"],
    num_layers: int = DEFAULT_MODEL_CONFIG["encoder_layers"],
    dropout: float = DEFAULT_MODEL_CONFIG["dropout"],
    seed: int = 42,
) -> dict:
    """Train the PyTorch Transformer model and persist weights, scaler, and evaluation."""
    start_t = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    csv_text = csv_path.read_text(encoding="utf-8")
    rows, labels, parse_stats = parse_csv_text(csv_text, require_label=True)
    train_rows, train_labels, test_rows, test_labels = stratified_split(
        rows, labels, train_ratio=0.8, seed=seed
    )

    scaler = fit_scaler(train_rows)
    X_train, _ = transform_rows(train_rows, scaler)
    X_test, _ = transform_rows(test_rows, scaler)
    y_train = np.array(train_labels, dtype=np.int64)
    y_test = np.array(test_labels, dtype=np.int64)

    device = torch.device("cpu")
    model = EVSETransformerClassifier(
        num_features=len(FEATURE_COLUMNS),
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        num_classes=5,
        dropout=dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    X_test_t = torch.from_numpy(X_test).to(device)
    y_test_t = torch.from_numpy(y_test).to(device)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * bx.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == by).sum().item())
            total += bx.size(0)

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1) * 100.0

        model.eval()
        with torch.no_grad():
            test_logits = model(X_test_t)
            test_loss = float(criterion(test_logits, y_test_t).item())
            test_preds = test_logits.argmax(dim=1)
            test_acc = float((test_preds == y_test_t).sum().item()) / len(y_test) * 100.0

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "test_loss": round(test_loss, 4),
            "train_acc": round(train_acc, 2),
            "test_acc": round(test_acc, 2),
        })

    # Final evaluation
    model.eval()
    with torch.no_grad():
        final_logits = model(X_test_t)
        final_preds = final_logits.argmax(dim=1).cpu().numpy()

    metrics = compute_metrics(y_test, final_preds, num_classes=5)
    elapsed = round(time.time() - start_t, 2)

    config = {
        "model": "Transformer Encoder (PyTorch)",
        "encoder_layers": num_layers,
        "attention_heads": num_heads,
        "embedding_dim": embed_dim,
        "batch_size": batch_size,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "dropout": dropout,
        "optimizer": "Adam",
        "num_classes": 5,
        "train_split": 0.8,
        "test_split": 0.2,
    }

    checkpoint = {
        "state_dict": model.state_dict(),
        "config": config,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, MODEL_PATH)
    save_scaler(scaler, SCALER_PATH)

    evaluation = {
        "source": "live_executed",
        "framework": f"PyTorch {torch.__version__}",
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "training_seconds": elapsed,
        "dataset_records": parse_stats["valid_rows"],
        "train_records": len(train_rows),
        "test_records": len(test_rows),
        "config": config,
        "metrics": metrics,
        "history": history,
        "param_count": sum(p.numel() for p in model.parameters()),
    }
    EVAL_PATH.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    return evaluation


class EVSEModelService:
    """Thread-safe wrapper for loading the trained model and running predictions."""

    def __init__(self):
        self.model: Optional[EVSETransformerClassifier] = None
        self.scaler: Optional[dict] = None
        self.evaluation: Optional[dict] = None
        self.loaded = False

    def load(self) -> bool:
        if not (MODEL_PATH.exists() and SCALER_PATH.exists()):
            self.loaded = False
            return False
        checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        cfg = checkpoint["config"]
        model = EVSETransformerClassifier(
            num_features=len(FEATURE_COLUMNS),
            embed_dim=cfg["embedding_dim"],
            num_heads=cfg["attention_heads"],
            num_layers=cfg["encoder_layers"],
            num_classes=cfg["num_classes"],
            dropout=cfg["dropout"],
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        self.model = model
        self.scaler = load_scaler(SCALER_PATH)
        self.evaluation = json.loads(EVAL_PATH.read_text(encoding="utf-8")) if EVAL_PATH.exists() else None
        self.loaded = True
        return True

    def ensure_ready(self) -> None:
        if not self.loaded:
            if not self.load():
                self.evaluation = train_model()
                self.load()

    def predict_batch(self, rows: list[dict], true_labels: Optional[list[int]] = None) -> tuple[list[dict], Optional[dict]]:
        self.ensure_ready()
        X, cleaned_rows = transform_rows(rows, self.scaler)
        with torch.no_grad():
            logits = self.model(torch.from_numpy(X))
            probs = torch.softmax(logits, dim=1).numpy()
            preds = probs.argmax(axis=1)

        results = []
        for i, clean_r in enumerate(cleaned_rows):
            cls_id = int(preds[i])
            prob_vec = [round(float(p) * 100.0, 2) for p in probs[i]]
            item = {
                "row_index": i + 1,
                "features": clean_r,
                "predicted_class": cls_id,
                "predicted_label": CLASS_NAMES[cls_id],
                "predicted_short": CLASS_SHORT_NAMES[cls_id],
                "confidence": prob_vec[cls_id],
                "status": "Safe" if cls_id == 0 else "Attack",
                "severity": CLASS_SEVERITY[cls_id],
                "probabilities": {CLASS_NAMES[c]: prob_vec[c] for c in range(5)},
                "prob_array": prob_vec,
            }
            if true_labels is not None and i < len(true_labels):
                tl = int(true_labels[i])
                item["true_class"] = tl
                item["true_label"] = CLASS_NAMES[tl]
                item["correct"] = (tl == cls_id)
            results.append(item)

        batch_eval = None
        if true_labels is not None and len(true_labels) == len(rows):
            batch_eval = compute_metrics(np.array(true_labels), preds, num_classes=5)
        return results, batch_eval

    def predict_single_with_attention(self, feature_dict: dict) -> dict:
        self.ensure_ready()
        X, cleaned_rows = transform_rows([feature_dict], self.scaler)
        with torch.no_grad():
            logits, all_attns = self.model(torch.from_numpy(X), return_attention=True)
            probs = torch.softmax(logits, dim=1).numpy()[0]
            cls_id = int(probs.argmax())

        # Extract last-layer attention weights: (1, num_heads, F, F) -> (num_heads, F, F)
        last_attn = all_attns[-1][0].numpy()
        first_attn = all_attns[0][0].numpy()
        avg_last = last_attn.mean(axis=0)
        head_matrices = [
            [[round(float(v), 4) for v in row] for row in head]
            for head in last_attn
        ]

        # Normalized scaled feature values for explainability
        scaled_vals = {FEATURE_COLUMNS[j]: round(float(X[0, j]), 4) for j in range(len(FEATURE_COLUMNS))}

        # Most attended features overall (column sum importance)
        col_importance = avg_last.mean(axis=0)
        feature_importance = sorted(
            [
                {"feature": FEATURE_COLUMNS[j], "weight": round(float(col_importance[j]) * 100.0, 2)}
                for j in range(len(FEATURE_COLUMNS))
            ],
            key=lambda x: x["weight"],
            reverse=True,
        )

        return {
            "features": cleaned_rows[0],
            "scaled_features": scaled_vals,
            "predicted_class": cls_id,
            "predicted_label": CLASS_NAMES[cls_id],
            "predicted_short": CLASS_SHORT_NAMES[cls_id],
            "confidence": round(float(probs[cls_id]) * 100.0, 2),
            "status": "Safe" if cls_id == 0 else "Attack",
            "severity": CLASS_SEVERITY[cls_id],
            "logits": [round(float(v), 4) for v in logits[0].numpy()],
            "probabilities": [
                {"class_id": c, "name": CLASS_NAMES[c], "short": CLASS_SHORT_NAMES[c], "probability": round(float(probs[c]) * 100.0, 2)}
                for c in range(5)
            ],
            "attention": {
                "last_layer_avg": [[round(float(v), 4) for v in row] for row in avg_last],
                "first_layer_avg": [[round(float(v), 4) for v in row] for row in first_attn.mean(axis=0)],
                "heads": head_matrices,
                "feature_importance": feature_importance,
            },
        }


model_service = EVSEModelService()
