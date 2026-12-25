"""From-scratch NumPy Transformer Encoder with Multi-Head Self-Attention, Backprop, and Adam.

Implements Report Chapter 4 (Algorithms 4.3, 4.4, 4.5, 4.6) directly in NumPy with zero
external DLL dependencies:
  E = embedding(x) + feature_pos_encoding
  For each encoder layer:
      Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
      MultiHead = Concat(head_1, ..., head_h) W^O
      E = LayerNorm(E + Dropout(MultiHead))
      E = LayerNorm(E + FFN(E))
  logits = Linear(mean_pool(E))
  Loss = CrossEntropy(softmax(logits), y)
  Optimizer = Adam (lr=0.001)
"""

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

from app.config import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    CLASS_SEVERITY,
    CLASS_SHORT_NAMES,
    DEFAULT_MODEL_CONFIG,
    EVAL_PATH,
    FEATURE_COLUMNS,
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

NP_MODEL_PATH = ARTIFACTS_DIR / "transformer_evse_numpy.npz"


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x * x * x)))


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    c = np.sqrt(2.0 / np.pi)
    u = c * (x + 0.044715 * x * x * x)
    th = np.tanh(u)
    sech2 = 1.0 - th * th
    du = c * (1.0 + 3.0 * 0.044715 * x * x)
    return 0.5 * (1.0 + th) + 0.5 * x * sech2 * du


def _layernorm_forward(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = (x - mean) * inv_std
    out = x_hat * gamma + beta
    return out, (x_hat, inv_std, gamma)


def _layernorm_backward(dout: np.ndarray, cache):
    x_hat, inv_std, gamma = cache
    d = dout.shape[-1]
    reduce_axes = tuple(range(dout.ndim - 1))
    dgamma = np.sum(dout * x_hat, axis=reduce_axes)
    dbeta = np.sum(dout, axis=reduce_axes)
    dx_hat = dout * gamma
    dx = (inv_std / d) * (
        d * dx_hat
        - np.sum(dx_hat, axis=-1, keepdims=True)
        - x_hat * np.sum(dx_hat * x_hat, axis=-1, keepdims=True)
    )
    return dx, dgamma, dbeta


class NumpyTransformerModel:
    """Feature-tokenized Multi-Head Self-Attention Transformer in pure NumPy."""

    def __init__(
        self,
        num_features: int = len(FEATURE_COLUMNS),
        embed_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        num_classes: int = 5,
        dropout: float = 0.1,
        seed: int = 42,
    ):
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.num_features = num_features
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.dropout = dropout
        self.rng = np.random.default_rng(seed)

        D = embed_dim
        F = num_features
        C = num_classes
        H = D * 2  # FFN hidden dim

        self.params: dict[str, np.ndarray] = {
            "feat_w": (self.rng.normal(0, 0.12, (F, D))).astype(np.float32),
            "feat_b": np.zeros((F, D), dtype=np.float32),
            "pos_enc": (self.rng.normal(0, 0.05, (1, F, D))).astype(np.float32),
            "in_gamma": np.ones((D,), dtype=np.float32),
            "in_beta": np.zeros((D,), dtype=np.float32),
        }

        s = np.sqrt(1.0 / D)
        for l in range(num_layers):
            p = f"L{l}_"
            self.params[p + "Wq"] = self.rng.normal(0, s, (D, D)).astype(np.float32)
            self.params[p + "Wk"] = self.rng.normal(0, s, (D, D)).astype(np.float32)
            self.params[p + "Wv"] = self.rng.normal(0, s, (D, D)).astype(np.float32)
            self.params[p + "Wo"] = self.rng.normal(0, s, (D, D)).astype(np.float32)
            self.params[p + "n1_g"] = np.ones((D,), dtype=np.float32)
            self.params[p + "n1_b"] = np.zeros((D,), dtype=np.float32)
            self.params[p + "ff1_w"] = self.rng.normal(0, np.sqrt(2.0 / D), (D, H)).astype(np.float32)
            self.params[p + "ff1_b"] = np.zeros((H,), dtype=np.float32)
            self.params[p + "ff2_w"] = self.rng.normal(0, np.sqrt(1.0 / H), (H, D)).astype(np.float32)
            self.params[p + "ff2_b"] = np.zeros((D,), dtype=np.float32)
            self.params[p + "n2_g"] = np.ones((D,), dtype=np.float32)
            self.params[p + "n2_b"] = np.zeros((D,), dtype=np.float32)

        self.params["out_n_g"] = np.ones((D,), dtype=np.float32)
        self.params["out_n_b"] = np.zeros((D,), dtype=np.float32)
        self.params["cls1_w"] = self.rng.normal(0, np.sqrt(2.0 / D), (D, D)).astype(np.float32)
        self.params["cls1_b"] = np.zeros((D,), dtype=np.float32)
        self.params["cls2_w"] = self.rng.normal(0, np.sqrt(1.0 / D), (D, C)).astype(np.float32)
        self.params["cls2_b"] = np.zeros((C,), dtype=np.float32)

        # Adam optimizer state
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0

    def param_count(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def forward(self, x: np.ndarray, training: bool = False, return_attention: bool = False):
        B, F = x.shape
        D = self.embed_dim
        H_heads = self.num_heads
        dk = self.head_dim
        scale = 1.0 / np.sqrt(dk)

        # Embedding + feature position encoding
        e_raw = x[:, :, None] * self.params["feat_w"][None, :, :] + self.params["feat_b"][None, :, :]
        e_pos = e_raw + self.params["pos_enc"]
        e, in_ln_cache = _layernorm_forward(e_pos, self.params["in_gamma"], self.params["in_beta"])

        layer_caches = []
        all_attns = []

        for l in range(self.num_layers):
            p = f"L{l}_"
            Wq, Wk, Wv, Wo = self.params[p + "Wq"], self.params[p + "Wk"], self.params[p + "Wv"], self.params[p + "Wo"]
            Q = e @ Wq  # (B, F, D)
            K = e @ Wk
            V = e @ Wv

            # Split heads -> (B, H, F, dk)
            Qh = Q.reshape(B, F, H_heads, dk).transpose(0, 2, 1, 3)
            Kh = K.reshape(B, F, H_heads, dk).transpose(0, 2, 1, 3)
            Vh = V.reshape(B, F, H_heads, dk).transpose(0, 2, 1, 3)

            scores = (Qh @ Kh.transpose(0, 1, 3, 2)) * scale  # (B, H, F, F)
            attn_w = _softmax(scores, axis=-1)
            if return_attention:
                all_attns.append(attn_w.copy())

            ctx = attn_w @ Vh  # (B, H, F, dk)
            ctx_cat = ctx.transpose(0, 2, 1, 3).reshape(B, F, D)
            attn_out = ctx_cat @ Wo

            if training and self.dropout > 0:
                mask1 = (self.rng.random(attn_out.shape) >= self.dropout).astype(np.float32) / (1.0 - self.dropout)
                attn_drop = attn_out * mask1
            else:
                mask1 = None
                attn_drop = attn_out

            e1, n1_cache = _layernorm_forward(e + attn_drop, self.params[p + "n1_g"], self.params[p + "n1_b"])

            # Feed-forward block
            ff_pre = e1 @ self.params[p + "ff1_w"] + self.params[p + "ff1_b"]
            ff_act = _gelu(ff_pre)
            ff_out = ff_act @ self.params[p + "ff2_w"] + self.params[p + "ff2_b"]

            if training and self.dropout > 0:
                mask2 = (self.rng.random(ff_out.shape) >= self.dropout).astype(np.float32) / (1.0 - self.dropout)
                ff_drop = ff_out * mask2
            else:
                mask2 = None
                ff_drop = ff_out

            e_next, n2_cache = _layernorm_forward(e1 + ff_drop, self.params[p + "n2_g"], self.params[p + "n2_b"])

            layer_caches.append((e, Qh, Kh, Vh, attn_w, ctx_cat, mask1, n1_cache, e1, ff_pre, ff_act, mask2, n2_cache))
            e = e_next

        # Mean pooling + classification head
        pooled = e.mean(axis=1)  # (B, D)
        h_ln, out_ln_cache = _layernorm_forward(pooled, self.params["out_n_g"], self.params["out_n_b"])
        c1_pre = h_ln @ self.params["cls1_w"] + self.params["cls1_b"]
        c1_act = _gelu(c1_pre)
        logits = c1_act @ self.params["cls2_w"] + self.params["cls2_b"]

        cache = (x, in_ln_cache, layer_caches, out_ln_cache, h_ln, c1_pre, c1_act)
        if return_attention:
            return logits, all_attns, cache
        return logits, cache

    def backward_and_step(self, logits: np.ndarray, y: np.ndarray, cache, lr: float = 0.001) -> float:
        B = logits.shape[0]
        probs = _softmax(logits, axis=-1)
        eps = 1e-8
        loss = float(-np.mean(np.log(probs[np.arange(B), y] + eps)))

        dlogits = probs.copy()
        dlogits[np.arange(B), y] -= 1.0
        dlogits /= B

        x, in_ln_cache, layer_caches, out_ln_cache, h_ln, c1_pre, c1_act = cache
        F = self.num_features
        D = self.embed_dim
        H_heads = self.num_heads
        dk = self.head_dim
        scale = 1.0 / np.sqrt(dk)

        grads: dict[str, np.ndarray] = {}

        # Classifier head backward
        grads["cls2_w"] = c1_act.T @ dlogits
        grads["cls2_b"] = dlogits.sum(axis=0)
        dc1_act = dlogits @ self.params["cls2_w"].T
        dc1_pre = dc1_act * _gelu_grad(c1_pre)
        grads["cls1_w"] = h_ln.T @ dc1_pre
        grads["cls1_b"] = dc1_pre.sum(axis=0)
        dh_ln = dc1_pre @ self.params["cls1_w"].T
        dpooled, grads["out_n_g"], grads["out_n_b"] = _layernorm_backward(dh_ln, out_ln_cache)

        de = np.repeat(dpooled[:, None, :] / F, F, axis=1)

        # Encoder layers backward
        for l in reversed(range(self.num_layers)):
            p = f"L{l}_"
            e_in, Qh, Kh, Vh, attn_w, ctx_cat, mask1, n1_cache, e1, ff_pre, ff_act, mask2, n2_cache = layer_caches[l]

            dres2, grads[p + "n2_g"], grads[p + "n2_b"] = _layernorm_backward(de, n2_cache)
            dff_drop = dres2
            dff_out = dff_drop * mask2 if mask2 is not None else dff_drop
            grads[p + "ff2_w"] = np.einsum("bfh,bfd->hd", ff_act, dff_out)
            grads[p + "ff2_b"] = dff_out.sum(axis=(0, 1))
            dff_act = dff_out @ self.params[p + "ff2_w"].T
            dff_pre = dff_act * _gelu_grad(ff_pre)
            grads[p + "ff1_w"] = np.einsum("bfd,bfh->dh", e1, dff_pre)
            grads[p + "ff1_b"] = dff_pre.sum(axis=(0, 1))
            de1 = dres2 + (dff_pre @ self.params[p + "ff1_w"].T)

            dres1, grads[p + "n1_g"], grads[p + "n1_b"] = _layernorm_backward(de1, n1_cache)
            dattn_out = dres1 * mask1 if mask1 is not None else dres1
            grads[p + "Wo"] = np.einsum("bfd,bfe->de", ctx_cat, dattn_out)
            dctx_cat = dattn_out @ self.params[p + "Wo"].T
            dctx = dctx_cat.reshape(B, F, H_heads, dk).transpose(0, 2, 1, 3)

            dattn_w = dctx @ Vh.transpose(0, 1, 3, 2)
            dVh = attn_w.transpose(0, 1, 3, 2) @ dctx

            # Softmax backward
            s_dot = np.sum(dattn_w * attn_w, axis=-1, keepdims=True)
            dscores = attn_w * (dattn_w - s_dot) * scale

            dQh = dscores @ Kh
            dKh = dscores.transpose(0, 1, 3, 2) @ Qh

            dQ = dQh.transpose(0, 2, 1, 3).reshape(B, F, D)
            dK = dKh.transpose(0, 2, 1, 3).reshape(B, F, D)
            dV = dVh.transpose(0, 2, 1, 3).reshape(B, F, D)

            grads[p + "Wq"] = np.einsum("bfd,bfe->de", e_in, dQ)
            grads[p + "Wk"] = np.einsum("bfd,bfe->de", e_in, dK)
            grads[p + "Wv"] = np.einsum("bfd,bfe->de", e_in, dV)

            de = (
                dres1
                + (dQ @ self.params[p + "Wq"].T)
                + (dK @ self.params[p + "Wk"].T)
                + (dV @ self.params[p + "Wv"].T)
            )

        # Input LayerNorm + Embedding backward
        de_pos, grads["in_gamma"], grads["in_beta"] = _layernorm_backward(de, in_ln_cache)
        grads["pos_enc"] = de_pos.sum(axis=0, keepdims=True)
        grads["feat_w"] = np.sum(de_pos * x[:, :, None], axis=0)
        grads["feat_b"] = de_pos.sum(axis=0)

        # Adam update with light gradient clipping
        self.t += 1
        beta1, beta2, eps_a = 0.9, 0.999, 1e-8
        bc1 = 1.0 - beta1 ** self.t
        bc2 = 1.0 - beta2 ** self.t

        for k in self.params:
            g = np.clip(grads[k], -5.0, 5.0)
            self.m[k] = beta1 * self.m[k] + (1.0 - beta1) * g
            self.v[k] = beta2 * self.v[k] + (1.0 - beta2) * (g * g)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps_a)

        return loss

    def save(self, path: Path, config: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: v for k, v in self.params.items()}
        payload["_config_json"] = np.array([json.dumps(config)])
        np.savez_compressed(str(path), **payload)

    @classmethod
    def load(cls, path: Path) -> tuple["NumpyTransformerModel", dict]:
        data = np.load(str(path), allow_pickle=False)
        config = json.loads(str(data["_config_json"][0]))
        model = cls(
            num_features=len(FEATURE_COLUMNS),
            embed_dim=config["embedding_dim"],
            num_heads=config["attention_heads"],
            num_layers=config["encoder_layers"],
            num_classes=config["num_classes"],
            dropout=config["dropout"],
        )
        for k in model.params:
            model.params[k] = data[k].astype(np.float32)
        return model, config


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 5) -> dict:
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


def train_numpy_model(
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
    start_t = time.time()
    rng = np.random.default_rng(seed)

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

    model = NumpyTransformerModel(
        num_features=len(FEATURE_COLUMNS),
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        num_classes=5,
        dropout=dropout,
        seed=seed,
    )

    n_train = len(X_train)
    history = []

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n_train)
        running_loss = 0.0
        correct = 0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            bx = X_train[idx]
            by = y_train[idx]
            logits, cache = model.forward(bx, training=True)
            loss = model.backward_and_step(logits, by, cache, lr=learning_rate)
            running_loss += loss * len(idx)
            correct += int(np.sum(logits.argmax(axis=1) == by))

        train_loss = running_loss / n_train
        train_acc = correct / n_train * 100.0

        test_logits, _ = model.forward(X_test, training=False)
        test_probs = _softmax(test_logits, axis=-1)
        test_loss = float(-np.mean(np.log(test_probs[np.arange(len(y_test)), y_test] + 1e-8)))
        test_preds = test_logits.argmax(axis=1)
        test_acc = float(np.mean(test_preds == y_test) * 100.0)

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "test_loss": round(test_loss, 4),
            "train_acc": round(train_acc, 2),
            "test_acc": round(test_acc, 2),
        })

    final_logits, _ = model.forward(X_test, training=False)
    final_preds = final_logits.argmax(axis=1)
    metrics = compute_metrics(y_test, final_preds, num_classes=5)
    elapsed = round(time.time() - start_t, 2)

    config = {
        "model": "Transformer Encoder (NumPy)",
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

    model.save(NP_MODEL_PATH, config)
    save_scaler(scaler, SCALER_PATH)

    evaluation = {
        "source": "live_executed",
        "framework": f"NumPy {np.__version__} (Transformer)",
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "training_seconds": elapsed,
        "dataset_records": parse_stats["valid_rows"],
        "train_records": len(train_rows),
        "test_records": len(test_rows),
        "config": config,
        "metrics": metrics,
        "history": history,
        "param_count": model.param_count(),
    }
    EVAL_PATH.write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    return evaluation


class NumpyModelService:
    """Inference wrapper matching the exact interface of EVSEModelService."""

    def __init__(self):
        self.model: Optional[NumpyTransformerModel] = None
        self.scaler: Optional[dict] = None
        self.evaluation: Optional[dict] = None
        self.loaded = False

    def load(self) -> bool:
        if not (NP_MODEL_PATH.exists() and SCALER_PATH.exists()):
            self.loaded = False
            return False
        self.model, _ = NumpyTransformerModel.load(NP_MODEL_PATH)
        self.scaler = load_scaler(SCALER_PATH)
        self.evaluation = json.loads(EVAL_PATH.read_text(encoding="utf-8")) if EVAL_PATH.exists() else None
        self.loaded = True
        return True

    def ensure_ready(self) -> None:
        if not self.loaded:
            if not self.load():
                self.evaluation = train_numpy_model()
                self.load()

    def predict_batch(self, rows: list[dict], true_labels: Optional[list[int]] = None) -> tuple[list[dict], Optional[dict]]:
        self.ensure_ready()
        X, cleaned_rows = transform_rows(rows, self.scaler)
        logits, _ = self.model.forward(X, training=False)
        probs = _softmax(logits, axis=-1)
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
        logits, all_attns, _ = self.model.forward(X, training=False, return_attention=True)
        probs = _softmax(logits, axis=-1)[0]
        cls_id = int(probs.argmax())

        last_attn = all_attns[-1][0]
        first_attn = all_attns[0][0]
        avg_last = last_attn.mean(axis=0)
        head_matrices = [
            [[round(float(v), 4) for v in row] for row in head]
            for head in last_attn
        ]

        scaled_vals = {FEATURE_COLUMNS[j]: round(float(X[0, j]), 4) for j in range(len(FEATURE_COLUMNS))}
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
            "logits": [round(float(v), 4) for v in logits[0]],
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
