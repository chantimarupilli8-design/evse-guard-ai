"""8-step Data Preprocessing Pipeline matching Report Algorithm 4.2 & Section 5.2.3."""

import csv
import io
import json
import re
from pathlib import Path
from typing import Optional

import numpy as np

from app.config import (
    COLUMN_ALIASES,
    FEATURE_COLUMNS,
    PROTOCOL_MAP,
    SCALER_PATH,
)


def _canonical_header(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_]", "", name.strip().lower().replace(" ", "_").replace("-", "_"))
    if cleaned in COLUMN_ALIASES:
        return COLUMN_ALIASES[cleaned]
    compact = cleaned.replace("_", "")
    return COLUMN_ALIASES.get(compact, cleaned)


def _parse_protocol(val) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip().lower()
    if s == "":
        return None
    if s in PROTOCOL_MAP and isinstance(PROTOCOL_MAP[s], (int, float)):
        return float(PROTOCOL_MAP[s])
    try:
        return float(s)
    except ValueError:
        return 1.0


def _to_float(val, col: str) -> Optional[float]:
    if col == "protocol_code":
        return _parse_protocol(val)
    if val is None:
        return None
    s = str(val).strip().replace(",", "")
    if s == "" or s.lower() in {"na", "nan", "null", "none"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _to_label(val) -> Optional[int]:
    if val is None:
        return None
    s = str(val).strip().lower()
    if s == "":
        return None
    name_map = {
        "normal": 0,
        "normal traffic": 0,
        "dos": 1,
        "dos attack": 1,
        "data tampering": 2,
        "tampering": 2,
        "unauthorized": 3,
        "unauthorized access": 3,
        "malware": 4,
        "malware-related activity": 4,
        "malware related activity": 4,
    }
    if s in name_map:
        return name_map[s]
    try:
        v = int(float(s))
        return v if 0 <= v <= 4 else None
    except ValueError:
        return None


def parse_csv_text(csv_text: str, require_label: bool = False) -> tuple[list[dict], list[int] | None, dict]:
    """Read, validate, deduplicate, encode, and impute missing values from CSV text."""
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
    if not reader.fieldnames:
        raise ValueError("Uploaded CSV file is empty or missing a header row.")

    header_map = {raw: _canonical_header(raw) for raw in reader.fieldnames}
    present_cols = set(header_map.values())
    missing_cols = [c for c in FEATURE_COLUMNS if c not in present_cols]
    if missing_cols:
        raise ValueError(
            f"Missing required feature columns: {', '.join(missing_cols)}. "
            f"Expected: {', '.join(FEATURE_COLUMNS)}"
        )

    has_label = "label" in present_cols
    if require_label and not has_label:
        raise ValueError("Training CSV must include a 'label' column (0-4).")

    raw_rows = list(reader)
    total_input = len(raw_rows)
    if total_input == 0:
        raise ValueError("Uploaded CSV contains no data rows.")

    parsed_rows: list[dict] = []
    parsed_labels: list[int] = []
    seen_keys = set()
    duplicates_removed = 0
    missing_cells = 0

    for row in raw_rows:
        mapped = {}
        for raw_k, v in row.items():
            ck = header_map.get(raw_k)
            if ck:
                mapped[ck] = v

        record = {}
        for col in FEATURE_COLUMNS:
            num = _to_float(mapped.get(col), col)
            if num is None:
                missing_cells += 1
            record[col] = num

        lbl = _to_label(mapped.get("label")) if has_label else None
        if require_label and lbl is None:
            continue

        # Deduplicate exact feature rows (matching Report step 4)
        key = tuple(record[c] for c in FEATURE_COLUMNS)
        if require_label:
            key = key + (lbl,)
        if key in seen_keys:
            duplicates_removed += 1
            continue
        seen_keys.add(key)

        parsed_rows.append(record)
        if has_label:
            parsed_labels.append(lbl if lbl is not None else -1)

    if not parsed_rows:
        raise ValueError("No valid traffic records remained after validation.")

    labels_out = parsed_labels if (has_label and all(x >= 0 for x in parsed_labels)) else None

    stats = {
        "input_rows": total_input,
        "valid_rows": len(parsed_rows),
        "duplicates_removed": duplicates_removed,
        "missing_values_handled": missing_cells,
        "has_label": labels_out is not None,
        "columns_detected": FEATURE_COLUMNS,
    }
    return parsed_rows, labels_out, stats


def fit_scaler(rows: list[dict]) -> dict:
    """Compute training-only statistics for imputation and log-min-max scaling."""
    scaler = {"features": FEATURE_COLUMNS, "medians": {}, "mins": {}, "maxs": {}, "log_features": ["packet_count", "byte_count", "flow_duration"]}
    log_cols = set(scaler["log_features"])

    for col in FEATURE_COLUMNS:
        vals = [r[col] for r in rows if r[col] is not None and not np.isnan(r[col])]
        median = float(np.median(vals)) if vals else 0.0
        scaler["medians"][col] = median
        filled = [r[col] if r[col] is not None else median for r in rows]
        arr = np.array(filled, dtype=np.float32)
        if col in log_cols:
            arr = np.log1p(np.maximum(arr, 0.0))
        scaler["mins"][col] = float(np.min(arr))
        scaler["maxs"][col] = float(np.max(arr))
    return scaler


def save_scaler(scaler: dict, path: Path = SCALER_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scaler, indent=2), encoding="utf-8")


def load_scaler(path: Path = SCALER_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def transform_rows(rows: list[dict], scaler: dict) -> tuple[np.ndarray, list[dict]]:
    """Impute missing values with training medians and apply training scaling."""
    log_cols = set(scaler.get("log_features", ["packet_count", "byte_count", "flow_duration"]))
    cleaned_rows: list[dict] = []
    matrix = np.zeros((len(rows), len(FEATURE_COLUMNS)), dtype=np.float32)

    for i, r in enumerate(rows):
        clean_r = {}
        for j, col in enumerate(FEATURE_COLUMNS):
            val = r.get(col)
            if val is None or (isinstance(val, float) and np.isnan(val)):
                val = scaler["medians"][col]
            val = float(val)
            clean_r[col] = int(val) if col in {"protocol_code", "source_port", "dest_port", "packet_count", "byte_count", "failed_auth_count", "data_change_flag"} else round(val, 2)
            tval = float(np.log1p(max(val, 0.0))) if col in log_cols else val
            mn = scaler["mins"][col]
            mx = scaler["maxs"][col]
            denom = (mx - mn) if (mx - mn) > 1e-6 else 1.0
            matrix[i, j] = np.clip((tval - mn) / denom, -0.25, 1.5)
        cleaned_rows.append(clean_r)
    return matrix, cleaned_rows


def stratified_split(
    rows: list[dict],
    labels: list[int],
    train_ratio: float = 0.8,
    seed: int = 42,
) -> tuple[list[dict], list[int], list[dict], list[int]]:
    """80:20 stratified split ensuring balanced class representation."""
    rng = np.random.default_rng(seed)
    by_class: dict[int, list[int]] = {}
    for idx, lbl in enumerate(labels):
        by_class.setdefault(lbl, []).append(idx)

    train_idx, test_idx = [], []
    for lbl, idxs in sorted(by_class.items()):
        arr = np.array(idxs)
        rng.shuffle(arr)
        cut = max(1, int(len(arr) * train_ratio))
        train_idx.extend(arr[:cut].tolist())
        test_idx.extend(arr[cut:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)

    return (
        [rows[i] for i in train_idx],
        [labels[i] for i in train_idx],
        [rows[i] for i in test_idx],
        [labels[i] for i in test_idx],
    )
