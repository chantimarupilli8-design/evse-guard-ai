"""Multi-threaded stdlib HTTP server fallback (zero asyncio dependency).

Implements the exact same REST API and serves the identical frontend & SQLite database
when Windows Application Control blocks asyncio's _overlapped.pyd.
"""

import csv
import io
import json
import mimetypes
import os
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

BASE_DIR = Path(__file__).resolve().parent
VENDOR_DIR = BASE_DIR / ".vendor"
if VENDOR_DIR.exists():
    sys.path.insert(0, str(VENDOR_DIR))
sys.path.insert(0, str(BASE_DIR))

from app.config import (
    CLASS_COLORS,
    CLASS_DESCRIPTIONS,
    CLASS_NAMES,
    CLASS_SEVERITY,
    CLASS_SHORT_NAMES,
    DEFAULT_MODEL_CONFIG,
    FEATURE_COLUMNS,
    FEATURE_DISPLAY_NAMES,
    FEATURE_SHORT_NAMES,
    PRESET_SCENARIOS,
    PROJECT_METADATA,
    REPORT_REFERENCE_METRICS,
    SAMPLE_CSV,
    SYNTHETIC_CSV,
)
from app.database import (
    clear_history,
    get_dashboard_summary,
    init_db,
    query_history,
    save_batch_results,
)
from app.dataset_gen import ensure_datasets
from app.numpy_transformer import NumpyModelService, train_numpy_model
from app.preprocessing import parse_csv_text

model_service = NumpyModelService()


def _parse_multipart_file(content_type: str, body: bytes) -> tuple[str, bytes]:
    m = re.search(r'boundary=([^;\s]+)', content_type)
    if not m:
        raise ValueError("Missing multipart boundary")
    boundary = m.group(1).strip('"').encode("utf-8")
    parts = body.split(b"--" + boundary)
    for part in parts:
        if b"Content-Disposition" in part and b"filename=" in part:
            header_end = part.find(b"\r\n\r\n")
            if header_end == -1:
                continue
            headers = part[:header_end].decode("utf-8", errors="replace")
            fn_match = re.search(r'filename="([^"]+)"', headers)
            filename = fn_match.group(1) if fn_match else "uploaded.csv"
            payload = part[header_end + 4 :]
            if payload.endswith(b"\r\n"):
                payload = payload[:-2]
            return filename, payload
    raise ValueError("No CSV file found in uploaded form data.")


class EVSERequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        print(f"[HTTP] {self.address_string()} - {format % args}")

    def _send_json(self, data: dict, status: int = 200):
        raw = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: Path, content_type: str | None = None, download_name: str | None = None):
        if not path.exists() or not path.is_file():
            self._send_json({"detail": "File not found"}, 404)
            return
        data = path.read_bytes()
        ctype = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()
        self.wfile.write(data)

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(length) if length > 0 else b""

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            self._send_file(BASE_DIR / "templates" / "index.html", "text/html; charset=utf-8")
            return

        if path.startswith("/static/"):
            rel = path[len("/static/"):].lstrip("/")
            target = (BASE_DIR / "static" / rel).resolve()
            if not str(target).startswith(str((BASE_DIR / "static").resolve())):
                self._send_json({"detail": "Forbidden"}, 403)
                return
            self._send_file(target)
            return

        if path == "/api/health":
            self._send_json({
                "status": "ok",
                "model_loaded": model_service.loaded,
                "framework": model_service.evaluation.get("framework") if model_service.evaluation else "NumPy Transformer",
            })
            return

        if path == "/api/bootstrap":
            model_service.ensure_ready()
            self._send_json({
                "project": PROJECT_METADATA,
                "features": [
                    {"key": k, "label": FEATURE_DISPLAY_NAMES[k], "short": FEATURE_SHORT_NAMES[i]}
                    for i, k in enumerate(FEATURE_COLUMNS)
                ],
                "classes": [
                    {
                        "id": c,
                        "name": CLASS_NAMES[c],
                        "short": CLASS_SHORT_NAMES[c],
                        "description": CLASS_DESCRIPTIONS[c],
                        "severity": CLASS_SEVERITY[c],
                        "color": CLASS_COLORS[c],
                    }
                    for c in range(5)
                ],
                "presets": PRESET_SCENARIOS,
                "default_model_config": DEFAULT_MODEL_CONFIG,
                "dashboard": get_dashboard_summary(),
                "live_evaluation": model_service.evaluation,
                "report_reference": REPORT_REFERENCE_METRICS,
            })
            return

        if path == "/api/dashboard":
            self._send_json(get_dashboard_summary())
            return

        if path == "/api/metrics":
            model_service.ensure_ready()
            self._send_json({
                "live": model_service.evaluation,
                "report_reference": REPORT_REFERENCE_METRICS,
            })
            return

        if path == "/api/sample-csv":
            ensure_datasets()
            full = qs.get("full", ["false"])[0].lower() == "true"
            fpath = SYNTHETIC_CSV if full else SAMPLE_CSV
            fname = "evse_synthetic_5000.csv" if full else "sample_evse_upload.csv"
            self._send_file(fpath, "text/csv; charset=utf-8", fname)
            return

        if path == "/api/history":
            cf_s = qs.get("class_filter", [None])[0]
            sf = qs.get("status_filter", [None])[0]
            bid_s = qs.get("batch_id", [None])[0]
            search = qs.get("search", [None])[0]
            limit = int(qs.get("limit", ["200"])[0])
            offset = int(qs.get("offset", ["0"])[0])
            self._send_json(query_history(
                class_filter=int(cf_s) if cf_s not in (None, "") else None,
                status_filter=sf if sf else None,
                batch_id=int(bid_s) if bid_s not in (None, "") else None,
                search=search,
                limit=min(max(limit, 1), 1000),
                offset=max(offset, 0),
            ))
            return

        if path == "/api/history/export":
            bid_s = qs.get("batch_id", [None])[0]
            data = query_history(
                batch_id=int(bid_s) if bid_s not in (None, "") else None,
                limit=5000,
                offset=0,
            )
            buf = io.StringIO()
            cols = [
                "id", "batch_id", "timestamp", "source_type",
                "flow_duration", "protocol_code", "source_port", "dest_port",
                "packet_count", "byte_count", "avg_packet_size", "failed_auth_count", "data_change_flag",
                "predicted_class", "predicted_label", "confidence", "status", "severity",
            ]
            writer = csv.DictWriter(buf, fieldnames=cols)
            writer.writeheader()
            for row in data["items"]:
                writer.writerow({c: row.get(c, "") for c in cols})
            raw = buf.getvalue().encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Content-Disposition", 'attachment; filename="evse_guard_detection_history.csv"')
            self.end_headers()
            self.wfile.write(raw)
            return

        self._send_json({"detail": "Not found"}, 404)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/predict/single":
            try:
                body = json.loads(self._read_body().decode("utf-8"))
                feature_dict = {k: float(body[k]) for k in FEATURE_COLUMNS}
                pred = model_service.predict_single_with_attention(feature_dict)
                if body.get("save_to_history", True):
                    save_batch_results(
                        batch_name="Single Flow Inspector",
                        source_type="Live Inspector",
                        results=[{
                            "features": pred["features"],
                            "predicted_class": pred["predicted_class"],
                            "predicted_label": pred["predicted_label"],
                            "confidence": pred["confidence"],
                            "status": pred["status"],
                            "severity": pred["severity"],
                            "prob_array": [p["probability"] for p in pred["probabilities"]],
                        }],
                    )
                self._send_json(pred)
            except Exception as exc:
                self._send_json({"detail": str(exc)}, 400)
            return

        if path == "/api/predict/demo":
            try:
                body = json.loads(self._read_body().decode("utf-8") or "{}")
                count = max(5, min(500, int(body.get("count", 50))))
                ensure_datasets()
                csv_text = (SYNTHETIC_CSV if count > 50 else SAMPLE_CSV).read_text(encoding="utf-8")
                rows, labels, parse_stats = parse_csv_text(csv_text, require_label=False)
                rows = rows[:count]
                labels = labels[:count] if labels is not None else None
                parse_stats["valid_rows"] = len(rows)
                results, batch_eval = model_service.predict_batch(rows, true_labels=labels)
                batch_acc = batch_eval["accuracy"] if batch_eval else None
                batch_id = save_batch_results(
                    batch_name=f"demo_evse_{len(rows)}_records.csv",
                    source_type="Demo Dataset",
                    results=results,
                    batch_accuracy=batch_acc,
                )
                counts = [0, 0, 0, 0, 0]
                for r in results:
                    counts[r["predicted_class"]] += 1
                self._send_json({
                    "batch_id": batch_id,
                    "filename": f"demo_evse_{len(rows)}_records.csv",
                    "parse_stats": parse_stats,
                    "summary": {
                        "total_records": len(results),
                        "class_counts": counts,
                        "normal_count": counts[0],
                        "attacks_total": sum(counts[1:]),
                        "avg_confidence": round(sum(r["confidence"] for r in results) / max(len(results), 1), 2),
                        "batch_accuracy": batch_acc,
                    },
                    "batch_eval": batch_eval,
                    "results": results,
                })
            except Exception as exc:
                self._send_json({"detail": str(exc)}, 400)
            return

        if path == "/api/predict/csv":
            try:
                ctype = self.headers.get("Content-Type", "")
                raw = self._read_body()
                if len(raw) > 15 * 1024 * 1024:
                    raise ValueError("File size exceeds 15 MB limit.")
                filename, file_bytes = _parse_multipart_file(ctype, raw)
                if not filename.lower().endswith(".csv"):
                    raise ValueError("Please upload a valid .csv file.")
                csv_text = file_bytes.decode("utf-8", errors="replace")
                rows, labels, parse_stats = parse_csv_text(csv_text, require_label=False)
                if len(rows) > 2000:
                    rows = rows[:2000]
                    labels = labels[:2000] if labels is not None else None
                    parse_stats["truncated_to"] = 2000
                results, batch_eval = model_service.predict_batch(rows, true_labels=labels)
                batch_acc = batch_eval["accuracy"] if batch_eval else None
                batch_id = save_batch_results(
                    batch_name=filename,
                    source_type="CSV Upload",
                    results=results,
                    batch_accuracy=batch_acc,
                )
                counts = [0, 0, 0, 0, 0]
                for r in results:
                    counts[r["predicted_class"]] += 1
                self._send_json({
                    "batch_id": batch_id,
                    "filename": filename,
                    "parse_stats": parse_stats,
                    "summary": {
                        "total_records": len(results),
                        "class_counts": counts,
                        "normal_count": counts[0],
                        "attacks_total": sum(counts[1:]),
                        "avg_confidence": round(sum(r["confidence"] for r in results) / max(len(results), 1), 2),
                        "batch_accuracy": batch_acc,
                    },
                    "batch_eval": batch_eval,
                    "results": results,
                })
            except Exception as exc:
                self._send_json({"detail": str(exc)}, 400)
            return

        if path == "/api/model/retrain":
            try:
                body = json.loads(self._read_body().decode("utf-8") or "{}")
                embed_dim = int(body.get("embed_dim", 64))
                num_heads = int(body.get("num_heads", 4))
                if embed_dim % num_heads != 0:
                    raise ValueError("Embedding dimension must be divisible by attention heads.")
                evaluation = train_numpy_model(
                    csv_path=SYNTHETIC_CSV,
                    epochs=max(5, min(40, int(body.get("epochs", 20)))),
                    batch_size=max(16, min(128, int(body.get("batch_size", 32)))),
                    learning_rate=float(body.get("learning_rate", 0.001)),
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    num_layers=max(1, min(4, int(body.get("num_layers", 2)))),
                    dropout=float(body.get("dropout", 0.1)),
                )
                model_service.load()
                self._send_json({"status": "ok", "live_evaluation": evaluation})
            except Exception as exc:
                self._send_json({"detail": str(exc)}, 400)
            return

        self._send_json({"detail": "Not found"}, 404)

    def do_DELETE(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/history":
            qs = parse_qs(parsed.query)
            bid_s = qs.get("batch_id", [None])[0]
            deleted = clear_history(batch_id=int(bid_s) if bid_s not in (None, "") else None)
            self._send_json({"deleted": deleted})
            return
        self._send_json({"detail": "Not found"}, 404)


def bootstrap_app():
    ensure_datasets()
    init_db()
    model_service.ensure_ready()
    summary = get_dashboard_summary()
    if summary["total_records"] == 0 and SAMPLE_CSV.exists():
        csv_text = SAMPLE_CSV.read_text(encoding="utf-8")
        rows, labels, _ = parse_csv_text(csv_text, require_label=False)
        results, batch_eval = model_service.predict_batch(rows, true_labels=labels)
        acc = batch_eval["accuracy"] if batch_eval else None
        save_batch_results(
            batch_name="sample_upload.csv (initial demo)",
            source_type="Demo Seed",
            results=results,
            batch_accuracy=acc,
        )


def start_server():
    bootstrap_app()
    host = os.environ.get("EVSE_HOST", "127.0.0.1")
    port = int(os.environ.get("EVSE_PORT", "8000"))
    server = ThreadingHTTPServer((host, port), EVSERequestHandler)
    print(f"[EVSE Guard AI] Running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[EVSE Guard AI] Shutting down.")
    finally:
        server.server_close()


if __name__ == "__main__":
    start_server()
