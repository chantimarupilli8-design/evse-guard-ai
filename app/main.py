"""FastAPI backend server for EVSE Guard AI."""

import csv
import io
import json
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.requests import Request

from app.config import (
    BASE_DIR,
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
from app.preprocessing import parse_csv_text

try:
    import torch  # noqa: F401
    from app.model import model_service, train_model
except Exception:
    from app.numpy_transformer import NumpyModelService, train_numpy_model as train_model

    model_service = NumpyModelService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_datasets()
    init_db()
    model_service.ensure_ready()

    # Seed initial demo batch into SQLite if empty so Overview looks alive on first open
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
    yield


app = FastAPI(
    title="EVSE Guard AI",
    description="Transformer-Based EV Charging Cyberattack Detection",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


class PredictSingleRequest(BaseModel):
    flow_duration: float = Field(..., ge=0)
    protocol_code: int = Field(..., ge=1, le=10)
    source_port: int = Field(..., ge=0, le=65535)
    dest_port: int = Field(..., ge=0, le=65535)
    packet_count: float = Field(..., ge=0)
    byte_count: float = Field(..., ge=0)
    avg_packet_size: float = Field(..., ge=0)
    failed_auth_count: float = Field(..., ge=0)
    data_change_flag: int = Field(..., ge=0, le=1)
    save_to_history: bool = True


class RetrainRequest(BaseModel):
    epochs: int = Field(default=20, ge=5, le=50)
    batch_size: int = Field(default=32, ge=16, le=128)
    learning_rate: float = Field(default=0.001, gt=0.00001, le=0.05)
    dropout: float = Field(default=0.1, ge=0.0, le=0.5)
    embed_dim: int = Field(default=64, ge=32, le=128)
    num_heads: int = Field(default=4, ge=2, le=8)
    num_layers: int = Field(default=2, ge=1, le=4)


class DemoBatchRequest(BaseModel):
    count: int = Field(default=50, ge=5, le=500)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "project": PROJECT_METADATA,
        },
    )


@app.get("/api/bootstrap")
async def api_bootstrap():
    model_service.ensure_ready()
    return {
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
    }


@app.get("/api/dashboard")
async def api_dashboard():
    return get_dashboard_summary()


@app.post("/api/predict/csv")
async def api_predict_csv(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    raw_bytes = await file.read()
    if len(raw_bytes) > 15 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File size exceeds 15 MB limit.")

    try:
        csv_text = raw_bytes.decode("utf-8", errors="replace")
        rows, labels, parse_stats = parse_csv_text(csv_text, require_label=False)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Cap stored batch at 2,000 rows for snappy academic dashboard rendering
    if len(rows) > 2000:
        rows = rows[:2000]
        labels = labels[:2000] if labels is not None else None
        parse_stats["truncated_to"] = 2000

    results, batch_eval = model_service.predict_batch(rows, true_labels=labels)
    batch_acc = batch_eval["accuracy"] if batch_eval else None
    batch_id = save_batch_results(
        batch_name=file.filename,
        source_type="CSV Upload",
        results=results,
        batch_accuracy=batch_acc,
    )

    counts = [0, 0, 0, 0, 0]
    for r in results:
        counts[r["predicted_class"]] += 1

    return {
        "batch_id": batch_id,
        "filename": file.filename,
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
    }


@app.post("/api/predict/demo")
async def api_predict_demo(payload: DemoBatchRequest):
    ensure_datasets()
    csv_text = SYNTHETIC_CSV.read_text(encoding="utf-8") if payload.count > 50 else SAMPLE_CSV.read_text(encoding="utf-8")
    rows, labels, parse_stats = parse_csv_text(csv_text, require_label=False)
    rows = rows[: payload.count]
    labels = labels[: payload.count] if labels is not None else None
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

    return {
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
    }


@app.post("/api/predict/single")
async def api_predict_single(req: PredictSingleRequest):
    feature_dict = {
        "flow_duration": req.flow_duration,
        "protocol_code": req.protocol_code,
        "source_port": req.source_port,
        "dest_port": req.dest_port,
        "packet_count": req.packet_count,
        "byte_count": req.byte_count,
        "avg_packet_size": req.avg_packet_size,
        "failed_auth_count": req.failed_auth_count,
        "data_change_flag": req.data_change_flag,
    }
    pred = model_service.predict_single_with_attention(feature_dict)

    if req.save_to_history:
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
    return pred


@app.get("/api/history")
async def api_history(
    class_filter: Optional[int] = Query(default=None),
    status_filter: Optional[str] = Query(default=None),
    batch_id: Optional[int] = Query(default=None),
    search: Optional[str] = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
):
    return query_history(
        class_filter=class_filter,
        status_filter=status_filter,
        batch_id=batch_id,
        search=search,
        limit=limit,
        offset=offset,
    )


@app.delete("/api/history")
async def api_clear_history(batch_id: Optional[int] = Query(default=None)):
    deleted = clear_history(batch_id=batch_id)
    return {"deleted": deleted}


@app.get("/api/history/export")
async def api_export_history(batch_id: Optional[int] = Query(default=None)):
    data = query_history(batch_id=batch_id, limit=5000, offset=0)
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
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=evse_guard_detection_history.csv"},
    )


@app.get("/api/sample-csv")
async def api_sample_csv(full: bool = Query(default=False)):
    ensure_datasets()
    path = SYNTHETIC_CSV if full else SAMPLE_CSV
    filename = "evse_synthetic_5000.csv" if full else "sample_evse_upload.csv"
    return FileResponse(str(path), media_type="text/csv", filename=filename)


@app.get("/api/metrics")
async def api_metrics():
    model_service.ensure_ready()
    return {
        "live": model_service.evaluation,
        "report_reference": REPORT_REFERENCE_METRICS,
    }


@app.post("/api/model/retrain")
async def api_retrain(req: RetrainRequest):
    if req.embed_dim % req.num_heads != 0:
        raise HTTPException(
            status_code=400,
            detail="Embedding dimension must be divisible by the number of attention heads.",
        )
    ensure_datasets()
    evaluation = train_model(
        csv_path=SYNTHETIC_CSV,
        epochs=req.epochs,
        batch_size=req.batch_size,
        learning_rate=req.learning_rate,
        embed_dim=req.embed_dim,
        num_heads=req.num_heads,
        num_layers=req.num_layers,
        dropout=req.dropout,
    )
    model_service.load()
    return {"status": "ok", "live_evaluation": evaluation}


@app.get("/api/health")
async def api_health():
    return {
        "status": "ok",
        "model_loaded": model_service.loaded,
        "framework": model_service.evaluation.get("framework") if model_service.evaluation else "PyTorch",
    }
