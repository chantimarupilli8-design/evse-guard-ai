"""Unified entry point launcher for EVSE Guard AI.

Uses FastAPI + Uvicorn + PyTorch when supported by the OS, and automatically falls back
to the zero-asyncio ThreadingHTTPServer + from-scratch NumPy Transformer if Windows
Application Control blocks asyncio/_overlapped.pyd.
"""

import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
VENDOR_DIR = BASE_DIR / ".vendor"
if VENDOR_DIR.exists():
    sys.path.insert(0, str(VENDOR_DIR))
sys.path.insert(0, str(BASE_DIR))


def main():
    host = os.environ.get("EVSE_HOST", "127.0.0.1")
    port = int(os.environ.get("EVSE_PORT", "8000"))
    try:
        import uvicorn  # noqa: F401
        import torch  # noqa: F401
        from app.main import app  # noqa: F401

        print(f"[EVSE Guard AI] Starting FastAPI + PyTorch server at http://{host}:{port}")
        uvicorn.run("app.main:app", host=host, port=port, reload=False, log_level="info")
    except Exception as exc:
        print(f"[EVSE Guard AI] FastAPI/PyTorch unavailable ({exc}); starting built-in Transformer HTTP server.")
        from server import start_server

        start_server()


if __name__ == "__main__":
    main()
