"""Single-command launcher for the local Sign Language Recognition web app."""

from __future__ import annotations

import argparse
import os
import socket
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import uvicorn  # noqa: E402


def _port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) != 0


def _pick_port(host: str, requested: int | None) -> int:
    if requested is not None:
        return requested
    for cand in range(8000, 8021):
        if _port_is_free(host, cand):
            if cand != 8000:
                print(f"[INFO] Port 8000 is already in use; using {cand} instead.")
            return cand
    return 8000


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the local Sign Recognition web app.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default 127.0.0.1).")
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Bind port (defaults to 8000, or first free port in 8000-8020).",
    )
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development.")
    args = parser.parse_args()

    out_dir = PROJECT_ROOT / "webapp" / "frontend" / "out"
    if not out_dir.is_dir():
        print(
            "[WARN] Next.js static build not found at webapp/frontend/out. "
            "Run `cd webapp/frontend && npm run build` so FastAPI serves the UI."
        )

    port = _pick_port(args.host, args.port)
    url = f"http://{args.host}:{port}"
    print(f"Sign Recognition Local App running at: {url}")
    print(f"OpenAPI docs available at: {url}/docs")
    uvicorn.run(
        "webapp.app:app",
        host=args.host,
        port=port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
