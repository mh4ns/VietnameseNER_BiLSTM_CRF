from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from src.models.bilstm_crf import BiLSTMCRFPredictor


ROOT = Path(__file__).resolve().parent
CHECKPOINT = Path(__import__("os").environ.get(
    "MODEL_CHECKPOINT",
    ROOT / "checkpoints" / "bilstm_crf" / "best.pt",
))

predictor = None
model_error = None
try:
    predictor = BiLSTMCRFPredictor(CHECKPOINT, device="cpu")
except Exception as exc:
    model_error = str(exc)


class Handler(BaseHTTPRequestHandler):
    server_version = "NERLab/1.0"

    def send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlparse(self.path).path

        if path == "/api/status":
            self.send_json(200, {
                "ready": predictor is not None,
                "checkpoint": str(CHECKPOINT.relative_to(ROOT)) if CHECKPOINT.is_relative_to(ROOT) else str(CHECKPOINT),
                "error": model_error,
            })
            return

        if path == "/":
            path = "/index.html"

        file_path = (ROOT / path.lstrip("/")).resolve()
        if ROOT not in file_path.parents and file_path != ROOT:
            self.send_error(403)
            return
        if not file_path.is_file():
            self.send_error(404)
            return

        content_types = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".svg": "image/svg+xml",
            ".png": "image/png",
            ".jpg": "image/jpeg",
        }
        body = file_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_types.get(file_path.suffix, "application/octet-stream"))
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path != "/api/predict":
            self.send_json(404, {"error": "Không tìm thấy API."})
            return
        if predictor is None:
            self.send_json(503, {"error": model_error or "Mô hình chưa sẵn sàng."})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length > 100_000:
                self.send_json(413, {"error": "Văn bản vượt quá giới hạn 100.000 ký tự."})
                return
            payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
            text = str(payload.get("text", "")).strip()
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.send_json(400, {"error": "Dữ liệu gửi lên không hợp lệ."})
            return

        if not text:
            self.send_json(400, {"error": "Nhập văn bản để chạy suy luận."})
            return
        if len(text) > 100_000:
            self.send_json(413, {"error": "Văn bản vượt quá giới hạn 100.000 ký tự."})
            return

        started = time.perf_counter()
        try:
            token_tags = predictor.predict(text)
            entities = predictor.predict_entities(text)
        except Exception as exc:
            self.send_json(500, {"error": f"Không thể chạy suy luận: {exc}"})
            return
        latency_ms = (time.perf_counter() - started) * 1000

        self.send_json(200, {
            "text": text,
            "tokens": [{"text": token, "tag": tag} for token, tag in token_tags],
            "entities": entities,
            "latency_ms": round(latency_ms, 2),
        })

    def log_message(self, format: str, *args) -> None:
        return


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    print("NER Lab is running at http://127.0.0.1:8000")
    print("Checkpoint:", CHECKPOINT)
    server.serve_forever()
