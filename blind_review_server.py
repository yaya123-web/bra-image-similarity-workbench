# -*- coding: utf-8 -*-
"""Local HTTP server for blind review submissions."""
from __future__ import annotations
import json, os
from datetime import datetime
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse

BASE = Path(__file__).resolve().parent
WEB = Path(os.environ.get("REVIEW_WEB_DIR", str(BASE / "offline_e2a/experiments/competitor_own_blind_review_v1/web_review")))
SUB = WEB / "submissions.json"
HIST = WEB / "submissions_history.jsonl"


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def log_message(self, fmt, *args):
        print(f"[review] {self.address_string()} {fmt % args}", flush=True)

    def _json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if urlparse(self.path).path == "/api/health":
            return self._json({"ok": True, "web": str(WEB), "submissions": str(SUB)})
        return super().do_GET()

    def do_POST(self):
        if urlparse(self.path).path != "/api/submit":
            return self._json({"error": "not found"}, 404)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(n).decode("utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("decisions"), dict):
                raise ValueError("invalid payload: missing decisions")
            payload["server_received_at"] = datetime.now().isoformat(timespec="seconds")
            SUB.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            with HIST.open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            return self._json({"ok": True, "path": str(SUB), "saved": len(payload["decisions"])})
        except Exception as e:
            return self._json({"error": str(e)}, 400)


def main():
    port = int(os.environ.get("REVIEW_PORT", "8787"))
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Blind review server running: http://127.0.0.1:{port}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
