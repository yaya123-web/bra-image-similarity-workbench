# -*- coding: utf-8 -*-
"""Simple static server for cross-domain candidate selection page."""
from __future__ import annotations
import json, os
from datetime import datetime
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse

BASE = Path(__file__).resolve().parent
WEB = Path(os.environ.get("SELECT_WEB_DIR", BASE / "offline_e2a/experiments/cross_domain_select_v1")).resolve()
PORT = int(os.environ.get("SELECT_PORT", "8801"))


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def log_message(self, fmt, *args):
        print(f"[select] {self.address_string()} {fmt % args}", flush=True)

    def _json(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/health":
            return self._json(200, {"ok": True, "web": str(WEB), "submissions": str(WEB / "submissions.json")})
        return super().do_GET()

    def do_POST(self):
        if urlparse(self.path).path != "/api/submit":
            return self._json(404, {"ok": False, "error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n)
            payload = json.loads(raw.decode("utf-8"))
            payload["server_received_at"] = datetime.now().isoformat(timespec="seconds")
            out = WEB / "submissions.json"
            out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            with (WEB / "submissions_history.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            return self._json(200, {"ok": True, "path": str(out)})
        except Exception as exc:
            return self._json(500, {"ok": False, "error": repr(exc)})


if __name__ == "__main__":
    print(f"serving {WEB} on http://127.0.0.1:{PORT}/", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
