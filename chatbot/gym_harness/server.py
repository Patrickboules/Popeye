"""Chat API and web UI using only the standard library.

POST /api/chat  {"message": "...", "session_id": "optional", "user_id": "optional"}
             -> {"reply": "...", "session_id": "...", "safety": ..., "tools": [...], "references": [...]}
POST /api/reset {"session_id": "...", "user_id": "..."}   deletes that chat; the log, plan and profile stay
GET  /api/history?session_id=...&user_id=...  -> {"messages": [{"user", "reply"}]}
GET  /api/health
GET  /           web chat page
"""
from __future__ import annotations

import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .harness import ChatSession, Harness

STATIC = Path(__file__).resolve().parent / "static" / "index.html"


def make_server(harness: Harness, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    sessions: dict[tuple[str, str], ChatSession] = {}  # by user and chat
    model_lock = threading.Lock()  # one generation at a time; a single local model is not thread-safe

    class Handler(BaseHTTPRequestHandler):
        def _json(self, code: int, obj: dict):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 64_000:
                raise ValueError("request too large")
            return json.loads(self.rfile.read(n) or b"{}")

        def do_GET(self):
            if self.path == "/api/health":
                return self._json(200, {"ok": True, "model": type(harness.model).__name__})
            url = urlsplit(self.path)
            if url.path == "/api/history":
                q = {k: v[0] for k, v in parse_qs(url.query).items()}
                sid = q.get("session_id", "")
                rows = harness.tools.store.messages(q.get("user_id") or sid, sid)
                return self._json(200, {"messages": [{"user": m["user"], "reply": m["reply"]} for m in rows]})
            if url.path in ("/", "/index.html"):
                body = STATIC.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                return self.wfile.write(body)
            self._json(404, {"error": "not found"})

        def do_POST(self):
            try:
                data = self._body()
            except (ValueError, json.JSONDecodeError) as e:
                return self._json(400, {"error": str(e)})
            if self.path == "/api/reset":
                sid = str(data.get("session_id", ""))
                uid = str(data.get("user_id") or sid)
                sessions.pop((uid, sid), None)
                harness.tools.store.delete_chat(uid, sid)
                return self._json(200, {"ok": True})
            if self.path != "/api/chat":
                return self._json(404, {"error": "not found"})
            msg = str(data.get("message", "")).strip()
            if not msg:
                return self._json(400, {"error": "message is required"})
            sid = str(data.get("session_id") or uuid.uuid4())
            uid = str(data.get("user_id") or sid)
            with model_lock:
                sess = sessions.get((uid, sid))
                if sess is None:
                    sess = sessions[uid, sid] = harness.session(uid, sid)
                r = sess.send(msg[:4000])
            self._json(200, {"reply": r.reply, "session_id": sid, "safety": r.safety,
                             "source": r.source, "tools": r.tools, "references": r.references,
                             "latency_s": r.latency_s})

        def log_message(self, fmt, *args):  # quieter console
            pass

    return ThreadingHTTPServer((host, port), Handler)
