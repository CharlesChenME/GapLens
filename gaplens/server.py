"""Optional local inference. Serve only allowlisted static files and one JSON endpoint."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from urllib.parse import urlsplit

from .predict import Predictor, request

FILES = {
    "/": "text/html",
    "/index.html": "text/html",
    "/icon.svg": "image/svg+xml",
    "/style.css": "text/css",
    "/data.js": "text/javascript",
    "/app.js": "text/javascript",
    "/locale.js": "text/javascript",
    **{
        f"/assets/structure-{lang}-{theme}.webp": "image/webp"
        for lang in ("en", "zh")
        for theme in ("day", "night")
    },
    "/score.js": "text/javascript",
    "/linear.js": "text/javascript",
}


def handler(root, model):
    lock = Lock()
    static = {path: (root / (path.lstrip("/") or "index.html")).read_bytes() for path in FILES}

    class Handler(BaseHTTPRequestHandler):
        timeout = 15

        def log_message(self, format, *args):
            # Leave user-supplied inputs out of the console.
            pass

        def local(self):
            port = self.server.server_port
            return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

        def reply(self, status, data, mime="application/json"):
            payload = (
                data if isinstance(data, bytes) else json.dumps(data, allow_nan=False).encode()
            )
            self.send_response(status)
            self.send_header(
                "Content-Type", mime if mime == "image/webp" else mime + "; charset=utf-8"
            )
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
            )
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            path = urlsplit(self.path).path
            if not self.local():
                return self.reply(403, {"error": "Use the loopback address."})
            if path == "/favicon.ico":
                return self.reply(204, b"", "image/x-icon")
            if path == "/api/status":
                return self.reply(200, {"app": "gaplens", "device": str(model.device)})
            if path not in static:
                return self.reply(404, {"error": "Unknown endpoint."})
            return self.reply(200, static[path], FILES[path])

        def do_POST(self):
            origin = self.headers.get("Origin")
            if not self.local() or (origin and origin != "http://" + self.headers["Host"]):
                return self.reply(403, {"error": "Use the local demo."})
            if self.path != "/api/predict":
                return self.reply(404, {"error": "Unknown endpoint."})
            if self.headers.get_content_type() != "application/json":
                return self.reply(415, {"error": "Expected a JSON body."})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 2048:
                    raise ValueError("Supply one short formula.")
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict) or set(body) - {"formula", "gga"}:
                    raise ValueError("Use formula and optional gga only.")
                item = request(body.get("formula"), body.get("gga"))
                with lock:
                    result = model.predict([item])[0]
                return self.reply(200, result)
            except (ValueError, TypeError, OverflowError) as exc:
                return self.reply(400, {"error": str(exc)})
            except RuntimeError:
                return self.reply(500, {"error": "Local inference failed. Try the CPU device."})

    return Handler


def run(args):
    if not 1 <= args.port <= 65535:
        raise ValueError("Port must be between 1 and 65535.")
    if not (args.docs / "index.html").is_file():
        raise ValueError("Run from the GapLens repository or supply --docs.")
    model = Predictor(args.base, args.device, args.adapter)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler(args.docs, model)) as service:
        print(
            f"GapLens on http://127.0.0.1:{args.port} · {model.device} · Ctrl+C stops the server",
            flush=True,
        )
        try:
            service.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0
