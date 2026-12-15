"""Local HTTP server for the P.U.L.S.E. chat UI. Standard library only.

    OMP_NUM_THREADS=1 .venv/bin/python -m chat.server --port 3000

The server starts instantly, then loads the two checkpoints (or trains them once)
in a background thread. ``/api/status`` reports the progress.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chat.brain import ChatBrain, NotReady  # noqa: E402

WEB = Path(__file__).resolve().parent / "web"
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/favicon.svg": ("favicon.svg", "image/svg+xml"),
}


class Handler(BaseHTTPRequestHandler):
    brain: ChatBrain

    def _json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        path = urlparse(self.path).path
        if path == "/api/status":
            self._json(200, self.brain.status())
            return
        entry = STATIC.get(path)
        if entry is None:
            self.send_error(404, "Not found")
            return
        name, content_type = entry
        try:
            data = (WEB / name).read_bytes()
        except OSError:
            self.send_error(500, "Missing web asset")
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:  # noqa: N802
        if urlparse(self.path).path != "/api/chat":
            self.send_error(404, "Not found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > 20_000:
            self._json(400, {"error": "bad_request", "message": "Message invalide."})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._json(400, {"error": "bad_json", "message": "Requête illisible."})
            return
        if not isinstance(payload, dict):
            self._json(400, {"error": "bad_json", "message": "Requête illisible."})
            return
        message = str(payload.get("message", ""))[:500]
        if not message.strip():
            self._json(400, {"error": "empty", "message": "Écrivez un message."})
            return
        try:
            reply = self.brain.chat(message)
        except NotReady:
            body = self.brain.status()
            body.update(error="not_ready", message="Le modèle se prépare encore.")
            self._json(503, body)
            return
        except Exception:
            traceback.print_exc()
            self._json(500, {"error": "model", "message": "Erreur du modèle."})
            return
        self._json(200, asdict(reply))

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass  # keep the terminal for training progress and tracebacks


def serve(host: str = "0.0.0.0", port: int = 3000,
          checkpoint_dir: str | Path = ROOT / "data" / "chat") -> None:
    brain = ChatBrain(
        checkpoint_dir=checkpoint_dir,
        log=lambda message: print(message, flush=True),
    ).start()
    Handler.brain = brain
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    print(f"P.U.L.S.E. chat : http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nchat: arrêt", flush=True)
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P.U.L.S.E. local chat server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=3000)
    parser.add_argument("--checkpoint-dir", default=str(ROOT / "data" / "chat"))
    args = parser.parse_args(argv)
    import torch

    torch.set_num_threads(1)
    serve(args.host, args.port, args.checkpoint_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
