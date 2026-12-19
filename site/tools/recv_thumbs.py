"""Save the pictures that tools/shoot_models.html posts, as img/models/<slug>.jpg. Listens on this PC only; stop it when done."""
import http.server
import re
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "img/models"
OUT.mkdir(parents=True, exist_ok=True)


class H(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        name = self.path.strip("/")
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if re.fullmatch(r"[a-z0-9_]+", name):
            (OUT / f"{name}.jpg").write_bytes(body)
        self.send_response(204)
        self.end_headers()

    def log_message(self, *a):
        pass


http.server.HTTPServer(("127.0.0.1", 8799), H).serve_forever()
