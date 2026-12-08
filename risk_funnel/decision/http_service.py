import json
from http.server import BaseHTTPRequestHandler, HTTPServer


def server(runtime, port):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/decide":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 65536:
                    raise ValueError("Invalid request size")
                body = runtime.decide(json.loads(self.rfile.read(length)))
                status = 200
            except (ValueError, TypeError) as exc:
                body, status = {"error": str(exc)}, 400
            content = json.dumps(body, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args):
            pass
    return HTTPServer(("127.0.0.1", port), Handler)
