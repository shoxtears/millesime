"""Serve the static copy on port 3100 under its base path, as GitHub Pages would.

python3 web/scripts/serve.py web/out [/millesime]
"""

import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

PORT = 3100


class Handler(SimpleHTTPRequestHandler):
    base = ""

    def send_head(self):  # noqa: ANN201 -- the stdlib's own return type
        if not self.path.startswith(f"{self.base}/"):
            self.send_error(404)
            return None
        self.path = self.path[len(self.base) :]
        return super().send_head()

    def log_message(self, format: str, *args: object) -> None:
        pass


def main() -> None:
    Handler.base = sys.argv[2].rstrip("/") if len(sys.argv) > 2 else ""
    server = ThreadingHTTPServer(("127.0.0.1", PORT), partial(Handler, directory=sys.argv[1]))
    print(f"http://localhost:{PORT}{Handler.base}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
