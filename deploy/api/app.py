"""DocsPilot API — skeleton (course week 2).

Week 3 replaces this with FastAPI:
  GET  /health
  POST /ask  -> RAG answer with citations
The llama.cpp answer-model server runs alongside in the same container.
"""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer

HOST = "0.0.0.0"
PORT = 8000
HEALTH_PATH = "/health"
ASK_PATH = "/ask"
SKELETON_ANSWER = "Skeleton: the RAG pipeline lands in course week 3."


class DocsPilotRequestHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path == ASK_PATH:
            self._send_json_response(200, {"answer": SKELETON_ANSWER, "citations": []})
        else:
            self._send_not_found()

    def do_GET(self):
        if self.path == HEALTH_PATH:
            self._send_json_response(200, {"status": "skeleton"})
        else:
            self._send_not_found()

    def _send_json_response(self, status_code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def _send_not_found(self) -> None:
        self.send_response(404)
        self.end_headers()

    def log_message(self, format, *args):  # noqa: ARG002 - keep docker logs quiet
        pass


def main() -> None:
    print(f"DocsPilot API skeleton listening on :{PORT}")
    HTTPServer((HOST, PORT), DocsPilotRequestHandler).serve_forever()


if __name__ == "__main__":
    main()
