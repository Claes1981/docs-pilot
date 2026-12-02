"""DocsPilot API — skeleton (course week 2).

Week 3 replaces this with FastAPI:
  GET  /health
  POST /ask  -> RAG answer with citations
The llama.cpp answer-model server runs alongside in the same container.
"""

from http.server import BaseHTTPRequestHandler, HTTPServer


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path == "/ask":
            body = (
                '{"answer": "Skeleton: the RAG pipeline lands in course week 3.", '
                '"citations": []}'
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status": "skeleton"}')
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):  # noqa: ARG002 - keep docker logs quiet
        pass


if __name__ == "__main__":
    print("DocsPilot API skeleton listening on :8000")
    HTTPServer(("0.0.0.0", 8000), Handler).serve_forever()
