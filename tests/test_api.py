"""Tests for deploy/api/app.py (the skeleton HTTP API).

Run from the repo root:  python3 -m unittest discover -s tests -v
"""

import http.client
import json
import sys
import threading
import unittest
from http.server import HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy" / "api"))

from app import DocsPilotRequestHandler  # noqa: E402


class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), DocsPilotRequestHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def _request(self, method, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.request(method, path, body=body)
        response = conn.getresponse()
        payload = response.read()
        conn.close()
        return response.status, payload

    def test_health_returns_skeleton_status(self):
        status, payload = self._request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload), {"status": "skeleton"})

    def test_ask_returns_answer_and_citations(self):
        status, payload = self._request(
            "POST", "/ask", body=json.dumps({"question": "What is a volume?"})
        )
        self.assertEqual(status, 200)
        data = json.loads(payload)
        self.assertIn("answer", data)
        self.assertIsInstance(data["citations"], list)

    def test_unknown_get_path_is_404(self):
        status, _ = self._request("GET", "/nope")
        self.assertEqual(status, 404)

    def test_unknown_post_path_is_404(self):
        status, _ = self._request("POST", "/nope")
        self.assertEqual(status, 404)


if __name__ == "__main__":
    unittest.main()
