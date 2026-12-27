"""Loopback-only bearer-auth proxy for Ollama's Responses-compatible API."""

from __future__ import annotations

import argparse
import hmac
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from agent_lab.config import setting


class OllamaProxyHandler(BaseHTTPRequestHandler):
    api_key: str
    ollama_url: str

    def _reply(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str) -> None:
        self._reply(status, json.dumps({"error": {"message": message, "type": "proxy_error"}}).encode())

    def do_POST(self) -> None:
        if self.path != "/v1/responses":
            self._error(404, "unknown endpoint")
            return
        if not hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {self.api_key}"):
            self._error(401, "invalid API key")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._error(400, "invalid content length")
            return
        if length < 1 or length > 1_048_576:
            self._error(413, "request size must be between 1 byte and 1 MiB")
            return
        request = Request(
            f"{self.ollama_url}/v1/responses",
            data=self.rfile.read(length),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=180) as response:
                self._reply(response.status, response.read())
        except HTTPError as exc:
            self._reply(exc.code, exc.read())
        except URLError:
            self._error(502, "cannot reach local Ollama")


def main() -> None:
    parser = argparse.ArgumentParser(description="Authenticated local Responses API for Ollama")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    args = parser.parse_args()
    api_key = setting("DEEPSEEK_API_KEY")
    if not api_key or api_key == "replace_with_your_key":
        parser.error("configure DEEPSEEK_API_KEY in .env or the environment")
    handler = type("ConfiguredOllamaProxyHandler", (OllamaProxyHandler,), {
        "api_key": api_key,
        "ollama_url": args.ollama_url.rstrip("/"),
    })
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Local authenticated API: http://127.0.0.1:{args.port}/v1", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
