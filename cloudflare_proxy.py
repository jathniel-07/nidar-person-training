#!/usr/bin/env python3
"""Password-gated reverse proxy in front of training_dashboard.py.

cloudflared (Quick Tunnel) -> this proxy (127.0.0.1:8768) -> dashboard (127.0.0.1:8766)

HTTP Basic Auth; password from $DASHBOARD_PASSWORD or the password file.
Stdlib only, like training_dashboard.py itself.

Usage:
  DASHBOARD_PASSWORD=... python3 cloudflare_proxy.py [--port 8768] [--upstream 8766]
"""
import argparse
import base64
import hmac
import http.client
import os
import secrets
import string
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SECRET_DIR = Path.home() / ".local" / "share" / "gpu-dashboard-cf"
PASSWORD_FILE = SECRET_DIR / "password.txt"


def load_password(explicit=""):
    if explicit:
        return explicit
    env = os.environ.get("DASHBOARD_PASSWORD", "")
    if env:
        return env
    if PASSWORD_FILE.exists():
        pw = PASSWORD_FILE.read_text().strip()
        if pw:
            return pw
    # Generate once, persist with restrictive perms so restarts keep the same password.
    alphabet = string.ascii_letters + string.digits
    pw = "".join(secrets.choice(alphabet) for _ in range(20))
    SECRET_DIR.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(SECRET_DIR, 0o700)
    except OSError:
        pass
    PASSWORD_FILE.write_text(pw + "\n")
    try:
        os.chmod(PASSWORD_FILE, 0o600)
    except OSError:
        pass
    return pw


class ProxyHandler(BaseHTTPRequestHandler):
    password = ""
    upstream_host = "127.0.0.1"
    upstream_port = 8766

    def _authorized(self):
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Basic "):
            return False
        try:
            decoded = base64.b64decode(auth[6:]).decode("utf-8", "replace")
        except Exception:
            return False
        user, _, pw = decoded.partition(":")
        # Any username is accepted; the password is the gate.
        return hmac.compare_digest(pw, self.password)

    def _send_401(self):
        body = b"Authentication required.\n"
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="GPU Training Dashboard"')
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/__health":
            body = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if not self._authorized():
            self._send_401()
            return
        try:
            conn = http.client.HTTPConnection(self.upstream_host, self.upstream_port, timeout=30)
            headers = {k: v for k, v in self.headers.items()
                       if k.lower() not in ("host", "authorization", "connection")}
            conn.request("GET", self.path, headers=headers)
            resp = conn.getresponse()
            body = resp.read()
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() in ("transfer-encoding", "connection"):
                    continue
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            conn.close()
        except Exception as e:
            body = f"Upstream dashboard unreachable: {e}\n".encode()
            self.send_response(502)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    do_HEAD = do_GET

    def log_message(self, fmt, *args):
        return


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8768)
    ap.add_argument("--upstream-host", default="127.0.0.1")
    ap.add_argument("--upstream-port", type=int, default=8766)
    ap.add_argument("--password", default="")
    args = ap.parse_args()

    ProxyHandler.password = load_password(args.password)
    ProxyHandler.upstream_host = args.upstream_host
    ProxyHandler.upstream_port = args.upstream_port

    server = ThreadingHTTPServer((args.host, args.port), ProxyHandler)
    print(f"[cf-proxy] http://{args.host}:{args.port} -> http://{args.upstream_host}:{args.upstream_port}", flush=True)
    print(f"[cf-proxy] password file: {PASSWORD_FILE if not args.password and not os.environ.get('DASHBOARD_PASSWORD') else '(from env/arg)'}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
