"""HTTP helpers shared by the advisory server and the standalone gateway."""

import json
from importlib.resources import files

# Pages load only their own script and style, and never appear in a frame.
PAGE_POLICY = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
               "frame-ancestors 'none'; base-uri 'none'; form-action 'self'")


def json_response(handler, status, data):
    body = json.dumps(data, default=str).encode()
    try:
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)
    except (BrokenPipeError, ConnectionResetError):
        pass


def asset_response(handler, name, mime):
    """Send a page asset that ships with the package. Assets hold no data, so they need no token."""
    content = files(__package__).joinpath(name).read_bytes()
    handler.send_response(200)
    handler.send_header("Content-Type", mime + "; charset=utf-8")
    handler.send_header("Content-Length", str(len(content)))
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Content-Security-Policy", PAGE_POLICY)
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.end_headers()
    try:
        handler.wfile.write(content)
    except (BrokenPipeError, ConnectionResetError):
        pass
