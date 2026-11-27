"""Local Web Studio UI server for DamageAugment AI (`damage-augment ui`)."""

from __future__ import annotations

from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import webbrowser


STATIC_DIR = Path(__file__).resolve().parent / "static"


def launch_studio_server(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    """Serve the DamageAugment AI Studio web interface locally."""
    if not STATIC_DIR.exists():
        raise FileNotFoundError(f"Studio UI directory not found: {STATIC_DIR}")

    class StudioHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    server = ThreadingHTTPServer((host, port), StudioHandler)
    url = f"http://{host}:{port}/index.html"
    print(f"DamageAugment AI Studio running at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down DamageAugment AI Studio.")
        server.server_close()
