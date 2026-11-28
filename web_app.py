"""
web_app.py - Vein Finder Web Application & Local Server
Part of the Modular Vein Finder (Damar Aşkarlayıcı) Prototype | by Mahammad

Launches a responsive interactive Web App in the browser with:
- Interactive Virtual Arm Scanner (click/drag across different skin areas to reveal unique branching veins)
- 15-20 cm LED Illumination Simulation (inverse-square falloff, beam spread, glare)
- Real-time Vein Detection Pipeline (Side-by-Side, AR Laser Green, Grayscale, Heatmap, Quad)
- Live Webcam support for testing on real skin
- Full Azerbaijani language interface & 'by Mahammad' branding.
"""

import os
import sys
import webbrowser
import threading
import time
from http.server import HTTPServer, SimpleHTTPRequestHandler


class VeinFinderHTTPRequestHandler(SimpleHTTPRequestHandler):
    """Custom HTTP handler serving index.html by default with proper MIME types."""

    def __init__(self, *args, **kwargs):
        directory = os.path.dirname(os.path.abspath(__file__))
        super().__init__(*args, directory=directory, **kwargs)

    def do_GET(self):
        # Redirect root to index.html
        if self.path == '/' or self.path == '':
            self.path = '/index.html'
        return super().do_GET()

    def log_message(self, format, *args):
        # Suppress noisy GET log output for high performance
        pass


def start_server(port: int = 8000, open_browser: bool = True):
    server_address = ('', port)
    try:
        httpd = HTTPServer(server_address, VeinFinderHTTPRequestHandler)
    except OSError:
        # If port 8000 is occupied, try 8080
        port = 8080
        server_address = ('', port)
        httpd = HTTPServer(server_address, VeinFinderHTTPRequestHandler)

    url = f"http://localhost:{port}"

    print("=" * 65)
    print("  VEIN FINDER (DAMAR AŞKARLAYICI) - WEB APP SERVER")
    print(f"  Ünvan: {url}")
    print("  Müəllif: by Mahammad")
    print("  Çıxış üçün: Ctrl + C basın")
    print("=" * 65)

    if open_browser:
        def _open():
            time.sleep(0.5)
            print(f"[Brauzer] {url} avtomatik açılır...")
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[Server] Dayandırıldı.")
        httpd.server_close()


if __name__ == '__main__':
    port = 8000
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        port = int(sys.argv[1])
    start_server(port=port, open_browser=True)
