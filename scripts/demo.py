"""Local-only CIFAR-10 comparison demo. Run with python -m scripts.demo --open."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit
import webbrowser

import torch

from scripts.demo_inference import Predictor
from src.data import PROJECT_ROOT

WEB = PROJECT_ROOT / "demo"
MAX_UPLOAD = 10 * 1024 * 1024


def make_handler(predictor, web=WEB):
    # Serve only the UI and the named examples. No filesystem browsing or upload storage.
    files = {"/": (web / "index.html", "text/html; charset=utf-8"),
             "/style.css": (web / "style.css", "text/css; charset=utf-8"),
             "/app.js": (web / "app.js", "text/javascript; charset=utf-8")}
    examples = []
    for path in sorted((web / "examples").glob("*.png")):
        index, label = path.stem.split("-", 1)
        url = "/examples/" + path.name
        files[url] = (path, "image/png")
        examples.append({"id": index, "label": label, "url": url})
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def send_body(self, body, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; "
                             "object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(body)

        def reply(self, data, status=200):
            body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_body(body, "application/json; charset=utf-8", status)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/config":
                self.reply({"pairs": predictor.pairs, "examples": examples, "maxBytes": MAX_UPLOAD})
            elif path in files and files[path][0].is_file():
                filename, content_type = files[path]
                self.send_body(filename.read_bytes(), content_type)
            else:
                self.send_error(404)

        def do_POST(self):
            url = urlsplit(self.path)
            if url.path != "/predict":
                self.send_error(404)
                return
            # Reject cross-origin browser requests, including form posts.
            origin = self.headers.get("Origin")
            if origin and origin != "http://" + self.headers.get("Host", ""):
                self.send_error(403)
                return
            try:
                params = parse_qs(url.query)
                pair = (int(params["percent"][0]), int(params["seed"][0]))
                size = int(self.headers.get("Content-Length", 0))
            except (ValueError, KeyError):
                self.reply({"error": "Thiếu hoặc sai thông số ảnh, dữ liệu hoặc seed."}, 400)
                return
            if pair not in predictor.pairs or size < 1:
                self.reply({"error": "Hãy chọn ảnh và cặp mô hình có sẵn."}, 400)
                return
            if size > MAX_UPLOAD:
                self.reply({"error": "Dung lượng ảnh vượt quá 10 MiB."}, 413)
                return
            raw = self.rfile.read(size)
            try:
                with lock:
                    result = predictor.predict(raw, *pair)
            except ValueError as exc:
                self.reply({"error": str(exc)}, 400)
                return
            except (OSError, RuntimeError, KeyError) as exc:
                self.log_error("%s", exc)
                self.reply({"error": "Không thể chạy mô hình. Hãy kiểm tra checkpoint trong thư mục chạy."}, 500)
                return
            self.reply(result)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=PROJECT_ROOT / "runs/stage4-kaggle",
                        help="Thư mục chứa main/ của giai đoạn 4")
    parser.add_argument("--port", type=int, default=8765, help="Cổng nội bộ, dùng 0 để tự chọn cổng trống")
    parser.add_argument("--open", action="store_true", help="Mở trình duyệt khi sẵn sàng")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        predictor = Predictor(args.run_dir)
        server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(predictor))
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Demo ViT và ResNet · {url} · Ctrl+C để dừng", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
