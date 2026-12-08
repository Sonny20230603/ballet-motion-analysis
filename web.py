import json
import os
import re
import subprocess
import threading
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from shutil import copyfileobj
from urllib.parse import quote, unquote, urlsplit
from motion_json import ensure_json

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
lock = threading.Lock()
state = {"running": False, "status": "분석 대기 중"}
lines = deque(maxlen=10)


def convert(url):
    try:
        with subprocess.Popen(
            ["uv", "run", "--python", "3.12", "motion.py", url], cwd=ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace",
            env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"},
        ) as process:
            for line in process.stdout:
                if line.strip():
                    with lock:
                        lines.append(line.strip())
            status = "분석 완료" if process.wait() == 0 else "처리 오류 · 아래 기록을 확인하세요"
    except OSError as exc:
        status = str(exc)
    finally:
        with lock:
            state.update(running=False, status=status)


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, kind, code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            return self.reply((ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/status":
            files = []
            for path in sorted(RESULTS.glob("*/landmarks.csv"), key=lambda p: p.stat().st_mtime, reverse=True):
                title = path.parent.name
                try:
                    title = json.loads((path.parent / "source.json").read_text(encoding="utf-8"))["title"]
                except (OSError, ValueError, KeyError):
                    pass
                motions = [{"name": p.stem, "url": "/movement/" + path.parent.name + "/" + quote(p.name)}
                           for p in sorted((path.parent / "analysis").glob("*.json"))]
                files.append({"title": title, "url": "/csv/" + path.parent.name, "json": "/json/" + path.parent.name, "motions": motions})
            with lock:
                payload = dict(state, logs=list(lines), files=files)
            return self.reply(json.dumps(payload).encode(), "application/json")
        movement = re.fullmatch(r"/movement/([A-Za-z0-9_-]+)/([^/]+)", self.path)
        if movement:
            folder = RESULTS / movement[1] / "analysis"
            name = unquote(movement[2])
            for path in folder.glob("*.json"):
                if path.name == name:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Disposition", "attachment; filename*=UTF-8''" + quote(name))
                    self.end_headers()
                    with path.open("rb") as src:
                        copyfileobj(src, self.wfile)
                    return
            return self.send_error(404)
        match = re.fullmatch(r"/(csv|json)/([A-Za-z0-9_-]+)", self.path)
        if match:
            folder = RESULTS / match[2]
            path = folder / "landmarks.csv"
            if path.is_file():
                if match[1] == "json":
                    try:
                        path = ensure_json(folder)
                    except (ValueError, KeyError, OSError):
                        return self.send_error(500, "Motion JSON export failed")
                name = path.name if match[1] == "json" else f"{match[2]}-landmarks.csv"
                with path.open("rb") as src:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json" if match[1] == "json" else "text/csv; charset=utf-8")
                    self.send_header("Content-Disposition", "attachment; filename*=UTF-8''" + quote(name))
                    self.send_header("Content-Length", str(path.stat().st_size))
                    self.end_headers()
                    copyfileobj(src, self.wfile)
                return
        self.send_error(404)

    def do_POST(self):
        if self.path != "/analyze":
            return self.send_error(404)
        if self.headers.get("Origin") != f"http://127.0.0.1:{self.server.server_port}":
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 8192:
                raise ValueError()
            url = self.rfile.read(size).decode().strip()
            parts = urlsplit(url)
            if parts.scheme != "https" or parts.hostname not in {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}:
                raise ValueError()
        except ValueError:
            return self.reply("유튜브 https 주소를 입력하세요.".encode(), "text/plain; charset=utf-8", 400)
        with lock:
            if state["running"]:
                return self.reply("분석이 진행 중입니다.".encode(), "text/plain; charset=utf-8", 409)
            lines.clear()
            state.update(running=True, status="영상 준비 및 동작 분석 중")
        threading.Thread(target=convert, args=(url,), daemon=True).start()
        self.reply(b"{}", "application/json", 202)


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        address = f"http://127.0.0.1:{server.server_port}"
        print(address, flush=True)
        webbrowser.open(address)
        server.serve_forever()
