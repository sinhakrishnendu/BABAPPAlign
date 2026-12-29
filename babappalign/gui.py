"""``babappalign gui``: a page in the browser, served only to this computer."""

from __future__ import annotations

import argparse
import json
import secrets
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

DATA = Path(__file__).parent / "data"
LIMIT = 50 * 1024 * 1024  # bytes of pasted or dropped sequences


class Jobs:
    """Runs one alignment at a time and remembers its state for the page to read."""

    def __init__(self):
        self.lock = threading.Lock()
        self.state = {"status": "idle"}
        self.report = ""

    def start(self, request: dict) -> bool:
        with self.lock:
            if self.state["status"] == "running":
                return False
            self.state = {"status": "running", "stage": "Checking the sequences", "done": 0, "total": 1}
        threading.Thread(target=self._run, args=(request,), daemon=True).start()
        return True

    def _run(self, request: dict) -> None:
        from babappalign.sequences import InputProblem, parse_fasta, prepare
        from babappalign.weights import DownloadProblem

        try:
            data = prepare(*parse_fasta(str(request.get("fasta", ""))), mode=request.get("mode", "auto"),
                           genetic_code=int(request.get("genetic_code", 1)), skip_bad=bool(request.get("skip_bad")))
            from babappalign.babappalign import align_prepared
            from babappalign.babappascore import esm2_is_cached

            first = "Starting" if esm2_is_cached() else "First run: downloading ESM-2 (2.5 GB, once)"
            self.state = {"status": "running", "stage": first, "done": 0, "total": 1}

            def progress(stage, done, total):
                self.state = {"status": "running", "stage": stage, "done": done, "total": total}

            result = align_prepared(data, progress=progress, refine=bool(request.get("refine")))
            from babappalign.report import report_html

            self.report = report_html(result, str(request.get("title") or "Alignment"))
            self.state = {"status": "finished"}
        except (InputProblem, DownloadProblem) as exc:
            self.state = {"status": "failed", "message": str(exc).replace("add --skip-bad to leave them out",
                          "tick 'Leave out unusable sequences'").replace("set --genetic-code", "choose the genetic code")}
        except Exception as exc:  # the page must always learn that the run ended
            traceback.print_exc()
            self.state = {"status": "failed", "message": f"Something went wrong: {type(exc).__name__}: {exc}"}


def make_server(port: int = 0) -> tuple:
    """A server on 127.0.0.1 and the address of its page. The key in the address keeps other web pages out."""
    from babappalign.sequences import GENETIC_CODES

    key, jobs = secrets.token_urlsafe(16), Jobs()
    codes = "".join(f'<option value="{n}">{n}. {names}</option>' for n, (names, _) in GENETIC_CODES.items())
    page = (DATA / "gui.html").read_text(encoding="utf-8").replace("<!--CODES-->", codes)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body, kind="application/json", status=200):
            raw = body if isinstance(body, bytes) else body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            self.end_headers()
            self.wfile.write(raw)

        def _allowed(self) -> bool:
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            given = parse_qs(urlparse(self.path).query).get("key", [""])[0]
            if host in ("127.0.0.1", "localhost") and secrets.compare_digest(given.encode(), key.encode()):
                return True
            self._send("Open the address that 'babappalign gui' printed.", "text/plain", 403)
            return False

        def do_GET(self):
            if not self._allowed():
                return
            path = urlparse(self.path).path
            if path == "/":
                self._send(page, "text/html")
            elif path == "/state":
                self._send(json.dumps(jobs.state))
            elif path == "/result" and jobs.report:
                self._send(jobs.report, "text/html")
            elif path in ("/example_protein.fasta", "/example_cds.fasta"):
                self._send((DATA / path[1:]).read_bytes(), "text/plain")
            else:
                self._send("Not found", "text/plain", 404)

        def do_POST(self):
            if not self._allowed():
                return
            size = int(self.headers.get("Content-Length") or 0)
            if size > LIMIT:
                self.close_connection = True
                self._send(json.dumps({"error": "That is more than 50 MB of sequences. Use the command line."}), status=413)
                return
            try:
                request = json.loads(self.rfile.read(size))
            except ValueError:
                self._send(json.dumps({"error": "The request could not be read."}), status=400)
                return
            started = jobs.start(request)
            self._send(json.dumps({"started": started} if started else {"error": "An alignment is already running."}),
                       status=200 if started else 409)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    return server, f"http://127.0.0.1:{server.server_address[1]}/?key={key}"


def main(words=None) -> None:
    p = argparse.ArgumentParser(prog="babappalign gui", description="Align sequences from a page in your browser.")
    p.add_argument("--port", type=int, default=0, help="default: any free port")
    p.add_argument("--no-browser", action="store_true", help="only print the address")
    args = p.parse_args(words)
    try:
        server, address = make_server(args.port)
    except OSError as exc:
        raise SystemExit(f"babappalign gui: cannot use port {args.port}: {exc}")
    print(f"BABAPPAlign is open at\n  {address}\nYour sequences stay on this computer. Press Ctrl+C here to stop.", file=sys.stderr)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
    finally:
        server.server_close()
