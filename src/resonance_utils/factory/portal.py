"""ss portal: the soundscape factory's web page.

    ss portal [--port 8770]            then open http://127.0.0.1:8770

Every type in the catalog, at every stage (factory/view.py): its seeds, its builds, its pack.
Listen to anything, rate it 1-5, tag it and leave notes (sources/<type>/seeds/feedback.json, in
git, read by Claude with `ss seed <type> feedback`). For the seeded types, accept or reject
candidates and edit their prompts and targets, with Stable Audio 3 samples rendered on demand.
Longer work (scouting, rendering every sample, deploying, validating) runs as background `ss`
jobs (factory/jobs.py), listed in the page with their logs.

Standard library only. It listens on 127.0.0.1 alone, serves its page, its API and audio under
sources/, build/ and deploy/packs/ only, refuses a POST from another origin, and runs only the
`ss` commands jobs.ALLOWED lists.
"""

import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from . import view
from .jobs import Jobs
from .page import PAGE

MIME = {"m4a": "audio/mp4", "mp3": "audio/mpeg", "wav": "audio/wav", "ogg": "audio/ogg", "flac": "audio/flac"}


class Handler(BaseHTTPRequestHandler):
    server_version = "ss-portal"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        if getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)

    def _send(self, code, body, ctype="application/json", extra=None):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _error(self, code, msg):
        self._send(code, dict(error=msg))

    def _media(self, rel):
        """Audio with Range support, so the player can seek in long tracks."""
        path = view.media_path(rel)
        if not path:
            return self._error(404, "no such file")
        size = os.path.getsize(path)
        start, end = 0, size - 1
        rng = self.headers.get("Range", "")
        if rng.startswith("bytes="):
            a, _, b = rng[6:].split(",")[0].partition("-")
            try:
                if a:
                    start, end = int(a), (int(b) if b else size - 1)
                else:
                    start, end = size - int(b), size - 1
            except ValueError:
                return self._error(416, "bad range")
            if not 0 <= start <= end < size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
        n = end - start + 1
        self.send_response(206 if rng else 200)
        self.send_header("Content-Type", MIME.get(path.rsplit(".", 1)[-1].lower(), "application/octet-stream"))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(n))
        if rng:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return None
        with open(path, "rb") as fh:
            fh.seek(start)
            while n > 0:
                chunk = fh.read(min(n, 1 << 20))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return None
                n -= len(chunk)
        return None

    def do_HEAD(self):
        return self.do_GET()

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path in ("/", "/index.html"):
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            if u.path == "/api/types":
                return self._send(200, view.types())
            if u.path == "/api/stage":
                t, stage = q.get("type", [""])[0], q.get("stage", ["seeds"])[0]
                if t not in view.TYPES:
                    return self._error(404, f"no type {t!r}")
                fn = dict(seeds=view.seeds, builds=view.builds, pack=view.pack).get(stage)
                if fn is None:
                    return self._error(404, f"no stage {stage!r}")
                return self._send(200, fn(t))
            if u.path == "/api/jobs":
                jobs = self.server.jobs
                if "log" in q:
                    return self._send(200, dict(log=jobs.log(q["log"][0])))
                return self._send(200, jobs.list())
            if u.path.startswith("/media/"):
                return self._media(unquote(u.path[len("/media/"):]))
            return self._error(404, "not found")
        except SystemExit as e:
            return self._error(400, str(e))

    def do_POST(self):
        origin = self.headers.get("Origin")
        host = self.headers.get("Host", "")
        if origin and urlparse(origin).netloc != host:
            return self._error(403, "cross-origin request refused")
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            path = urlparse(self.path).path
            if path == "/api/jobs":
                j = self.server.jobs.submit(body["argv"], label=body.get("label"), type_id=body.get("type"))
                return self._send(200, j)
            t = body.get("type")
            if t not in view.TYPES:
                return self._error(404, f"no type {t!r}")
            from ..seed.store import SeedStore
            s = SeedStore(t)
            if path == "/api/exclude":             # any item; downstream follows (factory/lineage.py)
                from .lineage import set_excluded
                return self._send(200, dict(done=set_excluded(t, body["ids"], bool(body.get("excluded", True)),
                                                              body.get("note"))))
            if path == "/api/feedback":            # any item of any type: seed, build, pack track
                return self._send(200, s.set_feedback(body["id"], rating=body.get("rating"), tags=body.get("tags"),
                                                      note=body.get("note")))
            if not view.seeded(t):
                return self._error(400, f"{t} keeps its seeds with its generator: read-only here")
            if path == "/api/decide":
                return self._send(200, dict(done=s.decide(body["ids"], body["decision"])))
            if path == "/api/update":
                return self._send(200, s.update(body["id"], prompt=body.get("prompt"), target=body.get("target")))
            if path == "/api/render":
                from ..seed.render import render
                takes = min(6, max(1, int(body.get("takes", 3))))
                return self._send(200, render(s, body["id"], takes=takes, log=lambda *_: None))
            return self._error(404, "not found")
        except SystemExit as e:
            return self._error(400, str(e))
        except (KeyError, ValueError, TypeError) as e:
            return self._error(400, f"bad request: {e}")
        except RuntimeError as e:
            return self._error(500, f"render failed: {e}")
        except OSError as e:
            return self._error(502, f"download or render failed: {e}")


def make_server(port=8770, verbose=False, jobs=None):
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    httpd.verbose = verbose
    httpd.jobs = jobs or Jobs()
    return httpd


def main(argv):
    ap = argparse.ArgumentParser(prog="ss portal")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    httpd = make_server(a.port, a.verbose)
    print(f"soundscape factory on http://127.0.0.1:{a.port}  (Ctrl-C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
