"""Offline HTTP entry point for the AIMA thesis prototype."""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import ipaddress
import json
import mimetypes
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from prototype.demo import load_demo
from prototype.evaluation import evaluation
from prototype.imaging import native_detail, polygon, views
from prototype.service import Screening

STATIC = Path(__file__).with_name("static")


class Server(ThreadingHTTPServer):
    def __init__(self, address, panel_demo, segmenter=None):
        self.panel_demo = panel_demo
        self.screening = Screening(segmenter)
        self.lock = threading.RLock()
        super().__init__(address, Handler)
        self.allowed_hosts = {f"{address[0]}:{self.server_port}"}
        if address[0] == "127.0.0.1":
            self.allowed_hosts.add(f"localhost:{self.server_port}")

    def service_actions(self):
        if self.lock.acquire(blocking=False):
            try:
                self.screening.expire()
            finally:
                self.lock.release()


class Handler(BaseHTTPRequestHandler):
    timeout = 45

    def log_message(self, *args):
        pass  # Image names, tokens and individual predictions stay out of request logs.

    def reply(self,status,data,kind="application/json"):
        body = json.dumps(data,allow_nan=False).encode() if kind=="application/json" else data
        self.send_response(status)
        self.send_header("Content-Type",kind)
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Security-Policy","default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def authorized(self):
        host = self.headers.get("Host","")
        origin = self.headers.get("Origin")
        return host in self.server.allowed_hosts and (not origin or origin == "http://"+host)

    def do_GET(self):
        if not self.authorized():
            return self.reply(403,{"error":"Open the local server address directly."})
        path = urlsplit(self.path).path
        if path == "/api/config":
            return self.reply(200,{"panelDemo":self.server.panel_demo,
                                   "automaticSegmentation":self.server.screening.segmenter is not None})
        if path == "/api/evaluation":
            return self.reply(200,evaluation())
        if path == "/api/guides" and self.server.panel_demo:
            with self.server.lock:
                guides = {}
                for s,r in load_demo().items():
                    v = views(r["rgb"],polygon(r["rgb"],r["points"]),r["points"])
                    guides[s] = {k:v[k] for k in ("overlay","mask")}
            return self.reply(200,guides)
        name = "index.html" if path == "/" else path.removeprefix("/")
        if name in {"index.html","app.js","editor.js","style.css","evaluation.js"}:
            return self.reply(200,(STATIC/name).read_bytes(),mimetypes.guess_type(name)[0] or "text/plain")
        return self.reply(404,{"error":"Page unavailable."})

    def do_POST(self):
        if not self.authorized():
            return self.reply(403,{"error":"Use the same local address as the application."})
        route = urlsplit(self.path)
        upload = route.path == "/api/upload"
        try:
            content_type = self.headers.get_content_type()
            if content_type != ("application/octet-stream" if upload else "application/json"):
                return self.reply(415,{"error":"Unsupported request type."})
            length = int(self.headers.get("Content-Length",0))
            if not 0 < length <= (64*1024**2 if upload else 128*1024):
                return self.reply(413,{"error":"Select an original smaller than 64 MiB or reduce the polygon vertex count."})
            with self.server.lock:
                content = self.rfile.read(length)
                if len(content) != length:
                    raise ValueError("The upload was interrupted.")
                s = self.server.screening
                if upload:
                    q = parse_qs(route.query)
                    out = s.upload(content,q["format"][0].lower(),q["site"][0])
                else:
                    data = json.loads(content)
                    if not isinstance(data,dict):
                        raise ValueError("Invalid request.")
                    if route.path == "/api/demo" and self.server.panel_demo:
                        out = s.demo()
                    elif route.path == "/api/detail":
                        out = {"image": native_detail(s.get(data["token"]).rgb)}
                    elif route.path == "/api/segment":
                        out = s.suggest(data["token"])
                    elif route.path == "/api/segment/manual":
                        out = s.discard_suggestion(data["token"])
                    elif route.path == "/api/review":
                        out = s.review(data["token"],data["points"],data.get("central"))
                    elif route.path == "/api/screen":
                        out = s.screen(data["tokens"],data.get("same"))
                    elif route.path == "/api/remove":
                        s.samples.pop(data["token"],None)
                        out = {"removed":True}
                    else:
                        return self.reply(404,{"error":"Operation unavailable."})
            self.reply(200,out)
        except (BrokenPipeError,ConnectionResetError):
            return
        except (ValueError,KeyError,TypeError,IndexError,OSError) as error:
            # Do not echo native decoder messages, paths, file bytes or supplied IDs.
            message = str(error) if isinstance(error,ValueError) and not upload and len(str(error)) < 160 else ""
            if upload:
                message = "Use an unmodified DNG, HEIC or single 8-bit RGB photograph. Nail uploads require an ICC profile or explicit sRGB tag."
            self.reply(400,{"error":message or "Unable to process this input. Check the image and outline."})
        except Exception:
            self.reply(422,{"error":"Processing failed. Try the unmodified original and confirm the tissue outline."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host",default="127.0.0.1")
    parser.add_argument("--port",type=int,default=8768)
    parser.add_argument("--panel-demo",action="store_true",help="Enable the cleared local panel image pair and guide.")
    parser.add_argument("--segmentation-bundle",type=Path,
                        help="Enable development auto-outline proposals from the private fit receipt.")
    args = parser.parse_args()
    segmenter = None
    if args.segmentation_bundle:
        from prototype.segmentation import Segmenter
        segmenter = Segmenter(args.segmentation_bundle)
    address = ipaddress.IPv4Address(args.host)
    if not (address.is_private and not address.is_unspecified and not address.is_link_local):
        parser.error("Choose loopback or the Mac's private Wi-Fi IPv4 address.")
    with Server((args.host,args.port),args.panel_demo,segmenter) as server:
        print(f"AIMA is ready at http://{args.host}:{server.server_port}",flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
