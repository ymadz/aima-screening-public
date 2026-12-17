"""Local, append-only review of the eleven Phase 1 identity candidates."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import secrets
import tempfile
from uuid import uuid4

import cv2
from PIL import Image
import tifffile

from prototype.inference import decode_original
from src.local_eyelid_validation import load_manual_pair, sha256, strict_csv
from .evaluate import load_freeze
from .prepare import ASSETS, DUPLICATES, HOME, PRIVATE, ROOT, snapshot

DATASET = PRIVATE / "phase1_2026-12-04"
DATASET_SHA = "0fc4d2d231df1b5bf6441d44f6f34dad149da88db12917c9bdeeb904cfdda8b8"
REVIEW = PRIVATE / "identity_review_2026-12-06"
STATIC = HOME / "review_ui"
DECISIONS = {"different": "Confirmed different participants",
             "same": "Confirmed same participant",
             "linkage": "Duplicate acquisition or incorrect linkage",
             "uncertain": "Uncertain or requires further investigation"}
EVIDENCE = {"acquisition_log", "coding_register", "custodian_confirmation", "other_documentary"}
ASSET_PINS = ("original_source_sha256", "annotation_image_sha256", "roi_sha256", "mask_sha256")


def load_queue():
    cases, _ = load_freeze(DATASET, DATASET_SHA)
    by_case = {(r["subject_id"], r["modality"]): r for r in cases}
    rows = json.loads((DATASET / "near_duplicate_review_private.json").read_text())
    pairs = {}
    for row in rows:
        if row["distinct_sources_attested"]:
            continue
        a, b = [by_case[(row[f"subject_{side}"], row[f"site_{side}"])] for side in ("a", "b")]
        if (a["modality"] != "nail" or b["modality"] != "nail" or a["outer_fold"] == b["outer_fold"]
                or not row["crosses_outer_fold"] or not 0 <= row["hamming"] <= 6):
            raise ValueError("Invalid candidate in frozen identity queue")
        pairs[f"pair-{len(pairs)+1:02d}"] = (a, b, row["hamming"])
    if len(pairs) != 11:
        raise ValueError("Unexpected frozen identity queue size")
    return pairs


def pair_binding(pair):
    return [{k: row[k] for k in ("subject_id", "modality", "outer_fold", *ASSET_PINS)} for row in pair[:2]]


def history(directory, pair_id, pair):
    previous = None
    result = []
    for path in sorted(directory.glob(f"{pair_id}_*.json")):
        if path.is_symlink():
            raise ValueError("Unexpected link in decision history")
        digest = sha256(path)
        row = json.loads(path.read_text())
        if (row["dataset_sha256"] != DATASET_SHA or row["pair_id"] != pair_id
                or row["pair"] != pair_binding(pair) or row["previous_sha256"] != previous
                or row["hamming"] != pair[2] or row["schema_version"] != 1
                or row["decision"] not in DECISIONS or not row["authorized_reviewer_attested"]
                or not row["reviewer"].strip() or not row["notes"].strip()
                or (row["decision"] != "uncertain" and row["evidence"] not in EVIDENCE)):
            raise ValueError("Decision history failed provenance validation")
        previous = digest
        result.append({**row, "sha256": digest})
    return result


def save_decision(directory, pair_id, pair, reviewer, payload):
    directory.mkdir(exist_ok=True, mode=0o700)
    with (directory / ".review.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return append_decision(directory, pair_id, pair, reviewer, payload)


def append_decision(directory, pair_id, pair, reviewer, payload):
    decision = payload.get("decision")
    evidence = payload.get("evidence")
    notes = payload.get("notes")
    if decision not in DECISIONS or payload.get("authorized") is not True:
        raise ValueError("Select a disposition and attest that you are authorized to review this pair.")
    if not isinstance(notes, str) or not 3 <= len(notes.strip()) <= 4000:
        raise ValueError("Enter evidence or the open question in the notes field.")
    if evidence not in EVIDENCE and not (decision == "uncertain" and evidence == "pending"):
        raise ValueError("Select documentary evidence for a definite disposition.")
    existing = history(directory, pair_id, pair)
    previous = existing[-1]["sha256"] if existing else None
    if payload.get("previous_sha256") != previous:
        raise ValueError("Another decision was saved. Reload this pair before recording a revision.")
    for case in pair[:2]:
        for field, digest_key in ASSETS.items():
            snapshot(ROOT / case[field], case[digest_key])
    now = datetime.now(timezone.utc)
    record = {"schema_version": 1, "dataset_sha256": DATASET_SHA, "pair_id": pair_id,
              "pair": pair_binding(pair), "hamming": pair[2], "previous_sha256": previous,
              "reviewer": reviewer, "authorized_reviewer_attested": True,
              "created_utc": now.isoformat(), "decision": decision, "evidence": evidence,
              "notes": notes.strip(), "recorded_via": "loopback_identity_review",
              "implementation_sha256": sha256(Path(__file__))}
    target = directory / f'{pair_id}_{now.strftime("%Y%m%dT%H%M%S%fZ")}_{uuid4().hex}.json'
    with tempfile.NamedTemporaryFile(dir=directory, mode="w", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
        os.link(handle.name, target)
    return {**record, "sha256": sha256(target)}


def review_status(pairs, directory):
    counts = Counter()
    for pair_id, pair in pairs.items():
        events = history(directory, pair_id, pair)
        counts[events[-1]["decision"] if events else "pending"] += 1
    return dict(counts)


def historical_reviews():
    name = "duplicate_review_confirmed_2026-10-10.csv"
    path = DUPLICATES / name
    pins = json.loads((HOME / "source_pins.json").read_text())
    snapshot(path, pins[str(path.relative_to(ROOT))])
    return strict_csv(path)


def acquisition_date(source, image):
    fields = []
    model = ""
    original = ""
    try:
        if source.suffix.lower() == ".dng":
            with tifffile.TiffFile(source) as raw:
                tags = raw.pages[0].tags
                exif = tags.valueof(34665, {})
                if isinstance(exif, dict) and exif.get("DateTimeOriginal"):
                    fields.append((str(exif["DateTimeOriginal"]), "source EXIF DateTimeOriginal"))
                model = str(tags.valueof(272, ""))
        if image is not None:
            exif = image.getexif()
            original = exif.get_ifd(34665).get(36867, "") or exif.get(36867, "")
            if original:
                fields.append((str(original), "embedded EXIF DateTimeOriginal"))
            model = model or str(exif.get(272, ""))
    except (OSError, ValueError, TypeError, KeyError):
        pass
    date, date_source = fields[0] if fields else ("Unavailable", "No capture timestamp found")
    return date, date_source, model or "Unavailable"


@lru_cache(maxsize=10)
def evidence_images(case_json):
    row = json.loads(case_json)
    for field, digest_key in ASSETS.items():
        snapshot(ROOT / row[field], row[digest_key])
    source = ROOT / row["source_image_path"]
    rendered = decode_original(source)
    full = Image.fromarray(rendered.managed())
    date, date_source, camera = acquisition_date(source, full)
    renderer = ("Oriented DNG embedded preview, ICC-managed to sRGB" if source.suffix.lower() == ".dng"
                else "Oriented original via macOS ColorSync")
    rgb, mask = load_manual_pair(ROOT / row["annotation_image_path"], ROOT / row["mask_path"])
    x, y, width, height = cv2.boundingRect(mask)
    margin = round(max(width, height) * .12)
    crop = Image.fromarray(rgb).crop((max(0, x-margin), max(0, y-margin),
                                     min(rgb.shape[1], x+width+margin), min(rgb.shape[0], y+height+margin)))
    dimensions = list(full.size)
    full.thumbnail((1450, 1450), Image.Resampling.LANCZOS)
    views = {}
    for name, image in (("original", full), ("crop", crop)):
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=92)
        views[name] = buffer.getvalue()
    views["meta"] = {"participant": row["subject_id"], "fold": row["outer_fold"],
                     "filename": source.name, "date": date, "date_source": date_source,
                     "camera": camera, "dimensions": dimensions, "renderer": renderer}
    return views


class ReviewHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        return

    def reply(self, status, body, content_type="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; script-src 'self'; style-src 'self'; "
                         "img-src blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def authorized(self, post=False):
        return (self.headers.get("Host") == self.server.host
                and (not post or self.headers.get("Origin") == f"http://{self.server.host}")
                and secrets.compare_digest(self.headers.get("Authorization", "").encode(),
                                            f"Bearer {self.server.token}".encode()))

    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            self.reply(403, {"error": "Open the link printed by the local server."})
            return
        assets = {"/": ("index.html", "text/html; charset=utf-8"),
                  "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                  "/style.css": ("style.css", "text/css; charset=utf-8")}
        if self.path in assets:
            name, mime = assets[self.path]
            self.reply(200, (STATIC / name).read_bytes(), mime)
            return
        if not self.authorized():
            self.reply(403, {"error": "Open the private link printed by the local server."})
            return
        try:
            path = self.path.split("/")
            directory = self.server.directory
            if self.path == "/api/queue":
                counts = []
                for key, value in self.server.pairs.items():
                    events = history(directory, key, value)
                    counts.append({"id": key, "decision": events[-1]["decision"] if events else "pending"})
                self.reply(200, {"pairs": counts, "reviewer": self.server.reviewer})
            elif len(path) == 3 and path[1] == "pair":
                pair = self.server.pairs[path[2]]
                details = [evidence_images(json.dumps(r, sort_keys=True))["meta"] for r in pair[:2]]
                previous = [{"decision": row["decision"], "reviewer": row["reviewer"], "date": row["reviewed_on"]}
                            for row in self.server.prior
                            if {row["subject_id_a"], row["subject_id_b"]} ==
                               {pair[0]["subject_id"], pair[1]["subject_id"]}]
                self.reply(200, {"people": details, "hamming": pair[2], "prior": previous,
                                 "history": history(directory, path[2], pair)})
            elif len(path) == 5 and path[1] == "image" and path[3] in {"0", "1"} and path[4] in {"original", "crop"}:
                case = self.server.pairs[path[2]][int(path[3])]
                blob = evidence_images(json.dumps(case, sort_keys=True))[path[4]]
                self.reply(200, blob, "image/jpeg")
            else:
                self.reply(404, {"error": "The requested review item is unavailable."})
        except (KeyError, ValueError, OSError):
            self.reply(409, {"error": "The image or receipt could not be verified. Check the pinned local inputs."})

    def do_POST(self):
        if not self.authorized(post=True):
            self.reply(403, {"error": "Use the private reviewer link on this Mac."})
            return
        key = self.path.removeprefix("/decision/")
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if (not self.path.startswith("/decision/") or not 0 < size <= 24576
                    or self.headers.get_content_type() != "application/json"):
                raise ValueError("Invalid decision request.")
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload, dict):
                raise ValueError("Invalid decision record.")
            decision = save_decision(self.server.directory, key, self.server.pairs[key],
                                     self.server.reviewer, payload)
            self.reply(201, decision)
        except (KeyError, TypeError, OSError):
            self.reply(409, {"error": "The decision could not be saved. Check the review inputs."})
        except ValueError as error:
            self.reply(409, {"error": str(error)})


def serve(reviewer, port, pairs, directory, prior):
    with ThreadingHTTPServer(("127.0.0.1", port), ReviewHandler) as server:
        server.host = f"127.0.0.1:{server.server_port}"
        server.token = secrets.token_urlsafe(32)
        server.reviewer = reviewer
        server.pairs, server.directory, server.prior = pairs, directory, prior
        print(f"Open privately on this Mac: http://{server.host}/#{server.token}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewer")
    parser.add_argument("--port", type=int, default=8773)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    queue = load_queue()
    directory = REVIEW / "decisions"
    if args.status:
        print(json.dumps(review_status(queue, directory), indent=2))
    elif args.reviewer and 3 <= len(args.reviewer.strip()) <= 120:
        os.umask(0o077)
        REVIEW.mkdir(exist_ok=True, mode=0o700)
        serve(args.reviewer.strip(), args.port, queue, directory, historical_reviews())
    else:
        parser.error("Provide --reviewer with the authorized operator's name or reviewer ID.")
