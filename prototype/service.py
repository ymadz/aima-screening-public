"""Transient image buffers for a single local research workstation."""
from dataclasses import asdict, dataclass, field
import json
import secrets
from time import monotonic

import joblib
import numpy as np

from prototype.demo import load_demo
from prototype.imaging import SITES, decode_upload, insights, polygon, preview, proposal, views
from prototype.inference import eyelid_features, nail_features, paired_fusion, standalone_eyelid, standalone_nail
from prototype.registered import registered_render
from prototype.runtime import BUNDLE, Gate, encoder, register_eye
from src.local_color_features import ROBUST_NAMES


@dataclass
class Sample:
    site: str
    rgb: np.ndarray
    rendering: str
    demo: bool = False
    touched: float = field(default_factory=monotonic)
    points: list = field(default_factory=list)
    central: list = field(default_factory=list)
    # Any edit creates fresh masks when the operator confirms.
    confirmed: bool = False
    subject: str | None = None
    suggested: list | None = None


class Screening:
    def __init__(self, segmenter=None):
        self.segmenter = segmenter
        gate = Gate()
        register_eye(gate)
        manifest = json.loads(gate(BUNDLE/"manifest.json").read_text())
        self.models = joblib.load(gate(BUNDLE/"models.joblib", manifest["models_sha256"]))
        self.thresholds = manifest["thresholds"]
        self.canvas, self.embed = encoder(gate)
        self.samples: dict[str, Sample] = {}

    def expire(self):
        now = monotonic()
        self.samples = {k:v for k,v in self.samples.items() if now - v.touched < 900}

    def add(self, item: Sample) -> dict:
        self.expire()
        if sum(r.rgb.nbytes for r in self.samples.values()) + item.rgb.nbytes > 512*1024**2:
            raise ValueError("Temporary image memory is full. Remove an image or finish the other screening.")
        token = secrets.token_urlsafe(24)
        self.samples[token] = item
        h,w = item.rgb.shape[:2]
        return {"token":token, "site":item.site, "width":w, "height":h, "image":preview(item.rgb),
                "points":item.points, "central":item.central, "rendering":item.rendering, "demo":item.demo}

    def upload(self, payload, suffix, site):
        historical = registered_render(payload, site)
        if historical is not None:
            rgb, rendering, subject = historical
            return self.add(Sample(site, rgb, rendering, subject=subject))
        rgb, rendering = decode_upload(payload, suffix, site)
        return self.add(Sample(site, rgb, rendering))

    def demo(self):
        return {s:self.add(Sample(s,row["rgb"],"Reviewed development example",True,
                                   points=row["points"],central=row["central"])) for s,row in load_demo().items()}

    def get(self, token):
        self.expire()
        item = self.samples.get(token)
        if item is None:
            raise ValueError("This image expired or was removed. Acquire it again.")
        item.touched = monotonic()
        return item

    def suggest(self, token):
        item = self.get(token)
        if self.segmenter is None or item.demo:
            raise ValueError("Automatic outlines are available for uploaded photos when enabled.")
        try:
            response = self.segmenter(item.rgb, item.site)
            points = response["points"]
            if points is None:
                return response
            if any(type(coordinate) is not int for point in points for coordinate in point):
                raise ValueError("Expected native pixel coordinates.")
            polygon(item.rgb, points)
        except (ValueError, RuntimeError, MemoryError, KeyError, TypeError):
            return {"points": None, "manual_fallback": "model_unavailable"}
        item.points = []
        item.central = []
        item.confirmed = False
        item.suggested = points
        return response

    def discard_suggestion(self, token):
        item = self.get(token)
        if item.confirmed or item.points:
            raise ValueError("Discard the suggestion before confirming the anatomical outline.")
        item.suggested = None
        return {"manual": True}

    def review(self, token, points, central=None):
        item = self.get(token)
        item.confirmed = False
        mask = polygon(item.rgb, points)
        if item.suggested is not None:
            if item.site == "nail" and central is not None:
                raise ValueError("Confirm the corrected nail plate before reviewing the central region.")
            if np.array_equal(mask, polygon(item.rgb, item.suggested)):
                raise ValueError("Correct the starting outline or switch to manual tracing before confirming.")
            item.suggested = None
        changed = points != item.points
        if item.site == "nail" and central is None:
            suggested = item.central if not changed and item.central else proposal(mask)
            if changed:
                item.central = []
            item.points = points
            return {"proposal":suggested, "mask":preview(mask,1100,True)}
        if item.site == "nail":
            selected = polygon(item.rgb, central)
            if np.any((selected > 0) & (mask == 0)):
                raise ValueError("Move the central outline completely inside the plate.")
            item.central = central
        item.points = points
        item.confirmed = True
        return {"confirmed":True,"mask":preview(mask if item.site=="eyelid" else selected,1100,True)}

    def screen(self, tokens, same):
        if not isinstance(tokens,dict) or not tokens or not set(tokens) <= set(SITES):
            raise ValueError("Supply a confirmed eyelid or nail image.")
        if len(tokens)==2 and same is not True:
            raise ValueError("Confirm that both images belong to the same participant.")
        samples = {s:self.get(t) for s,t in tokens.items()}
        known_ids = {x.subject for x in samples.values() if x.subject}
        if len(known_ids) > 1:
            raise ValueError("The registered images belong to different participants.")
        if len({x.demo for x in samples.values()}) != 1:
            raise ValueError("Use both sites from the example or from a single new participant.")
        results, analyses, features = {}, {}, {}
        for s,item in samples.items():
            if not item.confirmed or s != item.site:
                raise ValueError("Confirm the corresponding anatomical outline before scoring.")
            mask = polygon(item.rgb,item.points)
            panels = views(item.rgb,mask,item.points)
            if s=="eyelid":
                features[s] = eyelid_features(item.rgb,mask)
                value = standalone_eyelid(self.models[s],features[s])
                panels["processed"] = panels["isolated"]
                summary = insights(item.rgb,mask)
                summary["features"] = dict(zip(ROBUST_NAMES,features[s][0].tolist()))
            else:
                central = polygon(item.rgb,item.central)
                features[s] = nail_features(item.rgb,mask,central,self.canvas,self.embed)
                value = standalone_nail(self.models[s],features[s],self.thresholds[s])
                canvas,_ = self.canvas(item.rgb,central)
                panels["processed"] = preview(np.rint(canvas*255).astype(np.uint8))
                panels["central"] = views(item.rgb,central,item.central)["overlay"]
                summary = insights(item.rgb,central)
                model = self.models[s]
                pcs = model["pca"].transform(model["embedding_scaler"].transform(features[s]))[0]
                summary["features"] = {f"PC{i}":float(v) for i,v in enumerate(pcs,1)}
            results[s] = asdict(value)
            analyses[s] = {**summary, "views":panels,"rendering":item.rendering}
        if len(features)==2:
            results["fusion"] = asdict(paired_fusion(self.models["fusion"],features["eyelid"],
                                                     features["nail"],self.thresholds["fusion"]))
        return {"results":results, "analysis":analyses, "demo":any(x.demo for x in samples.values()), "registered":bool(known_ids)}
