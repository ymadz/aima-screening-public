"""Build the sample-image and workflow figures from participant images.

Cases are chosen by a fixed rule (first in code order within each outcome) and cropped
by script. Outputs stay in the ignored generated folder; nothing identifying is printed.
"""
from __future__ import annotations

import csv
import importlib.util
import io
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "generated/manuscript-114-2026-12-16"
INK, MAROON, TEAL = "#1c2b33", "#800d35", "#027e7f"


def main() -> None:
    os.umask(0o077)
    spec = importlib.util.spec_from_file_location("refit114", HERE / "run.py")
    refit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(refit)
    from matplotlib import font_manager
    regular = font_manager.findfont("DejaVu Sans")
    bold = font_manager.findfont("DejaVu Sans:bold")
    font = lambda size, b=False: ImageFont.truetype(bold if b else regular, size)

    with (refit.ANNOTATIONS / "annotation_manifest.csv").open(newline="", encoding="utf-8-sig") as handle:
        manifest = {(r["subject_id"], r["modality"]): r for r in csv.DictReader(handle)}
    items = {i["subject_id"]: i for i in refit.review.load_manifest(refit.review.DEFAULT_OUTPUT)["items"]}

    people = list(csv.DictReader((refit.inputs.E5 / "subject_folds.csv").open()))
    eye_ids = [r["subject_id"] for r in people]
    eye_y = np.asarray([int(r["label"]) for r in people])
    with np.load(refit.inputs.E4 / "candidate_predictions.npz", allow_pickle=False) as a:
        eye_score = a["A_robust_lgb_balanced"].copy()
    eye_positive = eye_score >= .5
    if (int((eye_positive & (eye_y == 1)).sum()), int((eye_positive & (eye_y == 0)).sum())) != (14, 22):
        raise ValueError("Standalone eyelid results not reproduced")
    with np.load(refit.OUT / "cohort114/nail_original85_private.npz", allow_pickle=False) as a:
        nail = {k: a[k].copy() for k in a.files}
    with np.load(refit.OUT / "cohort114/matched_private.npz", allow_pickle=False) as a:
        fused = {k: a[k].copy() for k in a.files}

    def load(subject: str, site: str):
        """Color-managed annotation image, its outline and (nail) the central region."""
        row = manifest[subject, site]
        rgb, full, _ = refit.local_pixels(ROOT, row)
        central = None
        if site == "nail":
            item = items[subject]
            revision, _ = refit.review.latest_revision(refit.review.DEFAULT_OUTPUT, "reviewer_a", subject)
            _, png = refit.review.roi_and_mask(revision["review"]["points"], item["width"], item["height"])
            central = np.asarray(Image.open(io.BytesIO(png))).copy()
        return rgb, full, central

    def outline(mask: np.ndarray) -> np.ndarray:
        import cv2
        width = max(2, int(max(mask.shape) / 250))
        edge = cv2.morphologyEx((mask > 0).astype("uint8"), cv2.MORPH_GRADIENT, np.ones((3, 3), "uint8"))
        return cv2.dilate(edge, np.ones((width, width), "uint8")) > 0

    def crop(rgb, mask, pad, size, lines=()):
        picture = rgb.copy()
        for region, color in lines:
            picture[outline(region)] = color
        ys, xs = np.where(mask > 0)
        side_x, side_y = xs.max() - xs.min(), ys.max() - ys.min()
        ratio = size[0] / size[1]
        width = max(side_x * (1 + 2 * pad), side_y * (1 + 2 * pad) * ratio)
        height = width / ratio
        cx, cy = (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2
        box = [int(cx - width / 2), int(cy - height / 2), int(cx + width / 2), int(cy + height / 2)]
        window = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), "white")
        window.paste(Image.fromarray(picture), (-box[0], -box[1]))
        return window.resize(size, Image.LANCZOS)

    def centre(draw, x, y, text, size, color=INK, b=False):
        draw.text((x, y), text, font=font(size, b), fill=color, anchor="mm")

    # Sample images: one case per outcome, eyelid (standalone, 119) and nail (Original85, 114).
    outcomes = (("Correct:\nanemic", 1, True), ("Missed\nanemia", 1, False),
                ("Correct:\nnot anemic", 0, False), ("False\nalarm", 0, True))
    cell, left, top = (430, 300), 200, 120
    sheet = Image.new("RGB", (left + 4 * (cell[0] + 14), top + 2 * (cell[1] + 14) + 10), "white")
    draw = ImageDraw.Draw(sheet)
    # Each column is one participant whose eyelid and nail results share the outcome. Among those,
    # prefer the fullest reviewed conjunctiva (thick crescent, then large in pixels).
    nail_ids = nail["subjects"].tolist()
    eye_state = {s: (int(t), bool(d)) for s, t, d in zip(eye_ids, eye_y, eye_positive)}
    nail_state = {s: (int(t), bool(d)) for s, t, d in zip(nail_ids, nail["labels"], nail["decision"])}

    def fullness(subject):
        _, full, _ = load(subject, "eyelid")
        ys, xs = np.where(full > 0)
        width = xs.max() - xs.min() + 1
        return len(xs) / width ** 2, width

    chosen_counts = {}
    ranked = []
    for title, label, flagged in outcomes:
        found = [s for s in nail_ids if eye_state.get(s) == (label, flagged) == nail_state[s]]
        chosen_counts[f"paired|{label}|{int(flagged)}"] = len(found)
        scores = {s: fullness(s) for s in found}
        widest = max(w for _, w in scores.values())
        wide = [s for s in found if scores[s][1] >= .6 * widest]
        ranked.append(sorted(wide, key=lambda s: -scores[s][0]))

    def tile(subject, site):
        rgb, full, _ = load(subject, site)
        if site == "eyelid":  # conjunctiva only, so the iris and face are not shown
            rgb = np.where(full[..., None] > 0, rgb, 255).astype("uint8")
        return crop(rgb, full, .02 if site == "eyelid" else .25, cell)

    # ``choices`` lets the researchers pick another candidate per column (1 = first).
    choices = [int(v) for v in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1, 1, 1, 1]
    for column, (title, label, flagged) in enumerate(outcomes):
        x = left + column * (cell[0] + 14)
        draw.multiline_text((x + cell[0] / 2, 55), title, font=font(30, True), fill=INK, anchor="mm", align="center")
        person_shown = ranked[column][choices[column] - 1]
        for row, site in enumerate(("eyelid", "nail")):
            sheet.paste(tile(person_shown, site), (x, top + row * (cell[1] + 14)))

    # Private choosing sheet: up to four candidates per column, numbered, no identifiers.
    pick = Image.new("RGB", (4 * (2 * cell[0] + 40), 70 + 4 * (cell[1] + 40)), "white")
    pen = ImageDraw.Draw(pick)
    for column, (title, _, _) in enumerate(outcomes):
        x = column * (2 * cell[0] + 40)
        pen.text((x + 20, 10), f"Column {column + 1}: {title.replace(chr(10), ' ')}", font=font(30, True), fill=INK)
        for number, subject in enumerate(ranked[column][:4], 1):
            y = 70 + (number - 1) * (cell[1] + 40)
            pen.text((x + 20, y), f"Option {number}", font=font(24, True), fill=INK)
            pick.paste(tile(subject, "eyelid"), (x + 10, y + 32))
            pick.paste(tile(subject, "nail"), (x + 10 + cell[0], y + 32))
    pick.save(OUT / "figure21_options.png")
    for row, name in enumerate(("Eyelid", "Fingernail")):
        centre(draw, left / 2, top + row * (cell[1] + 14) + cell[1] / 2, name, 34, MAROON if row == 0 else TEAL, True)
    sheet.save(OUT / "samples.png")

    # Workflow: one held-out anemia case that fusion detected (matched fold fits, primary seed).
    seed = refit.SEEDS[0]
    ids, y = fused["subjects"].tolist(), fused["labels"]
    hits = sorted(s for s, t, d in zip(ids, y, fused[f"fusion_{seed}_decision"]) if t == 1 and d)
    scores = {h: fullness(h) for h in hits}
    widest = max(w for _, w in scores.values())
    hits = sorted((h for h in hits if scores[h][1] >= .6 * widest), key=lambda h: -scores[h][0])
    choice = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    person = hits[choice - 1]

    def hide_above(rgb, mask):
        """Blur everything above the conjunctiva so the iris cannot be read from the photograph."""
        import cv2
        ys, xs = np.where(mask > 0)
        top = np.full(mask.shape[1], np.inf)
        np.minimum.at(top, xs, ys)
        columns = np.arange(mask.shape[1])
        top = np.interp(columns, columns[np.isfinite(top)], top[np.isfinite(top)])
        blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=max(12, (xs.max() - xs.min()) / 18))
        above = np.arange(mask.shape[0])[:, None] < top[None, :]
        return np.where(above[..., None], blurred, rgb).astype("uint8")

    def panels(subject, site, size):
        rgb, full, central = load(subject, site)
        if site == "eyelid":
            only = np.where(full[..., None] > 0, rgb, 255).astype("uint8")
            return crop(hide_above(rgb, full), full, .35, size), crop(only, full, .04, size)
        lines = [(full, (255, 210, 0)), (central, (0, 230, 230))]
        return crop(rgb, full, .35, size), crop(rgb, full, .35, size, lines)

    options = hits[:4]
    pick = Image.new("RGB", (1720, 60 + len(options) * 370), "white")
    pen = ImageDraw.Draw(pick)
    pen.text((20, 10), "Figure 20 candidates: eyelid photo, eyelid region, nail photo, nail region",
             font=font(28, True), fill=INK)
    for number, subject in enumerate(options, 1):
        y = 60 + (number - 1) * 370
        pen.text((20, y), f"Option {number}", font=font(24, True), fill=INK)
        for i, image in enumerate((*panels(subject, "eyelid", (400, 320)), *panels(subject, "nail", (400, 320)))):
            pick.paste(image, (20 + i * 425, y + 34))
    pick.save(OUT / "figure20_options.png")
    k = ids.index(person)
    fold = int(fused["folds"][k])
    run = json.loads((refit.OUT / "summary.json").read_text())["cohort114"]
    values = {}
    for name in ("eyelid_control", "nail_control", "fusion"):
        values[name] = (float(fused[f"{name}_{seed}_score"][k]), float(run[f"{name}_{seed}"]["cutoffs"][fold - 1]),
                        bool(fused[f"{name}_{seed}_decision"][k]))
    canvas = Image.new("RGB", (2000, 1180), "white")
    draw = ImageDraw.Draw(canvas)
    for x, title in ((250, "1. Photograph"), (700, "2. Reviewed region"), (1150, "3. Site score"),
                     (1700, "4. Screening result")):
        centre(draw, x, 40, title, 32, INK, True)
    size = (400, 320)
    for row, (site, name, key, color) in enumerate((("eyelid", "Eyelid", "eyelid_control", MAROON),
                                                    ("nail", "Fingernail", "nail_control", TEAL))):
        top_y = 100 + row * 540
        photograph, region = panels(person, site, size)
        canvas.paste(photograph, (50, top_y))
        canvas.paste(region, (500, top_y))
        centre(draw, 700, top_y + size[1] + 30,
               "Exposed conjunctiva only" if site == "eyelid" else "Yellow: nail plate. Cyan: central region", 24)
        score, cutoff, flag = values[key]
        draw.rounded_rectangle((990, top_y + 60, 1310, top_y + 260), 18, outline=color, width=4)
        centre(draw, 1150, top_y + 105, name, 30, color, True)
        centre(draw, 1150, top_y + 160, f"Score {score:.3f}", 34, INK, True)
        centre(draw, 1150, top_y + 215, f"Cutoff {cutoff:.3f}: {'positive' if flag else 'negative'}", 24)
        for start in (460, 910):
            draw.line((start, top_y + 160, start + 26, top_y + 160), fill=INK, width=5)
            draw.polygon([(start + 26, top_y + 148), (start + 44, top_y + 160), (start + 26, top_y + 172)], fill=INK)
        draw.line((1320, top_y + 160, 1460, 535), fill=INK, width=4)
    score, cutoff, flag = values["fusion"]
    draw.rounded_rectangle((1460, 385, 1945, 685), 18, outline=INK, width=5, fill="#edf0f5")
    centre(draw, 1702, 430, "Fusion", 30, INK, True)
    centre(draw, 1702, 488, "√(eyelid × fingernail)", 28)
    centre(draw, 1702, 550, f"Score {score:.3f}  |  Cutoff {cutoff:.3f}", 28)
    centre(draw, 1702, 625, "Screen positive" if flag else "Screen negative", 38, MAROON, True)
    canvas.save(OUT / "workflow.png")
    (OUT / "examples.json").write_text(json.dumps({"outcome_group_sizes": chosen_counts, "values": values,
                                                   "fold": fold}, indent=1))
    print("outcome group sizes:", chosen_counts)
    print("workflow decisions:", {k: v[2] for k, v in values.items()})
    print("sizes:", sheet.size, canvas.size)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # messages and paths may identify participants
        frames = [f"{Path(f.filename).name}:{f.lineno}" for f in traceback.extract_tb(error.__traceback__)]
        sys.exit(f"FAILED {type(error).__name__} at {' > '.join(frames)}")
