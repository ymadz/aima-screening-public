"""Gated, bounded engineering fit on a deterministic outer-training subset."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import subprocess
import time

import cv2
import joblib
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier
from torchvision.models import MobileNet_V3_Small_Weights
from urllib.parse import urlparse

from prototype.imaging import polygon
from src.local_color_features import local_pixels
from src.local_eyelid_validation import load_manual_pair, sha256
from src.local_nail_patch_extraction import raster_polygon, roi_polygon
from src.segmentation_model import MobileNetSmallUNet
from src.segmentation_prototype import _features
from .evaluate import load_freeze, measure
from .geometry import augment, preprocess
from .identity_review import DATASET, DATASET_SHA, REVIEW, history, load_queue
from .models import StandardUNet, masked_dice_bce
from .prepare import ASSETS, PRIVATE, ROOT, snapshot, write_json
from .protocol import read_verified_protocol

ARMS = ("extra_trees", "standard_unet", "mobilenetv3_small_unet")
SITES = ("eyelid", "nail")


def check_identity(pairs, directory):
    receipts = {}
    counts = Counter()
    for key, pair in pairs.items():
        decisions = history(directory, key, pair)
        latest = decisions[-1] if decisions else None
        counts[latest["decision"] if latest else "pending"] += 1
        if latest and latest["decision"] == "different":
            receipts[key] = latest["sha256"]
    if len(receipts) != len(pairs):
        raise ValueError(f"Identity review blocks fitting: {dict(counts)}")
    return receipts


def gate():
    lock, digest = read_verified_protocol(DATASET_SHA)
    receipts = check_identity(load_queue(), REVIEW / "decisions")
    cases, scopes = load_freeze(DATASET, DATASET_SHA)
    sources = json.loads((DATASET / "canonical_sources.json").read_text())
    for path, record in sources.items():
        snapshot(ROOT / path, record["sha256"])
    return lock, digest, receipts, cases, scopes


def contour_roundtrip(rgb, mask, config):
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) != 1 or hierarchy is None:
        return None, {"status": "manual_fallback", "reason": "empty_or_multiple_boundaries"}
    contour = contours[0]
    limit = config["polygon_vertex_limit"]
    for tolerance in config["contour_epsilon_native_px"]:
        points = cv2.approxPolyDP(contour, tolerance, True).reshape(-1, 2).tolist()
        if not 3 <= len(points) <= limit:
            continue
        try:
            restored = polygon(rgb, points)
        except ValueError:
            continue
        dice = 2 * np.count_nonzero(mask & (restored > 0)) / (int(mask.sum()) + np.count_nonzero(restored))
        if dice >= config["polygon_mask_fidelity_dice"]:
            return restored > 0, {"status": "proposal", "vertices": len(points), "fidelity_dice": dice}
    return None, {"status": "manual_fallback", "reason": "polygon_fidelity_or_geometry"}


def checked_case(row, size):
    for field, digest_key in ASSETS.items():
        snapshot(ROOT / row[field], row[digest_key])
    if row["modality"] == "nail":
        rgb, native, _ = local_pixels(ROOT, row)
    else:
        rgb, native = load_manual_pair(ROOT / row["annotation_image_path"], ROOT / row["mask_path"])
    points = roi_polygon((ROOT / row["roi_path"]).read_bytes())
    if not np.array_equal(raster_polygon(points, (native.shape[1], native.shape[0])), native):
        raise ValueError("Canonical ROI does not reproduce the approved mask")
    canvas, target, support, box = preprocess(rgb, native, size)
    if not target.any() or (target & ~support).any():
        raise ValueError("Preparation removed foreground or put it outside image content")
    return rgb, native == 255, canvas, target, support, box


def trees(config, training, probe, path, seed):
    rng = np.random.default_rng(seed)
    settings = config["extra_trees"]
    samples, labels = [], []
    for _, _, canvas, foreground, _, box in training:
        features = _features(cv2.cvtColor(canvas[box.content], cv2.COLOR_RGB2BGR))
        flat = foreground[box.content].ravel()
        pos, neg = np.flatnonzero(flat), np.flatnonzero(~flat)
        caps = settings["sample_caps_per_image"]
        index = np.concatenate([rng.choice(pool, min(len(pool), caps[name]), replace=False)
                                for pool, name in ((pos, "positive"), (neg, "negative"))])
        samples.append(features[index])
        labels.append(flat[index].astype(np.uint8))
    keys = ("n_estimators", "max_depth", "min_samples_leaf", "max_features", "n_jobs")
    model = ExtraTreesClassifier(**{k: settings[k] for k in keys}, random_state=seed)
    started = time.perf_counter()
    model.fit(np.concatenate(samples), np.concatenate(labels))
    fit = time.perf_counter() - started
    # Parallel tree accumulation can change rounding order. Replay a stable serial sum.
    model.set_params(n_jobs=1)
    joblib.dump(model, path)
    restored = joblib.load(path)
    _, _, image, _, _, box = probe
    features = _features(cv2.cvtColor(image[box.content], cv2.COLOR_RGB2BGR))
    probability = model.predict_proba(features)[:, 1]
    if not np.array_equal(restored.predict_proba(features)[:, 1], probability):
        raise ValueError("ExtraTrees checkpoint restoration differs")
    canvas_probability = np.zeros((box.size, box.size), np.float32)
    canvas_probability[box.content] = probability.reshape(box.height, box.width)
    return canvas_probability, {"fit_seconds": fit, "sample_rows": sum(map(len, labels))}


def build_model(arm, pretrained, config):
    if arm == "standard_unet":
        return StandardUNet(config["neural"]["models"][0]["base_channels"])
    if pretrained:
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        path = Path(torch.hub.get_dir()) / "checkpoints" / Path(urlparse(weights.url).path).name
        if not path.is_file() or sha256(path) != config["neural"]["models"][1]["encoder_weights_sha256"]:
            raise ValueError("The offline ImageNet encoder weight pin failed")
    return MobileNetSmallUNet(pretrained_encoder=pretrained)


def neural(config, arm, training, probe, path, seed, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(arm, True, config).to(device)
    nn_config = config["neural"]
    if arm == "mobilenetv3_small_unet":
        encoder = model.encoder
        decoder = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
        groups = [{"params": encoder.parameters(), "lr": nn_config["lr"]["pretrained_encoder"]},
                  {"params": decoder, "lr": nn_config["lr"]["scratch_and_decoder"]}]
        for layer in encoder.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.eval()
    else:
        groups = [{"params": model.parameters(), "lr": nn_config["lr"]["scratch_and_decoder"]}]
    optimizer = torch.optim.AdamW(groups, weight_decay=nn_config["weight_decay"])
    normalization = config["preprocessing"]["neural_rgb_normalization"]
    mean = np.array(normalization["mean"], np.float32)
    std = np.array(normalization["std"], np.float32)

    def to_tensor(rgb):
        normalized = (rgb.astype(np.float32) / normalization["divisor"] - mean) / std
        return np.ascontiguousarray(normalized.transpose(2, 0, 1))

    losses, gradient_norms, timings, allocations = [], [], [], []
    step = nn_config["microbatch"]
    batch_steps = nn_config["gradient_accumulation_steps"]
    optimizer.zero_grad(set_to_none=True)
    # One pass through at most twelve training cases, including one short optimizer update.
    for offset in range(0, len(training), step):
        start = time.perf_counter()
        batch = [augment(rgb, target, valid, rng, nn_config["augmentation_training_only"])
                 for _, _, rgb, target, valid, _ in training[offset:offset + step]]
        if any(not t.any() or (t & ~v).any() for _, t, v in batch):
            raise ValueError("Paired augmentation failed the foreground/validity check")
        rgb, masks, supports = zip(*batch)
        rgb = torch.from_numpy(np.stack([to_tensor(im) for im in rgb])).to(device)
        target = torch.from_numpy(np.stack(masks)[:, None]).to(device, dtype=torch.float32)
        valid = torch.from_numpy(np.stack(supports)[:, None]).to(device, dtype=torch.float32)
        loss = masked_dice_bce(model(rgb), target, valid)
        if not torch.isfinite(loss).item():
            raise ValueError("Non-finite neural smoke loss")
        batch_no = offset // step
        num_batches = (len(training) + step - 1) // step
        remainder = min(batch_steps, num_batches - batch_no // batch_steps * batch_steps)
        (loss / remainder).backward()
        if (batch_no + 1) % batch_steps == 0 or batch_no + 1 == num_batches:
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True).item()
            if not np.isfinite(norm) or norm <= 0:
                raise ValueError("Invalid neural smoke gradient")
            gradient_norms.append(norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if device == "mps":
            torch.mps.synchronize()
            allocations.append(torch.mps.driver_allocated_memory())
        timings.append(time.perf_counter() - start)
        losses.append(loss.detach().item())
    model.eval()
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, path)
    rgb = torch.from_numpy(to_tensor(probe[2])[None].copy()).to(device)
    with torch.inference_mode():
        expected = model(rgb).sigmoid().cpu().numpy()[0, 0]
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    del model, optimizer
    restored = build_model(arm, False, config).to(device).eval()
    restored.load_state_dict(checkpoint["model"], strict=True)
    with torch.inference_mode():
        got = restored(rgb).sigmoid().cpu().numpy()[0, 0]
    np.testing.assert_allclose(expected, got, atol=1e-6, rtol=0)
    return got, {"losses": losses, "gradient_norms": gradient_norms,
                 "training_microbatch_seconds": timings,
                 "sampled_max_mps_driver_bytes": max(allocations, default=0)}


def run(output, site, arm, device):
    lock, digest, decisions, cases, scopes = gate()
    if output.parent.resolve() != PRIVATE.resolve():
        raise ValueError("Smoke output requires a fresh private run directory")
    config = lock["recipe"]
    fold = str(lock["smoke"]["outer_fold"])
    available = [r for r in cases if r["modality"] == site and r["subject_id"] in set(scopes[fold]["train"])]
    seed = config["seeds"]["fit"]
    rng = np.random.default_rng(seed)
    chosen = [available[i] for i in rng.permutation(len(available))[:lock["smoke"]["training_cases"] + 1]]
    if any(r["subject_id"] in scopes[fold]["test"] for r in chosen):
        raise ValueError("Smoke scope leaked into outer-held-out data")
    output.mkdir(exist_ok=False, mode=0o700)
    write_json(output / "scope.json", {
        "protocol_sha256": digest, "dataset_sha256": DATASET_SHA, "outer_fold": int(fold),
        "fit_subjects": [r["subject_id"] for r in chosen[:-1]], "probe_subject": chosen[-1]["subject_id"],
        "site": site, "arm": arm, "device": device, "identity_review_receipts": decisions,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()})
    start = time.perf_counter()
    size = config["preprocessing"]["canvas_by_site"][site]
    data = [checked_case(row, size) for row in chosen]
    load_time = time.perf_counter() - start
    path = output / ("model.joblib" if arm == "extra_trees" else "model.pt")
    if arm == "extra_trees":
        prob, measurements = trees(config, data[:-1], data[-1], path, seed)
    else:
        prob, measurements = neural(config, arm, data[:-1], data[-1], path, seed, device)
    rgb, truth, _, target, _, box = data[-1]
    restored = box.restore(prob) >= config["evaluation"]["probability_cutoff_after_native_restoration"]
    oracle, oracle_geometry = contour_roundtrip(rgb, truth, lock["evaluation"])
    delivered, proposal = contour_roundtrip(rgb, restored, lock["evaluation"])
    if measure(truth, truth)["dice"] != 1 or measure(truth, np.zeros_like(truth))["dice"] != 0:
        raise ValueError("Smoke metric invariants failed")
    elapsed = time.perf_counter() - start
    result = {"status": "PASS", "training_cases": len(data)-1, "probe_foreground_pixels": int(target.sum()),
              "asset_loading_seconds": load_time, "elapsed_seconds": elapsed,
              "max_rss_darwin_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "checkpoint_bytes": path.stat().st_size, "checkpoint_sha256": sha256(path),
              "native_shape": list(truth.shape), "proposal": proposal, "oracle_polygon": oracle_geometry,
              "oracle_polygon_dice": measure(truth, oracle)["dice"] if oracle is not None else None,
              "training_probe_raw": measure(truth, restored),
              "training_probe_delivered": measure(truth, delivered if delivered is not None else np.zeros_like(truth)),
              **measurements}
    write_json(output / "smoke_receipt.json", result)
    # Do not print private subject codes or engineering probe scores to stdout.
    print(json.dumps({k: v for k, v in result.items() if not k.startswith("training_probe")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=SITES, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(3)
    cv2.setNumThreads(2)
    try:
        run(args.output.resolve(), args.site, args.arm, "cpu" if args.arm == "extra_trees" else args.device)
    except ValueError as error:
        parser.exit(2, f"{error}\n")
