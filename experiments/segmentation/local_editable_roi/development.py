"""Fixed-recipe development fits and held-out inference under amendment v1."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import resource
import time

import cv2
import joblib
import numpy as np
import torch
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier

from prototype.imaging import polygon
from src.local_eyelid_validation import sha256
from src.segmentation_prototype import _features
from .evaluate import mask_from, measure
from .geometry import Letterbox, augment
from .prepare import HOME, PRIVATE, ROOT, snapshot, write_json
from .smoke import ARMS, SITES, build_model, checked_case, gate, masked_dice_bce

AMENDMENT = HOME / "development_amendment.v1.json"


def development_gate(check_smokes=True):
    lock, protocol_sha, decisions, cases, scopes = gate()
    amendment = json.loads(AMENDMENT.read_text())
    if (amendment["protocol_sha256"] != protocol_sha
            or amendment["dataset_sha256"] != lock["dataset_sha256"]
            or amendment["amendment"] != "visual_identity_development_only_v1"):
        raise ValueError("Development amendment differs from the pinned cohort or protocol")
    support_path = ROOT / amendment["private_support"]
    snapshot(support_path, amendment["private_support_sha256"])
    if json.loads(support_path.read_text())["receipts"] != decisions:
        raise ValueError("Saved decision revisions differ from the approved amendment")
    if check_smokes:
        for site in SITES:
            for arm in ARMS:
                path = PRIVATE / f"amend_v1_smoke_{site}_{arm}"
                receipt = json.loads((path / "smoke_receipt.json").read_text())
                scope = json.loads((path / "scope.json").read_text())
                if (receipt["status"] != "PASS" or scope["protocol_sha256"] != protocol_sha
                        or scope["identity_review_receipts"] != decisions or scope["site"] != site
                        or scope["arm"] != arm):
                    raise ValueError("The six smoke fits did not clear")
                snapshot(path / ("model.joblib" if arm == "extra_trees" else "model.pt"), receipt["checkpoint_sha256"])
    return lock, protocol_sha, sha256(AMENDMENT), cases, scopes


def save_cache(directory, cases, lock, protocol_sha, amendment_sha):
    directory.mkdir(mode=0o700)
    counts = Counter()
    started = time.perf_counter()
    for site in SITES:
        site_cases = [case for case in cases if case["modality"] == site]
        size = lock["recipe"]["preprocessing"]["canvas_by_site"][site]
        images, masks, supports, boxes = [], [], [], []
        for row in site_cases:
            _, _, img, mask, valid, box = checked_case(row, size)
            images.append(img)
            masks.append(mask)
            supports.append(valid)
            boxes.append(list(vars(box).values()))
            counts[site] += 1
            if counts[site] % 30 == 0:
                print(f"Prepared {site} {counts[site]}/{len(site_cases)}", flush=True)
        np.savez(directory / f"{site}.npz", ids=np.array([r["subject_id"] for r in site_cases]),
                 images=np.array(images), masks=np.array(masks), supports=np.array(supports), boxes=np.array(boxes))
    write_json(directory / "receipt.json", {"protocol_sha256":protocol_sha,"amendment_sha256":amendment_sha,
        "counts":dict(counts),"seconds":time.perf_counter()-started,
        "hashes":{site:sha256(directory/f"{site}.npz") for site in SITES}})


def load_cache(directory, site, cases, protocol_sha, amendment_sha):
    receipt=json.loads((directory/"receipt.json").read_text())
    if (receipt["protocol_sha256"],receipt["amendment_sha256"])!=(protocol_sha,amendment_sha):
        raise ValueError("Cache authority differs from development scope")
    path=directory/f"{site}.npz"
    snapshot(path,receipt["hashes"][site])
    with np.load(path,allow_pickle=False) as data:
        ids=data["ids"].tolist()
        expected=[c["subject_id"] for c in cases if c["modality"]==site]
        if ids!=expected:
            raise ValueError("Cached case ordering or membership changed")
        return ids, data["images"], data["masks"], data["supports"], [Letterbox(*map(int,b)) for b in data["boxes"]]


def outline(rgb, mask, config):
    """Apply the frozen contour rule and return both editor vertices and raster."""
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours)!=1 or hierarchy is None:
        return None,None,"empty_or_multiple_boundaries"
    area = int(mask.sum())
    for epsilon in config["contour_epsilon_native_px"]:
        pts = cv2.approxPolyDP(contours[0],epsilon,True).reshape(-1,2).tolist()
        if not 3 <= len(pts) <= config["polygon_vertex_limit"]:
            continue
        try:
            candidate = polygon(rgb,pts)>0
        except ValueError:
            continue
        dice = 2*np.count_nonzero(mask & candidate)/(area+int(candidate.sum()))
        if dice>=config["polygon_mask_fidelity_dice"]:
            return pts,candidate,None
    return None,None,"polygon_fidelity_or_geometry"


def tensor_rgb(rgb, normalization):
    normalized=(rgb.astype(np.float32)/normalization["divisor"]-
                np.asarray(normalization["mean"],np.float32))/np.asarray(normalization["std"],np.float32)
    return np.ascontiguousarray(normalized.transpose(2,0,1))


def features(img,box):
    return _features(cv2.cvtColor(img[box.content],cv2.COLOR_RGB2BGR))


def fit_tree(recipe, arrays, train, rng):
    _,images,masks,_,boxes=arrays
    params=recipe["extra_trees"]
    pieces, labels=[],[]
    for i in train:
        box=boxes[i]
        flat=masks[i][box.content].ravel()
        bg,fg=np.flatnonzero(~flat), np.flatnonzero(flat)
        caps=params["sample_caps_per_image"]
        idx=np.concatenate((rng.choice(fg,min(len(fg),caps["positive"]),replace=False),
                            rng.choice(bg,min(len(bg),caps["negative"]),replace=False)))
        pieces.append(features(images[i],box)[idx])
        labels.append(flat[idx].astype(np.uint8))
    args={k:params[k] for k in ("n_estimators","max_depth","min_samples_leaf","max_features","n_jobs")}
    model=ExtraTreesClassifier(**args,random_state=recipe["seeds"]["fit"])
    model.fit(np.concatenate(pieces),np.concatenate(labels))
    model.set_params(n_jobs=params["prediction_n_jobs"])
    return model, [{"sample_rows":sum(map(len,labels)),"trees":len(model.estimators_)}]


def fit_neural(arm,recipe,arrays,train,rng,device,history_path):
    _,images,masks,supports,_=arrays
    settings=recipe["neural"]
    torch.manual_seed(recipe["seeds"]["fit"])
    model=build_model(arm,True,recipe).to(device)
    base_lr=settings["lr"]["scratch_and_decoder"]
    if arm=="mobilenetv3_small_unet":
        groups=[{"params":model.encoder.parameters(),"lr":settings["lr"]["pretrained_encoder"]},
                {"params":[p for name,p in model.named_parameters() if not name.startswith("encoder.")],"lr":base_lr}]
        for layer in model.encoder.modules():
            if isinstance(layer,torch.nn.BatchNorm2d):
                layer.eval()
    else:
        groups=[{"params":model.parameters(),"lr":base_lr}]
    optimizer=torch.optim.AdamW(groups,weight_decay=settings["weight_decay"])
    batch,steps=settings["microbatch"],settings["gradient_accumulation_steps"]
    count=math.ceil(len(train)/batch)
    normalization=recipe["preprocessing"]["neural_rgb_normalization"]
    history=[]
    with history_path.open("x") as stream:
        for epoch in range(1,settings["epochs"]+1):
            start=time.perf_counter()
            losses,gradients=[],[]
            order=rng.permutation(train)
            optimizer.zero_grad(set_to_none=True)
            for j,start_idx in enumerate(range(0,len(order),batch)):
                augmented=[augment(images[i],masks[i],supports[i],rng,settings["augmentation_training_only"])
                           for i in order[start_idx:start_idx+batch]]
                images_b,target,valid=zip(*augmented)
                if any(not t.any() or (t & ~v).any() for t,v in zip(target,valid)):
                    raise ValueError("Invalid training mask after paired augmentation")
                x=torch.from_numpy(np.stack([tensor_rgb(image,normalization) for image in images_b])).to(device)
                y=torch.from_numpy(np.stack(target)[:,None]).to(device,dtype=torch.float32)
                v=torch.from_numpy(np.stack(valid)[:,None]).to(device,dtype=torch.float32)
                loss=masked_dice_bce(model(x),y,v)
                value=float(loss.detach().item())
                if not math.isfinite(value):
                    raise ValueError("Non-finite training loss")
                (loss/min(steps,count-j//steps*steps)).backward()
                if (j+1)%steps==0 or j+1==count:
                    g=torch.nn.utils.clip_grad_norm_(model.parameters(),float("inf"),error_if_nonfinite=True).item()
                    if not math.isfinite(g) or g<=0:
                        raise ValueError("Invalid training gradient")
                    gradients.append(g)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                losses.append(value)
            if device=="mps":
                torch.mps.synchronize()
            record={"epoch":epoch,"loss_mean":float(np.mean(losses)),"gradient_norm_min":min(gradients),
                    "gradient_norm_max":max(gradients),"seconds":time.perf_counter()-start,
                    "mps_driver_bytes_end":torch.mps.driver_allocated_memory() if device=="mps" else 0}
            history.append(record)
            stream.write(json.dumps(record)+"\n")
            stream.flush()
            if epoch in (1,10,20,30,40):
                print(f"{arm} epoch {epoch}/{settings['epochs']}: loss {record['loss_mean']:.4f}",flush=True)
    return model.eval(),history


def predict_canvas(model,arm,recipe,img,box,device):
    if arm=="extra_trees":
        canvas=np.zeros((box.size,box.size),np.float32)
        canvas[box.content]=model.predict_proba(features(img,box))[:,1].reshape(box.height,box.width)
        return canvas
    x=torch.from_numpy(tensor_rgb(img,recipe["preprocessing"]["neural_rgb_normalization"])[None]).to(device)
    with torch.inference_mode():
        return model(x).sigmoid().cpu().numpy()[0,0]


def load_checkpoint(path,arm,recipe,device):
    if arm=="extra_trees":
        return joblib.load(path)
    model=build_model(arm,False,recipe).to(device).eval()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"],strict=True)
    return model


def development_fit(run,site,arm,fold,device,lock,protocol_sha,amendment_sha,cases,scopes):
    recipe=lock["recipe"]
    arrays=load_cache(run/"cache",site,cases,protocol_sha,amendment_sha)
    ids,images,_,_,boxes=arrays
    all_fit=fold=="deployment"
    scope=scopes[fold] if not all_fit else {"train":ids,"test":[]}
    train=[i for i,s in enumerate(ids) if s in scope["train"]]
    test=[i for i,s in enumerate(ids) if s in scope["test"]]
    if set(train)&set(test) or len(train)+len(test)!=len(ids) or not train:
        raise ValueError("Train and held-out membership is invalid")
    folder=run/fold/site/arm
    folder.mkdir(parents=True,mode=0o700)
    write_json(folder/"scope.json",{"fit_id":f"{site}-{arm}-{fold}","site":site,"arm":arm,"outer_fold":fold,
         "train_subjects":[ids[i] for i in train],"test_subjects":[ids[i] for i in test],
         "selection_subjects":[],"protocol_sha256":protocol_sha,"amendment_sha256":amendment_sha,
         "implementation_sha256":sha256(Path(__file__)),"device":device,
         "started_utc":datetime.now(timezone.utc).isoformat()})
    start=time.perf_counter()
    rng=np.random.default_rng(recipe["seeds"]["fit"])
    if arm=="extra_trees":
        model,history=fit_tree(recipe,arrays,train,rng)
        path=folder/"model.joblib"
        joblib.dump(model,path)
        write_json(folder/"history.json",history)
    else:
        model,history=fit_neural(arm,recipe,arrays,train,rng,device,folder/"history.jsonl")
        path=folder/"model.pt"
        torch.save({"model":model.state_dict()},path)
    train_seconds=time.perf_counter()-start
    probe=test[0] if test else train[0]
    expected=predict_canvas(model,arm,recipe,images[probe],boxes[probe],device)
    params=sum(p.numel() for p in model.parameters()) if arm!="extra_trees" else int(sum(e.tree_.node_count for e in model.estimators_))
    del model
    model=load_checkpoint(path,arm,recipe,device)
    restored=predict_canvas(model,arm,recipe,images[probe],boxes[probe],device)
    replay=float(np.max(np.abs(restored-expected)))
    if replay>1e-6:
        raise ValueError("Checkpoint inference replay mismatch")
    rows=[]
    if test:
        (folder/"predictions").mkdir(mode=0o700)
    target_by_subject={r["subject_id"]:r for r in cases if r["modality"]==site}
    for i in test:
        start=time.perf_counter()
        probabilities=predict_canvas(model,arm,recipe,images[i],boxes[i],device)
        infer_seconds=time.perf_counter()-start
        raw=boxes[i].restore(probabilities)>=recipe["evaluation"]["probability_cutoff_after_native_restoration"]
        rgb_shape=np.broadcast_to(np.uint8(0),(*raw.shape,3))
        points,proposed,failure=outline(rgb_shape,raw,lock["evaluation"])
        proposal_seconds=time.perf_counter()-start
        row=target_by_subject[ids[i]]
        truth=mask_from(ROOT/row["mask_path"],row["mask_sha256"])
        tolerance=lock["evaluation"]["surface_tolerance_fraction"]
        delivered=proposed if proposed is not None else np.zeros_like(raw)
        prefix=folder/"predictions"/f"case_{i:03d}"
        mask_record={}
        for name,mask in (("raw",raw),("delivered",delivered)):
            f=prefix.with_name(prefix.name+f"_{name}.png")
            Image.fromarray(mask.astype(np.uint8)*255).save(f)
            mask_record[name]={"path":str(f.relative_to(run)),"sha256":sha256(f)}
        prob_path=prefix.with_suffix(".npz")
        np.savez_compressed(prob_path,probability=probabilities)
        rows.append({"subject_id":ids[i],"site":site,"fold":int(fold),"arm":arm,
                     "failure":failure,"points":points,"mask_files":mask_record,
                     "canvas_probability_sha256":sha256(prob_path),
                     "canvas_probability_path":str(prob_path.relative_to(run)),
                     "raw_metrics":measure(truth,raw,tolerance),"delivered_metrics":measure(truth,delivered,tolerance),
                     "model_seconds":infer_seconds,"proposal_seconds":proposal_seconds})
    write_json(folder/"predictions_private.json",rows)
    write_json(folder/"receipt.json",{"status":"PASS","train_seconds":train_seconds,"training_cases":len(train),
        "held_out_cases":len(test),"checkpoint":path.name,"checkpoint_bytes":path.stat().st_size,
        "checkpoint_sha256":sha256(path),"replay_max_abs":replay,"params_or_tree_nodes":params,
        "peak_rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "max_sampled_mps_driver_bytes":max((r.get("mps_driver_bytes_end",0) for r in history),default=0)})
    print(f"Completed {fold} {site} {arm}, fit {train_seconds:.1f}s",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","fit"))
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--site",choices=SITES)
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--fold",choices=("1","2","3","4","5","deployment"))
    args=parser.parse_args()
    os.umask(0o077)
    run=args.run.resolve()
    if run.parent!=PRIVATE.resolve():
        parser.error("Use a private run directly under the study directory.")
    cv2.setNumThreads(2)
    torch.set_num_threads(1)
    lock,digest,amendment,cases,scopes=development_gate()
    if args.action=="prepare":
        run.mkdir(mode=0o700)
        save_cache(run/"cache",cases,lock,digest,amendment)
    else:
        if not (args.site and args.arm and args.fold):
            parser.error("Specify site, arm and fold.")
        device="cpu" if args.arm=="extra_trees" else "mps"
        if device=="mps" and not torch.backends.mps.is_available():
            raise ValueError("The planned M2/MPS backend is unavailable")
        development_fit(run,args.site,args.arm,args.fold,device,lock,digest,amendment,cases,scopes)


if __name__=="__main__":
    main()
