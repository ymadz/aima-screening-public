"""Package and measure full-scope checkpoints selected from the development report."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from prototype.segmentation import Segmenter
from .development import development_gate
from .prepare import PRIVATE, ROOT, snapshot, write_json
from .smoke import checked_case


def main(run):
    if run.parent!=PRIVATE.resolve():
        raise ValueError("Deployment requires a private development run")
    lock,digest,amendment,cases,_=development_gate()
    report=json.loads((run/"report"/"summary.json").read_text())
    if report["protocol_sha256"]!=digest or report["amendment_sha256"]!=amendment or report["fits"]!=30:
        raise ValueError("Complete held-out report required before a full-cohort fit")
    models={}
    for site in ("eyelid","nail"):
        arm=report["selected"][site]
        subprocess.run([sys.executable,"-B","-m","experiments.segmentation.local_editable_roi.development",
                        "fit","--run",str(run),"--site",site,"--arm",arm,"--fold","deployment"],
                       cwd=ROOT,check=True)
        path=run/"deployment"/site/arm
        receipt=json.loads((path/"receipt.json").read_text())
        checkpoint=path/receipt["checkpoint"]
        snapshot(checkpoint,receipt["checkpoint_sha256"])
        models[site]={"arm":arm,"checkpoint_path":str(checkpoint.relative_to(ROOT)),
                      "sha256":receipt["checkpoint_sha256"],"training_cases":receipt["training_cases"],
                      "checkpoint_bytes":receipt["checkpoint_bytes"],
                      "replay_max_abs":receipt["replay_max_abs"],"train_seconds":receipt["train_seconds"]}
    bundle=run/"segmentation_bundle.json"
    write_json(bundle,{"role":"development_prototype_segmentation_full_cohort",
                      "protocol_sha256":digest,"amendment_sha256":amendment,"models":models,
                      "limitation":"Prototype-only full-cohort refit. Reported internal outcomes come from disjoint CV fits."})
    start=time.perf_counter()
    model=Segmenter(bundle)
    timing={"checkpoint_load_seconds":time.perf_counter()-start,"device":"cpu","samples":"five deterministic development captures per site, after one warmup per site"}
    for site in ("eyelid","nail"):
        rows=[r for r in cases if r["modality"]==site]
        size=lock["recipe"]["preprocessing"]["canvas_by_site"][site]
        timings=[]
        for idx in np.linspace(0,len(rows)-1,6,dtype=int):
            rgb,*_=checked_case(rows[idx],size)
            t=time.perf_counter()
            model(rgb,site)
            timings.append(time.perf_counter()-t)
        timing[site+"_seconds_p50_p95"]=np.quantile(timings[1:],[.50,.95]).tolist()
    write_json(run/"report"/"prototype_latency.json",timing)
    print(json.dumps(timing,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    os.umask(0o077)
    main(parser.parse_args().run.resolve())
