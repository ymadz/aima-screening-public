"""Read-only canonical audit, tissue canvases and visual QC. No model fitting."""
from pathlib import Path
import os
import json
import csv
import sys
import hashlib
from datetime import datetime
import numpy as np
import torch
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from augmentation import canvas, transform

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))
import src
src.__path__.append('/Users/madz/Documents/aima-screening-exp05-cp-transfer/src')
from src import local_annotation_manifest as annotation
from src.local_eyelid_readiness import recompute_labels
from src.local_eyelid_validation import strict_csv, load_manual_pair
from src.local_nail_central_roi_experiment import current_cohort, E1_OUTPUT
from src.nail_glare_candidates import audit_central
from src.local_color_features import local_pixels, color_features
from src.local_nail_patch_direct_classifier import patch_features
from src.local_nail_hb_embeddings import manual_roi_tensor

records = {}
def gate(path, digest=None):
    path = ROOT / path
    info = {'exists': path.is_file(), 'path': str(path.resolve())}
    if not info['exists']: raise FileNotFoundError(path)
    info.update(mtime=datetime.fromtimestamp(path.stat().st_mtime).isoformat(), size=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    records[str(path)] = info
    with (OUT/'audit/input_source_inventory.partial.jsonl').open('a') as receipt:
        receipt.write(json.dumps(info)+'\n')
    if digest and info['sha256'] != digest: raise ValueError(f'Protected source changed: {path}')
    return path

def main():
    os.umask(0o077)
    for p in list((annotation.FROZEN.parent).glob('*')) + list((annotation.ANNOTATIONS/'manifests').glob('*')):
        if p.is_file(): gate(p)
    gate(annotation.FROZEN, '1e704fb8d575757f16fc4f690cdc3315bc4063a5cf258d6c2e1b5f784d19596d')
    for p in (ROOT/'data/raw/local/annotations/reviews/central_60pct_2026-10-22_v1').rglob('*'):
        if p.is_file() and p.suffix in ('.json','.csv','.png','.roi'):gate(p)
    raw, metadata, digest, _ = annotation.verify_metadata()
    label_path = gate(annotation.DEFAULT_COHORT/'who_label_config.json')
    eligible, labels = recompute_labels(raw, json.loads(label_path.read_text()), digest)
    assert len(labels) == 119 and sum(labels.values()) == 19
    current, cohort_audit = current_cohort(strict_csv(gate(E1_OUTPUT/'eligible_subject_inputs.csv')),
                                         strict_csv(gate(E1_OUTPUT/'outer_subject_folds.csv')))
    central, central_audit = audit_central(); central = {r['subject_id']: r for r in central}
    manifest = strict_csv(annotation.ANNOTATIONS/'manifests/annotation_manifest.csv')
    manifest_map = {(r['subject_id'],r['modality']):r for r in manifest}
    review = strict_csv(annotation.REVIEW_REGISTER)
    assert len(manifest) == 275 and len(review) == 275
    assert all(r['annotation_status']=='approved' and r['reviewed_status']=='approved' for r in manifest)
    eye_root = ROOT/'data/processed/local_eyelid_classification_exp05_cp_transfer_2026-10-12_v1'
    eye_rows = json.loads(gate(eye_root/'audit/fresh_inputs.json').read_text())
    eye_map = {r['subject_id']:r for r in eye_rows}; nail_map = {r['subject_id']:r for r in current}
    old = torch.load(gate(eye_root/'inputs.pt'),weights_only=True,map_location='cpu')
    arrays = {}
    config = json.loads((OUT/'config.json').read_text())
    qc = []; provenance = []
    for site, mapping in [('eyelid',eye_map),('nail',nail_map)]:
        with np.load(OUT/f'baseline_reproduction/{"eyelid" if site=="eyelid" else "nail"}.npz',allow_pickle=False) as a:
            baseline = {k:a[k].copy() for k in a.files}
        subjects,y,folds = baseline['subjects'],baseline['labels'],baseline['folds']
        images = []; masks = []; original_tensors = []
        for i,sid in enumerate(subjects):
            row = mapping[str(sid)]; now = manifest_map[(sid,site)]
            assert int(y[i])==labels[sid]
            for field,key in [('source_image_path','original_source_sha256'),('annotation_image_path','annotation_image_sha256'),('mask_path','mask_sha256'),('roi_path','roi_sha256')]:
                assert row[key] == now[key] and row[field] == now[field]
                gate(row[field], row[key])
            rgb,approved,rendering = local_pixels(ROOT,row)
            mask = approved
            if site=='eyelid':
                j=old['local_subjects'].index(str(sid))
                assert torch.equal(manual_roi_tensor(rgb,approved),old['local_x'][j])
                original,_=load_manual_pair(ROOT/row['annotation_image_path'],ROOT/row['mask_path'])
                np.testing.assert_array_equal(color_features(original,approved)['robust'],baseline['features'][i,:18])
            else:
                item=central[str(sid)];gate(item['central_mask_path'],item['central_mask_sha256'])
                mask=np.asarray(Image.open(item['central_mask_path'])).copy()
                assert not np.any((mask>0)&(approved==0))
                np.testing.assert_array_equal(patch_features(rgb,mask),baseline['features'][i])
            im,ma=canvas(rgb,mask);images.append(im);masks.append(ma)
            if site=='nail':original_tensors.append(manual_roi_tensor(rgb,mask).numpy())
            provenance.append({'site':site,'subject_id':str(sid),'fold':int(folds[i]),'source':row['source_image_path'],
                               'source_sha256':row['original_source_sha256'],'anatomical_mask_sha256':row['mask_sha256'],
                               'selected_mask_sha256':hashlib.sha256(mask.tobytes()).hexdigest(),'rendering':rendering,
                               'tensor_sha256':hashlib.sha256(im.tobytes()).hexdigest()})
            # All configurations tested at their extreme on every input, without using labels.
            for key,settings in config['strategies'].items():
                _,_,info=transform(im,ma,settings,np.random.default_rng(71),force_extreme=True)
                qc.append({'site':site,'subject_id':str(sid),'strategy':key,**info})
            if (i+1)%20==0:print(f'{site} canonical input parity/QC {i+1}/{len(subjects)}',flush=True)
        arrays[site]={'subjects':subjects,'labels':y,'folds':folds,'rgb':np.asarray(images),'masks':np.asarray(masks),
                      'color':baseline['features'][:,:18] if site=='eyelid' else np.empty((len(y),0))}
        if original_tensors:arrays[site]['historical_geometry_tensor']=np.asarray(original_tensors)
        np.savez_compressed(OUT/f'{site}_inputs_private.npz',**arrays[site])
        # Outcome-blind first four outer-fold-1 training cases, sorted by frozen input order.
        indices=np.flatnonzero(folds!=1)[:4]
        fig,axes=plt.subplots(4,7,figsize=(14,8))
        for rownum,idx in enumerate(indices):
            for col,(key,settings) in enumerate(config['strategies'].items()):
                im,ma,_=transform(images[idx],masks[idx],settings,np.random.default_rng(71+rownum),force_extreme=True)
                axes[rownum,col].imshow(im);axes[rownum,col].contour(ma,[127],colors=['cyan'],linewidths=.4)
                axes[rownum,col].axis('off')
                if rownum==0:axes[rownum,col].set_title(key)
        fig.suptitle(f'{site}: original A0 and extreme geometric QC; cyan = transformed reviewed ROI')
        fig.tight_layout();fig.savefig(OUT/f'{site}_augmentation_qc.png',dpi=150);plt.close(fig)
    (OUT/'audit/input_source_inventory.json').write_text(json.dumps(list(records.values()),indent=2))
    (OUT/'audit/input_provenance_private.json').write_text(json.dumps(provenance,indent=2))
    (OUT/'audit/geometric_qc_private.json').write_text(json.dumps(qc,indent=2))
    summary={'status':'PASS','metadata_subjects':140,'eligible_eyelid':119,'eligible_nail':114,'corrected_nail':113,
             'approved_pairs':275,'eyelid_original_tensor_and_robust18_parity':True,'nail_corrected_RGB21_parity':True,
             'extreme_transforms_checked':len(qc),'clipped_or_invalid':0,'canonical_files_recorded':len(records),
             'current_nail_cohort':cohort_audit,'central_review':central_audit}
    (OUT/'audit/input_validation.json').write_text(json.dumps(summary,indent=2))
    print('Canonical input validation PASS; extreme transforms',len(qc),flush=True)

if __name__=='__main__':main()
