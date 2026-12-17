"""Fixed full-grid frozen-representation study; held-out inference is original only."""
from __future__ import annotations
from pathlib import Path
import sys
import os
import json
import hashlib
import argparse
import importlib.metadata
import platform
import subprocess
import time
import numpy as np
import torch
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, recall_score, precision_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix)
from threadpoolctl import threadpool_limits
from augmentation import transform, normalized

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
sys.path.insert(0,str(ROOT))
import src
src.__path__.append('/Users/madz/Documents/aima-screening-exp05-cp-transfer/src')
from src.multimodal_fusion_sensitivity import complete_partitions, choose_cutoff
from src.local_nail_hb_e1 import inner_partitions
from src.eyelid_transfer_neural import load_checkpoint
from torchvision.models import mobilenet_v3_small


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as handle:json.dump(value,handle,indent=2,allow_nan=False)


def class_weights(y, sampling):
    """Expected-loss equivalent of a patient sampler, without stacking balancing."""
    counts=np.bincount(y,minlength=2)
    if counts.min()==0:raise ValueError('Both classes required in training')
    weight=np.ones(len(y))
    if sampling=='S1':weight[y==1]=counts[0]/(3*counts[1])
    elif sampling=='S2':weight=np.array([len(y)/(2*counts[k]) for k in y])
    elif sampling!='S0':raise ValueError('Unknown sampling')
    return weight*len(y)/weight.sum()


def fit(original, views, y, color, sampling):
    """Only this training partition enters learned preprocessing or model fitting."""
    scale=StandardScaler().fit(original)
    pca=PCA(8,svd_solver='full').fit(scale.transform(original))
    base=np.c_[color,pca.transform(scale.transform(original))]
    fused=StandardScaler().fit(base)
    x=[base]; ys=[y]; weights=[class_weights(y,sampling)]
    if views is not None:
        x.append(np.c_[color,pca.transform(scale.transform(views))]);ys.append(y);weights.append(weights[0].copy())
    weight=np.concatenate(weights)/len(x)
    model=LogisticRegression(C=.1,penalty='l2',class_weight=None,solver='lbfgs',max_iter=2000,tol=1e-4,random_state=20261012)
    model.fit(fused.transform(np.concatenate(x)),np.concatenate(ys),sample_weight=weight)
    assert np.isclose(weight.sum(),len(y))
    return {'embedding_scaler':scale,'pca':pca,'scaler':fused,'classifier':model,
            'independent_training_patients':len(y),'effective_training_weight':float(weight.sum())}


def predict(model, original, color):
    x=np.c_[color,model['pca'].transform(model['embedding_scaler'].transform(original))]
    return model['classifier'].predict_proba(model['scaler'].transform(x))[:,1]


def measure(y,p,decision):
    tn,fp,fn,tp=confusion_matrix(y,decision,labels=[0,1]).ravel()
    return {'accuracy':float(accuracy_score(y,decision)),'sensitivity':float(recall_score(y,decision)),
            'specificity':float(tn/(tn+fp)),'precision':float(precision_score(y,decision,zero_division=0)),
            'f1':float(f1_score(y,decision,zero_division=0)),'auroc':float(roc_auc_score(y,p)),
            'ap':float(average_precision_score(y,p)),'referral_rate':float(np.mean(decision)),
            'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'confusion_matrix':[[int(tn),int(fp)],[int(fn),int(tp)]],
            'meets_specificity70_referral40':bool(tn/(tn+fp)>=.70 and np.mean(decision)<=.40)}


class Bank:
    def __init__(self,site,data,config):
        self.site,self.data,self.config=site,data,config
        self.cache=OUT/'feature_cache';self.cache.mkdir(exist_ok=True)
        self.memory={};self.qc=[]
        if site=='eyelid':
            root=ROOT/'data/processed/local_eyelid_classification_exp05_cp_transfer_2026-10-12_v1'
            checkpoint=root/'public_classification/best.pt'
            info=json.loads((root/'public_classification/training.json').read_text())
            if digest(checkpoint)!=info['checkpoint_sha256']:raise ValueError('CP checkpoint differs')
            source=load_checkpoint(checkpoint)
            self.network=torch.nn.Sequential(source.features,source.pool,torch.nn.Flatten(1)).eval()
        else:
            checkpoint=Path('/Users/madz/.cache/torch/hub/checkpoints/mobilenet_v3_small-047dcff4.pth')
            if digest(checkpoint)!='047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f':raise ValueError('ImageNet weights differ')
            source=mobilenet_v3_small(weights=None);source.load_state_dict(torch.load(checkpoint,weights_only=True,map_location='cpu'))
            self.network=torch.nn.Sequential(source.features,source.avgpool,torch.nn.Flatten(1)).eval()
        self.network.requires_grad_(False)
        self.model_signature=digest(checkpoint)
        self.original=self.extract(np.asarray([normalized(im) for im in data['rgb']]))
        np.save(self.cache/f'{site}_original.npy',self.original)

    def extract(self,tensors):
        with torch.inference_mode():
            result=np.concatenate([self.network(torch.from_numpy(tensors[k:k+16])).numpy() for k in range(0,len(tensors),16)])
        if result.shape!=(len(tensors),576) or not np.isfinite(result).all():raise ValueError('Invalid frozen representation')
        return result.astype(np.float64)

    def views(self,aug,seed,indices):
        if aug=='A0':return None
        key=f'{self.site}_{aug}_{seed}'
        if key not in self.memory:self.memory[key]=np.full((len(self.original),576),np.nan)
        cached=self.memory[key]
        missing=[i for i in indices if not np.isfinite(cached[i]).all()]
        if missing:
            tensors=[]
            for i in missing:
                # No labels influence transformation parameters.
                rng=np.random.default_rng(np.random.SeedSequence([seed,int(i),int(aug[1:]),1 if self.site=='eyelid' else 2]))
                im,ma,info=transform(self.data['rgb'][i],self.data['masks'][i],self.config['strategies'][aug],rng)
                tensors.append(normalized(im));self.qc.append({'site':self.site,'strategy':aug,'seed':seed,'index':int(i),**info})
            cached[missing]=self.extract(np.asarray(tensors))
        return cached[indices]

    def flush(self):
        for key,values in self.memory.items():
            if not np.isfinite(values).all():raise ValueError('Incomplete training-view bank after five folds')
            np.save(self.cache/f'{key}.npy',values)
        self.memory.clear()


def evaluate(site,bank,data,aug,sampling,seed,smoke=False):
    folder=OUT/('smoke' if smoke else 'conditions')/f'{site}_{aug}_{sampling}_{seed}'
    folder.mkdir(parents=True,exist_ok=False)
    y,ids,folds=data['labels'],data['subjects'],data['folds'];color=data['color']
    p=np.full(len(y),np.nan);t=p.copy();budget=t.copy();scopes=[]
    for f in range(1,6):
        tr=np.flatnonzero(folds!=f);va=np.flatnonzero(folds==f)
        assert not set(ids[tr])&set(ids[va])
        partitions=complete_partitions(y[tr]) if site=='eyelid' else inner_partitions(ids[tr],y[tr])
        inner=np.full(len(tr),np.nan);view=bank.views(aug,seed,tr)
        fold_scope={'fold':f,'train_subjects':ids[tr].tolist(),'held_out_subjects':ids[va].tolist(),'inner':[]}
        for a,b in partitions:
            assert not set(ids[tr[a]])&set(ids[tr[b]])
            assert set(y[tr[a]])=={0,1} and set(y[tr[b]])=={0,1}
            model=fit(bank.original[tr[a]],view[a] if view is not None else None,y[tr[a]],color[tr[a]],sampling)
            inner[b]=predict(model,bank.original[tr[b]],color[tr[b]])
            fold_scope['inner'].append({'train_subjects':ids[tr[a]].tolist(),'held_out_subjects':ids[tr[b]].tolist(),
                                        'preprocessing_independent_patients':len(a)})
        cutoff=choose_cutoff(y[tr],inner,minimum_specificity=.8 if site=='eyelid' else .85,maximum_referral=1.)
        secondary=choose_cutoff(y[tr],inner,minimum_specificity=.7,maximum_referral=.4)
        model=fit(bank.original[tr],view,y[tr],color[tr],sampling)
        p[va]=predict(model,bank.original[va],color[va]);t[va]=cutoff['threshold'];budget[va]=secondary['threshold']
        fold_scope.update(primary_cutoff=cutoff,budget_cutoff=secondary,sampling_weights=class_weights(y[tr],sampling).tolist(),
                          class_counts=np.bincount(y[tr],minlength=2).tolist(),augmentation_used_only_for_train_subjects=True,
                          original_only_inference=True,inner_oof_scores=inner.tolist(),
                          training_original_features_sha256=hashlib.sha256(bank.original[tr].tobytes()).hexdigest(),
                          training_view_features_sha256=hashlib.sha256(view.tobytes()).hexdigest() if view is not None else None)
        joblib.dump(model,folder/f'fold_{f}.joblib',compress=3);scopes.append(fold_scope)
        replay=joblib.load(folder/f'fold_{f}.joblib')
        np.testing.assert_array_equal(predict(replay,bank.original[va],color[va]),p[va])
        np.testing.assert_allclose(replay['embedding_scaler'].mean_,bank.original[tr].mean(0),atol=1e-13,rtol=0)
    assert np.isfinite(p).all() and len(set(ids))==len(y)
    np.savez_compressed(folder/'predictions_private.npz',subjects=ids,labels=y,folds=folds,score=p,threshold=t,budget_threshold=budget,
                        decision=(p>=t).astype(int),budget_decision=(p>=budget).astype(int))
    write(folder/'scopes_private.json',scopes)
    result={'site':site,'augmentation':aug,'sampling':sampling,'seed':seed,'subjects':len(y),'anemia':int(y.sum()),
            'primary':measure(y,p,p>=t),'budget':measure(y,p,p>=budget)}
    write(folder/'metrics.json',result)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    os.umask(0o077);torch.set_num_threads(1);threadpool_limits(1);torch.use_deterministic_algorithms(True)
    config=json.loads((OUT/'config.json').read_text())
    assert json.loads((OUT/'audit/input_validation.json').read_text())['status']=='PASS'
    assert json.loads((OUT/'baseline_reproduction/verification.json').read_text())['nail_corrected_RGB21']['status']=='PASS'
    environment={'python':sys.version,'platform':platform.platform(),'packages':{name:importlib.metadata.version(name) for name in ['numpy','scipy','pandas','torch','torchvision','scikit-learn','opencv-python','Pillow','matplotlib','joblib']},
                 'config_sha256':digest(OUT/'config.json'),'command':sys.argv,'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                 'source_sha256':{p.name:digest(p) for p in OUT.glob('*.py')},'cpu_threads':1,'training_backbones':'frozen eval; no local fitting'}
    write(OUT/('smoke_environment.json' if args.smoke else 'environment.json'),environment)
    start=time.monotonic();results=[]
    for site in ('eyelid','nail'):
        with np.load(OUT/f'{site}_inputs_private.npz',allow_pickle=False) as a:data={k:a[k].copy() for k in a.files}
        bank=Bank(site,data,config)
        for seed in config['seeds'][:1] if args.smoke else config['seeds']:
            for aug in ('A0','A6') if args.smoke else config['strategies']:
                for sampling in ('S0',) if args.smoke else config['sampling']:
                    result=evaluate(site,bank,data,aug,sampling,seed,args.smoke);results.append(result)
                    print(f'{site} {aug}/{sampling} seed={seed} complete {len(results)} elapsed={time.monotonic()-start:.1f}s',flush=True)
            bank.flush()
        write(OUT/f'audit/{site}_{"smoke" if args.smoke else "full"}_transform_qc_private.json',bank.qc)
    write(OUT/('smoke_results.json' if args.smoke else 'results.json'),results)
    print('PASS',len(results),'conditions',round(time.monotonic()-start,1),'seconds',flush=True)

if __name__=='__main__':main()
