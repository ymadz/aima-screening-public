"""Aggregate seed results and paired subject uncertainty; never select/refit models."""
from pathlib import Path
import json
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,precision_recall_curve
from threadpoolctl import threadpool_limits
from run_study import OUT,measure

KEYS=('accuracy','sensitivity','specificity','precision','f1','auroc','ap','referral_rate','tp','fp','fn','tn')
BOOT_KEYS=KEYS[:8]


def bootstrap_metrics(y,p,decision,counts):
    """One count per independent patient, shared over seeds and paired conditions."""
    positive=np.flatnonzero(y==1);negative=np.flatnonzero(y==0)
    tp=counts@(y*decision);fp=counts@((1-y)*decision)
    fn=len(positive)-tp;tn=len(negative)-fp
    safe=lambda a,b:np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b>0)
    comparison=(p[positive,None]>p[None,negative]).astype(float)+.5*(p[positive,None]==p[None,negative])
    auc=np.sum(counts[:,positive]*(counts[:,negative]@comparison.T),axis=1)/(len(positive)*len(negative))
    order=np.argsort(-p,kind='stable');ends=np.r_[np.flatnonzero(np.diff(p[order])!=0),len(y)-1]
    total=np.cumsum(counts[:,order],axis=1)[:,ends]
    positives=np.cumsum(counts[:,order]*y[order],axis=1)[:,ends]
    increments=np.diff(np.c_[np.zeros(len(counts)),positives],axis=1)
    ap=np.sum(safe(positives,total)*increments,axis=1)/len(positive)
    return np.stack([(tp+tn)/len(y),tp/len(positive),tn/len(negative),safe(tp,tp+fp),safe(2*tp,2*tp+fp+fn),auc,ap,(tp+fp)/len(y)],axis=1)


def read_predictions(record):
    path=OUT/'conditions'/f"{record['site']}_{record['augmentation']}_{record['sampling']}_{record['seed']}"/'predictions_private.npz'
    with np.load(path,allow_pickle=False) as a:return {k:a[k].copy() for k in a.files}


def table(rows,policy='primary'):
    text='| Augmentation | Sampling | Accuracy | Sensitivity | Specificity | AUROC | AP | Referrals | TP | FP | All seeds meet limits |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|\n'
    for r in rows:
        m=r[policy]['mean'];s=r[policy]['sd']
        vals=[f"{m[k]:.3f} ± {s[k]:.3f}" for k in ['accuracy','sensitivity','specificity','auroc','ap','referral_rate']]
        text+=f"|{r['augmentation']}|{r['sampling']}|"+'|'.join(vals)+f"|{m['tp']:.1f}|{m['fp']:.1f}|{r[policy]['all_seeds_meet_limits']}|\n"
    return text


def interval_text(obj):
    return '; '.join(f"{k} {obj[k]['point']:+.3f} [{obj[k]['interval_95'][0]:+.3f}, {obj[k]['interval_95'][1]:+.3f}]" for k in ['sensitivity','specificity','accuracy','auroc','ap','referral_rate'])


def figures(site,groups,records,best):
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    for ax,key in zip(axes.flat,['sensitivity','specificity','auroc','ap','accuracy','referral_rate']):
        for j,sampling in enumerate(['S0','S1','S2']):
            rows=[r for r in groups if r['sampling']==sampling]
            means=[r['primary']['mean'][key] for r in rows];std=[r['primary']['sd'][key] for r in rows]
            ax.errorbar(np.arange(7)+(j-1)*.1,means,yerr=std,marker='o',capsize=2,label=sampling,linewidth=1)
        ax.set_xticks(range(7),[f'A{i}' for i in range(7)]);ax.set_title(key);ax.set_ylim(0,1);ax.grid(alpha=.2)
        if key=='specificity':ax.axhline(.7,color='black',ls=':',lw=1)
        if key=='referral_rate':ax.axhline(.4,color='black',ls=':',lw=1)
    axes[0,0].legend();fig.suptitle(f'{site}: five seed means ± SD, primary site-specific threshold')
    fig.tight_layout();fig.savefig(OUT/f'{site}_performance.png',dpi=160);plt.close(fig)
    choices=[('A0',best['sampling']),(best['augmentation'],best['sampling'])]
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    for row,(aug,sampling) in enumerate(choices):
        selection=[r for r in records if r['site']==site and r['augmentation']==aug and r['sampling']==sampling]
        for r in selection:
            p=read_predictions(r);fpr,tpr,_=roc_curve(p['labels'],p['score']);precision,recall,_=precision_recall_curve(p['labels'],p['score'])
            axes[row,0].plot(fpr,tpr,alpha=.6,label=str(r['seed']))
            axes[row,1].plot(recall,precision,alpha=.6)
        sample=read_predictions(selection[0]);cm=np.array(selection[0]['primary']['confusion_matrix'])
        axes[row,2].imshow(cm,cmap='Blues',vmin=0,vmax=len(sample['labels']))
        for i in range(2):
            for j in range(2):axes[row,2].text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=16)
        axes[row,2].set_xticks([0,1],['No anemia','Anemia']);axes[row,2].set_yticks([0,1],['No anemia','Anemia'])
        axes[row,2].set_xlabel('Predicted');axes[row,2].set_ylabel('Observed')
        axes[row,0].set(title=f'{aug}/{sampling} ROC, all seeds',xlabel='False-positive rate',ylabel='Sensitivity',xlim=(0,1),ylim=(0,1))
        axes[row,0].plot([0,1],[0,1],ls=':',color='gray')
        axes[row,1].set(title=f'{aug}/{sampling} precision–recall',xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1))
        axes[row,1].axhline(sample['labels'].mean(),ls=':',color='gray')
        axes[row,2].set_title('Confusion matrix: first predefined seed')
    axes[0,0].legend(fontsize=7);fig.suptitle(f'{site}: matched baseline versus exploratory best augmented arm')
    fig.tight_layout();fig.savefig(OUT/f'{site}_roc_pr_confusion.png',dpi=160);plt.close(fig)


def main():
    threadpool_limits(1)
    records=json.loads((OUT/'results.json').read_text());config=json.loads((OUT/'config.json').read_text())
    groups=[];boot={};recommendations={}
    flat=[]
    for r in records:
        for policy in ['primary','budget']:flat.append({k:r[k] for k in ['site','augmentation','sampling','seed','subjects','anemia']}|{'policy':policy}|r[policy])
    with (OUT/'individual_seed_metrics.csv').open('w',newline='') as f:
        fields=[k for k in flat[0] if k!='confusion_matrix'];writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(flat)
    for site in ['eyelid','nail']:
        base=read_predictions(next(r for r in records if r['site']==site));y=base['labels']
        counts=np.zeros((config['bootstrap']['replicates'],len(y)),dtype=int)
        rng=np.random.default_rng(20261028)
        for cls in [0,1]:
            idx=np.flatnonzero(y==cls);counts[:,idx]=rng.multinomial(len(idx),np.repeat(1/len(idx),len(idx)),size=len(counts))
        for aug in config['strategies']:
            for sampling in config['sampling']:
                selected=[r for r in records if r['site']==site and r['augmentation']==aug and r['sampling']==sampling]
                group={'site':site,'augmentation':aug,'sampling':sampling,'seeds':[r['seed'] for r in selected]}
                assert len(selected)==5
                for policy in ['primary','budget']:
                    matrices=np.array([[r[policy][k] for k in KEYS] for r in selected])
                    stats={'mean':dict(zip(KEYS,matrices.mean(0).tolist())),'sd':dict(zip(KEYS,matrices.std(0,ddof=1).tolist())),
                           'all_seeds_meet_limits':all(r[policy]['meets_specificity70_referral40'] for r in selected),
                           'seeds_meeting_limits':sum(r[policy]['meets_specificity70_referral40'] for r in selected)}
                    draws=[]
                    for r in selected:
                        p=read_predictions(r);decision=p['decision' if policy=='primary' else 'budget_decision']
                        draws.append(bootstrap_metrics(y,p['score'],decision,counts))
                    averaged=np.mean(draws,axis=0)
                    point=np.array([group_value for group_value in matrices.mean(0)[:8]])
                    # The count=one draw must reproduce sklearn, including tied-score AP/AUC.
                    test=bootstrap_metrics(y,p['score'],decision,np.ones((1,len(y)),dtype=int))[0]
                    np.testing.assert_allclose(test,[selected[-1][policy][k] for k in BOOT_KEYS],atol=1e-12,rtol=0)
                    stats['interval_95']={k:np.quantile(averaged[:,j],[.025,.975]).tolist() for j,k in enumerate(BOOT_KEYS)}
                    group[policy]=stats;boot[(site,aug,sampling,policy)]=averaged
                groups.append(group)
        for group in [g for g in groups if g['site']==site]:
            for policy in ['primary','budget']:
                key=(site,group['augmentation'],group['sampling'],policy)
                baseline=next(g for g in groups if g['site']==site and g['augmentation']=='A0' and g['sampling']==group['sampling'])
                diff=boot[key]-boot[(site,'A0',group['sampling'],policy)]
                group[policy]['delta_vs_matched_A0']={k:{'point':group[policy]['mean'][k]-baseline[policy]['mean'][k],
                                                             'interval_95':np.quantile(diff[:,j],[.025,.975]).tolist()} for j,k in enumerate(BOOT_KEYS)}
        augmented=[g for g in groups if g['site']==site and g['augmentation']!='A0']
        feasible=[g for g in augmented if g['primary']['all_seeds_meet_limits']]
        best=max(feasible or augmented,key=lambda g:(g['primary']['mean']['sensitivity'],g['primary']['mean']['ap'],g['primary']['mean']['auroc']))
        deltas=best['primary']['delta_vs_matched_A0']
        credible=bool(best['primary']['all_seeds_meet_limits'] and deltas['sensitivity']['interval_95'][0]>0 and deltas['auroc']['interval_95'][0]>=0 and deltas['ap']['interval_95'][0]>=0)
        recommendations[site]={'best_exploratory_augmented_arm':{k:best[k] for k in ['augmentation','sampling']},
                               'credible_individual_improvement_gate':credible,'delta':deltas,
                               'recommendation':'investigate further; no adoption from reused CV' if credible else 'do not retain as an established improvement; exploratory follow-up only'}
        figures(site,[g for g in groups if g['site']==site],records,best)
    for group in groups:
        for policy in ['primary','budget']:
            natural=next(g for g in groups if g['site']==group['site'] and g['augmentation']==group['augmentation'] and g['sampling']=='S0')
            diff=boot[(group['site'],group['augmentation'],group['sampling'],policy)]-boot[(group['site'],group['augmentation'],'S0',policy)]
            group[policy]['delta_vs_same_augmentation_S0']={k:{'point':group[policy]['mean'][k]-natural[policy]['mean'][k],
                                                            'interval_95':np.quantile(diff[:,j],[.025,.975]).tolist()} for j,k in enumerate(BOOT_KEYS)}
    (OUT/'summary.json').write_text(json.dumps({'groups':groups,'recommendations':recommendations,'bootstrap':config['bootstrap']},indent=2))
    report(records,groups,recommendations)
    print(json.dumps(recommendations,indent=2))


def report(records,groups,recommendations):
    text='# AIMA geometric image augmentation experiment\n\nExploratory report, completed 29 October 2026. E-AUG and N-AUG are separate studies. No final manuscript changes.\n\n'
    text+='## 1. Existing pipeline audit\n\n'+(OUT/'AUDIT.md').read_text().split('\n',2)[2]+'\n\n'
    text+='## 2. Baseline reproduction\n\nE5 C and the corrected central-nail RGB21 classifier were refitted with their original features, original subject folds, original inner-fold selection and thresholds. Maximum score/threshold discrepancy was **0.0**; decisions are identical. Three E4 color candidates (balanced/unweighted robust18 LightGBM and robust18 C1 logistic) also reproduce with score discrepancy **0.0**. See `baseline_reproduction/verification.json`, `color_verification.json` and the exact refit scripts. These are fresh fits, not just copied historical scores. Public backbone pretraining itself was not rerun; its preserved, hash-verified checkpoint is frozen.\n\n'
    text+='## 3. Augmentation methodology\n\nA0 none; A1 horizontal flip with probability .5; A2 ±5°; A3 ±10°; A4 horizontal/vertical translation ±3% of the224-pixel canvas; A5 flip+±5°; A6 flip+±5°+±3%. All candidate configurations passed geometry QC and were evaluated. No brightness, hue, saturation, vertical flip, aggressive crop or synthetic pallor changes. Images use bilinear interpolation of premultiplied tissue RGB divided by interpolated tissue support; masks use nearest neighbor. This excludes all background RGB contributions from selected tissue. Glare is retained. Raster interpolation can change spatial color statistics slightly; no claim of exact pixel/color equivalence after rotations is made.\n\n'
    text+='A shared224 canvas with176-pixel maximum tissue extent gives every arm the same margin and prevents rotation/translation clipping. This differs from the original224-extent historical geometry. A0–A6 share the revised canvas and tissue-support interpolation; augmentation effects must be measured against these matched A0 scores. Historical E5 scores are contextual, and cannot isolate augmentation from the canvas change. E5 retains its exact native robust18 color vector and frozen CP backbone. N-AUG uses the reviewed corrected central polygon and a frozen ImageNet MobileNetV3-Small with experimental PCA8/logistic C=.1 direct head. No locally trained backbone, Hb regression target, candidate-glare mask or new anatomical truth is introduced.\n\n'
    text+='Scalers and PCA8 fit original independent training subjects only, within each inner/outer partition. Models see one original view and one seeded geometric view per training subject with half weight each; A0 sees the original only. Total loss weight equals the number of training patients. This finite-view expectation approximates online augmentation, rather than generating fresh transforms each epoch. Fixed backbones allow representation caching; cached transformed views are requested only for training IDs. Reuse across overlapping CV training partitions does not change inference: inner validation and outer held-out inference always use original images only.\n\n'
    text+='S0 uses natural patient weights; S1 gives a3:1 non-anemia/anemia total loss ratio; S2 gives1:1. These are exact loss-expectation equivalents of sampling for the deterministic logistic head, not literal stochastic balanced batches. No additional class weighting, SMOTE or undersampling is stacked. Every sampling method has its own A0 control. Site-primary cutoffs maximize inner-OOF sensitivity at specificity>=.80 eyelid/.85 nail, with specificity/higher-cutoff ties. A separately labeled budget policy uses specificity>=.70/referral<=.40 on the same training-only OOF scores. No calibration is fitted or claimed.\n\n'
    text+='## 4. Dataset and patient-level split information\n\nFrozen metadata:140 subjects; eligible eyelid119 (19 anemia/100 non-anemia); historical nail114 (19/95). N-AUG preserves the113 completed central reviews (18/95); one positive has no completed central review and is excluded exactly as in the historical corrected-ROI experiment. Original subject-level outer assignments remain fixed. Eyelid inner threefold StratifiedKFold seed20261011; nail historical threefold StratifiedGroupKFold seed20261014. All training/validation partitions contain both classes. Patient counts never include augmented views. No dataset is copied. Clinical rows, input lineage, folds, model scopes and predictions stay in this ignored private directory.\n\n'
    text+='## 5. Augmentation quality-control gallery\n\nAll1624 site/input/configuration extreme checks passed binary-mask, nonempty tissue, boundary-clipping and area-retention checks; all sampled training transformations also passed these gates. First four eligible outer-fold1 training images were selected without outcomes for each gallery. Cyan outlines follow the transformed ROI. Source approval remains the original human annotation; this structural and visual review does not create clinician validation. The first resize attempt detected inconsistent nearest/bilinear pixel centers; `INTER_NEAREST_EXACT` fixed resizing before any model fitting. The early smoke request correctly stopped before the completed input receipt existed; its log is preserved and the successful smoke was run afterward.\n\n![Eyelid QC](eyelid_augmentation_qc.png)\n\n![Nail QC](nail_augmentation_qc.png)\n\n'
    for number,site in [(6,'eyelid'),(7,'nail')]:
        selected=[g for g in groups if g['site']==site]
        text+=f'## {number}. {site.title()} results\n\nAll values are mean ± sample SD across five predefined transformation seeds. A0 is deterministic; its repeated identical predictions are a reference, not five independent experiments. TP/FP columns are seed means; exact per-seed integer counts and all confusion matrices appear in condition metrics and `individual_seed_metrics.csv`. Model: '+('E5 frozen CP+robust18 head' if site=='eyelid' else 'experimental corrected-ROI ImageNet direct head')+'.\n\n'+table(selected)+'\n'
        rec=recommendations[site];arm=rec['best_exploratory_augmented_arm'];best=next(g for g in selected if g['augmentation']==arm['augmentation'] and g['sampling']==arm['sampling'])
        text+=f"Exploratory augmented candidate under the fixed ranking rule (all-seed limits first, then mean sensitivity/AP/AUROC): **{arm['augmentation']}/{arm['sampling']}**. Paired difference from its same-sampling A0, with conditional95% intervals: {interval_text(rec['delta'])}. This is a descriptive winner among many reused-cohort comparisons. Recommendation: **{rec['recommendation']}**.\n\n"
        text+=f'![{site} performance]({site}_performance.png)\n\n![{site} ROC PR and confusion matrices]({site}_roc_pr_confusion.png)\n\n'
        text+='Requested budget-constrained **inner threshold** policy, evaluated on held-out original patients:\n\n'+table(selected,'budget')+'\n'
    text+='## 8. Class balancing comparison\n\nSampling effects are separated from geometry by A0/S0,S1,S2 and by matched S0,S1,S2 within every augmentation. S1 is minority-focused expected training exposure; it does not add independent anemic participants. `summary.json` gives paired conditional intervals for S1/S2 minus S0 at the same geometry, and augmentation minus A0 at the same sampling.\n\n'
    for site in ['eyelid','nail']:
        text+=f'{site.title()}, S1 versus S0, primary policy:\n\n| Geometry | Sensitivity difference | AUROC difference | AP difference | Referral difference |\n|---|---:|---:|---:|---:|\n'
        for g in [g for g in groups if g['site']==site and g['sampling']=='S1']:
            d=g['primary']['delta_vs_same_augmentation_S0'];fmt=lambda k:f"{d[k]['point']:+.3f} [{d[k]['interval_95'][0]:+.3f},{d[k]['interval_95'][1]:+.3f}]"
            text+=f"|{g['augmentation']}|{fmt('sensitivity')}|{fmt('auroc')}|{fmt('ap')}|{fmt('referral_rate')}|\n"
        text+='\n'
    text+='## 9. Generalization and uncertainty analysis\n\nFive seeds:20261028–20261032. These vary training geometric views; they do not create five independent cohorts, change outer folds or replicate public backbone training. The2000 class-stratified patient bootstrap draws reuse the same sampled patient counts across all seeds and paired arms. Intervals estimate differences in the mean individual-seed metric; they do not average scores into an ensemble. Subject dependence across seeds is preserved. Intervals are conditional on fitted models, frozen folds and extensive reuse of this small cohort; they omit refitting, model-selection and CBC/acquisition uncertainty. All42 site/augmentation/sampling groups are reported, without multiplicity-adjusted confirmatory inference. Screening and confirmation were not selected on outer outcomes: a full predefined grid followed the smoke test. Any highlighted best configuration is exploratory and needs an independent cohort. One additional detected positive changes sensitivity by5.26 percentage points eyelid or5.56 nail.\n\n'
    text+='Specificity>=70% and referrals<=40% are checked on held-out predictions for every seed, not assumed from inner constraints. Nominal sensitivity gains accompanied by more false positives, fewer true negatives or unstable seed performance are not accepted as reliable clinical improvement. Transform-specific mean RGB changes and area ratios are recorded in `audit/*transform_qc_private.json`; a mechanism cannot be proven from these metrics. Flips can affect orientation-sensitive CNN embeddings while leaving global color quantiles invariant. Rotation/translation can regularize embedding dependence on pose/position, or harm it through interpolation and shifted feature distributions. The observed directions and intervals, rather than these possible explanations, determine the conclusion.\n\n'
    text+='## 10. Optional fusion results\n\nFusion was not run. The strict individual-gain gate is recorded in `summary.json`; these exploratory comparisons do not establish independently credible gains for both sites. Eyelid119 and corrected nail113 also require a separate paired refit before valid fusion—restricting existing OOF predictions could leave unmatched training scopes. OR/calibrated mean cannot be presented as a fair matched improvement without that work. Existing accepted fusion results remain unchanged.\n\n'
    text+='## 11. Comparison against accepted historical models\n\nSee the audited historical table in Section1 and `audit/historical_metric_inventory.json`. Strongest searched color candidates and predefined secondary/primary results retain their distinct roles. E5 C119:12/19 TP,22/100 FP, AUROC.7342,AP.3722; E4 robust18 secondary:10/19,16/100,AUROC.7095,AP.3851. Historical direct central nail114:7/19,16/95,AUROC.6681,AP.3185; corrected nail113:5/18,11/95,AUROC.6211,AP.2743. N-AUG uses the latter cohort and corrected anatomy with an experimental architecture. A1–A6 are compared first with exact matched A0 geometry/sampling/folds/head. Cross-architecture, cross-cohort or historical-geometry differences are contextual, never attributed wholly to augmentation.\n\n'
    text+='Nail Hb regression is separate: NHB-E1 Ridge MAE1.3853/RMSE1.8711 g/dL; NHB-E3 frozen embedding Ridge MAE1.3830/RMSE1.8427,1/19 detections. This study trains direct classifiers and therefore has no new Hb MAE/RMSE. No neural-regression result is substituted for anemia-classification performance.\n\n'
    text+='## 12. Limitations\n\nThe small minority cohorts, repeatedly reused CV, finite augmentation views, fixed pretrained representation, newly padded canvas and experimental nail head limit conclusions. No local CNN backbone was optimized; results do not rule out a separately designed end-to-end study. Native image color is not clinically calibrated, even after preserved ICC handling; interpolation changes are quantified but their clinical relevance has no external validation. The corrected central polygon excludes one positive with unfinished review. No new independent/generalization test, clinical threshold, deployment, fairness or safety claim is established. Normalization fits original subjects to keep sample dependence and geometry comparisons controlled; this choice may differ from other augmentation implementations. Historical best selection across many candidates remains optimistic.\n\n'
    text+='## 13. Final recommendation\n\n'
    for site,rec in recommendations.items():text+=f"**{site.title()}: {rec['recommendation']}.** Descriptive best geometric arm: {rec['best_exploratory_augmented_arm']['augmentation']}/{rec['best_exploratory_augmented_arm']['sampling']}; assess its same-sampling A0 difference and all-seed limits above.\n\n"
    text+='Do not modify or promote these results into the final thesis as an established improvement. They may support a clearly labeled exploratory/negative addendum after coordinator/adviser review, with exact cohorts, uncertainty, preprocessing differences and all tested arms disclosed. The final manuscript was not touched.\n\n'
    text+='Reproduction order: `reproduce_baselines.py`, `reproduce_color_controls.py`, `prepare_inputs.py`, `test_augmentation.py`, `run_study.py --smoke`, `run_study.py`, `verify_study.py`, `analyze.py`. Run with repository `aima_env/bin/python` in a **new versioned directory**; preserve this completed bundle. `config.json`, package versions/commands in `environment.json`, private subject/fold files, source receipts, saved outer models and source hashes make the study reproducible. Scripts refuse to replace completed condition folders. All outputs are private/ignored; no accepted outputs, originals, annotations or manuscript assets were overwritten. No commit or push was created.\n'
    (OUT/'REPORT.md').write_text(text)

if __name__=='__main__':main()
