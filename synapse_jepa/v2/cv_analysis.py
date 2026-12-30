"""Fold-local R2–R7 evaluation helpers and resumable development-only runners.

All input reads pass through the v2 split guard. Results are nested by repeat/fold and
never select on the outer fold. Run one stage at a time; GPU probe training is serialized.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter, time

import numpy as np
import torch
import yaml

from ..baseline import metrics
from ..data import verify_protocol_dataset
from ..experiment_io import write_csv, write_json
from ..probes import AttentionProbe, recover_linear
from .cache import v1_cache
from .folds import development, inner_split
from .guard import DEVELOPMENT, require_partition
from .probes import conditioning, fit_logistic, masked_mean, transform
from .train import fit_attentive, scores


def fold_rows(protocol, settings, *, load_images=False):
    """Return development data in the frozen manifest order, with no test access."""
    if load_images:
        images, labels, ids = development(protocol)
    else:
        from ..data import dataset_path, sample_id, verify_protocol_dataset
        verify_protocol_dataset(protocol)
        label_parts=[]; id_parts=[]
        for split in DEVELOPMENT:
            require_partition(split)
            with np.load(dataset_path(protocol),allow_pickle=False) as archive:
                raw=archive[f'{split}_labels']
            count=protocol['dataset']['expected_counts'][split]
            if raw.shape not in ((count,),(count,1)) or not np.isin(raw,(0,1)).all():
                raise ValueError(f'Invalid {split} labels for Phase 2 CV')
            label_parts.append(raw.reshape(-1).astype(np.int64))
            id_parts.append(np.array([sample_id(split,i) for i in range(count)]))
        images=None; labels=np.concatenate(label_parts); ids=np.concatenate(id_parts)
    manifest = list(__import__('csv').DictReader(Path('data/manifests/cv_v2.csv').open(encoding='utf-8')))
    repeats=sorted({int(r['repeat']) for r in manifest})
    lookup = {(r['sample_id'],int(r['repeat'])):int(r['fold']) for r in manifest}
    if len(lookup) != len(ids)*len(repeats) or {sample_id for sample_id,_ in lookup} != set(ids):
        raise ValueError('CV manifest and development sample IDs differ')
    assignments=np.array([[lookup[(sample_id,repeat)] for repeat in repeats] for sample_id in ids])
    return images, labels, ids, assignments, repeats


def _grid_cache(grid, kind, count, recovery='none'):
    """Load and verify a complete train+validation R0 cache keyed by its manifest."""
    ids_all = []
    feat_all = []
    miss_all = []
    for split in DEVELOPMENT:
        require_partition(split)
        matches = []
        for mf in Path('artifacts/cache_v2').glob('grid-*/manifest.json'):
            m = json.loads(mf.read_text(encoding='utf-8'))
            s = m['spec']
            if (s['split'] == split and s['grid_size'] == grid and s['mask_kind'] == kind
                    and s['missing_groups'] == count and s['recovery'] == recovery):
                matches.append((mf, m))
        if len(matches) != 1:
            raise FileNotFoundError(f'Expected one R0 cache for {split}/{kind}/{count}/grid{grid}/{recovery}; found {len(matches)}')
        folder, manifest = matches[0]
        x, msk, rowids = [], [], []
        for shard in manifest['shards']:
            p = Path(shard['path'])
            from ..data import digest
            if digest(p) != shard['sha256']:
                raise ValueError(f'R0 shard checksum mismatch: {p}')
            with np.load(p, allow_pickle=False) as z:
                if json.loads(z['spec'].item()) != manifest['spec']:
                    raise ValueError(f'R0 shard spec mismatch: {p}')
                x.append(z['features'].astype(np.float32))
                msk.append(z['missing'].astype(bool))
                rowids.extend(z['ids'].tolist())
        ids_all.extend(rowids)
        feat_all.extend(np.concatenate(x))
        miss_all.extend(np.concatenate(msk))
    return np.asarray(ids_all), np.asarray(feat_all, np.float32), np.asarray(miss_all, bool)


def feature_arm(protocol, arm):
    """Build one R2 feature arm; F0 alone is sourced from v1 mean-pooled caches."""
    if arm == 'F0':
        dataset_sha = verify_protocol_dataset(protocol)
        pieces = []; gaps = []; all_ids = []
        for split in DEVELOPMENT:
            x, _ = v1_cache(split, 0, dataset_sha); gap, _ = v1_cache(split, 2, dataset_sha)
            from ..data import sample_id
            ids=np.array([sample_id(split,i) for i in range(len(x))])
            pieces.append(x.astype(np.float32))
            gaps.append(gap.astype(np.float32))
            all_ids.extend(ids.tolist())
        mask=np.zeros((len(all_ids),8),bool); mask[:,3:5]=True
        return np.asarray(all_ids), {'clean':np.concatenate(pieces)[:, :, None, :], 'gap':np.concatenate(gaps)[:, :, None, :], 'mask':mask}, 'raw'
    if arm in ('F1','F4'):
        ids=[]; clean=[]; gap=[]
        sha=verify_protocol_dataset(protocol)
        for split in DEVELOPMENT:
            a,_=v1_cache(split,0,sha); b,_=v1_cache(split,2,sha)
            from ..data import sample_id
            sid=np.array([sample_id(split,i) for i in range(len(a))])
            ids.extend(sid.tolist()); clean.append(a.astype(np.float32)[:,:,None,:]); gap.append(b.astype(np.float32)[:,:,None,:])
        mask=np.zeros((len(ids),8),bool); mask[:,3:5]=True
        return np.asarray(ids), {'clean':np.concatenate(clean),'gap':np.concatenate(gap),'mask':mask}, 'standard'
    grid = 4 if arm == 'F3' else 2
    ids0, clean, _ = _grid_cache(grid, 'central', 0)
    ids1, masked, missing = _grid_cache(grid, 'central', 2)
    if not np.array_equal(ids0, ids1):
        raise ValueError('Clean and masked R0 cache row IDs differ')
    # The interface is represented consistently for both clean and gap conditions.
    clean=clean.reshape(len(clean),-1,clean.shape[-1]); masked=masked.reshape(len(masked),-1,masked.shape[-1])
    token_mask=np.repeat(missing[:,:,None],grid**2,axis=2).reshape(len(missing),-1)
    return ids0, {'clean':clean,'gap':masked,'mask':token_mask}, token_mask


def _join_ids(ids, values, target_ids):
    index = {str(identifier): i for i, identifier in enumerate(ids)}
    try:
        return values[[index[str(identifier)] for identifier in target_ids]]
    except KeyError as exc:
        raise ValueError(f'Cache missing development sample ID {exc.args[0]}') from exc


def _auc(y, p):
    return metrics(np.asarray(y, int), np.asarray(p, float), .5)['auroc']


def _aux_metrics(y,p):
    result=metrics(np.asarray(y,int),np.asarray(p,float),.5)
    return {key:result[key] for key in ('balanced_accuracy','average_precision','brier','ece_10_equal_width')}


def _stats(train_x, train_mask):
    # Fit only on the outer training fold's clean slots. Masked locations never enter statistics.
    observed = np.ones(train_x.shape[:-1], dtype=bool) if train_mask is None else ~train_mask
    pool = train_x[observed]
    mean = pool.mean(0, keepdims=True)
    scale = np.maximum(pool.std(0, keepdims=True), 1e-6)
    return mean, scale


def _prepare(x, arm, train_idx, train_mask=None, clean_reference=None):
    ref = x if clean_reference is None else clean_reference
    pools=[ref[train_idx].reshape(-1,ref.shape[-1])]
    if train_mask is not None:
        observed=x[train_idx][~train_mask[train_idx]]
        if len(observed): pools.append(observed.reshape(-1,x.shape[-1]))
    pool=np.concatenate(pools,axis=0)
    mean=pool.mean(axis=0,keepdims=True)
    scale=np.maximum(pool.std(axis=0,keepdims=True),1e-6)
    if arm == 'F0':
        z = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    else:
        z = (x - mean) / scale
        z /= np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-12)
    if arm == 'F4':
        fit = z[train_idx].reshape(-1, z.shape[-1])
        center = fit.mean(0)
        _, _, vh = np.linalg.svd(fit-center, full_matrices=False)
        basis = vh[:64].T
        z = (z-center) @ basis
        z /= np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-12)
    if train_mask is not None:
        z[train_mask] = 0
    return z.astype(np.float32)


def _lr_inner(train_x, y, valid, fit_idx, inner_idx, mask=None, c_grid=(.01,.1,1,10)):
    # A group-level masked mean with C selected only on the inner split.
    # Cache grids may retain a singleton cell axis (N,G,1,D); collapse all
    # token axes consistently with the corresponding visibility mask.
    tr = np.asarray(train_x[fit_idx]).reshape(len(fit_idx), -1, train_x.shape[-1])
    va = np.asarray(train_x[inner_idx]).reshape(len(inner_idx), -1, train_x.shape[-1])
    trm = np.ones(tr.shape[:2], bool) if mask is None else ~np.asarray(mask[fit_idx]).reshape(len(fit_idx), -1)
    vam = np.ones(va.shape[:2], bool) if mask is None else ~np.asarray(mask[inner_idx]).reshape(len(inner_idx), -1)
    a = torch.from_numpy((tr*trm[...,None]).sum(1)/trm.sum(1,keepdims=True))
    b = torch.from_numpy((va*vam[...,None]).sum(1)/vam.sum(1,keepdims=True))
    yfit=torch.from_numpy(y[fit_idx].astype(np.float32))
    def candidate(c):
        coef,bias=fit_logistic(a,yfit,c)
        auc=_auc(y[inner_idx],(b.double()@coef+bias).sigmoid().numpy())
        return auc,-c,coef,bias,c
    # The independent C values use two CPU workers; each worker uses one intra-op thread.
    with ThreadPoolExecutor(max_workers=2) as pool:
        candidates=list(pool.map(candidate,c_grid))
    return max(candidates,key=lambda item:item[:2])


def _fold_splits(protocol, settings):
    _, y, ids, assignments, repeats = fold_rows(protocol, settings)
    for repeat in repeats:
        for fold in range(settings['folds']):
            column=repeat-1
            val=np.flatnonzero(assignments[:,column]==fold)
            tr=np.flatnonzero(assignments[:,column]!=fold)
            fit_local, inner_local = inner_split(y[tr], settings['inner_fraction'], int(2027+repeat*10+fold))
            yield repeat, fold, tr, val, tr[fit_local], tr[inner_local], y, ids


def _cv_folds(settings, repeats, pilot_folds=None):
    available=[(repeat,fold) for repeat in repeats for fold in range(settings['folds'])]
    if pilot_folds is None: return available
    requested=[tuple(map(int,pair)) for pair in pilot_folds]
    if len(set(requested))!=len(requested) or not set(requested).issubset(available):
        raise ValueError('Pilot fold selection must be unique and present in the frozen CV manifest')
    return requested


def _write(stage, rows, meta, *, run_subdir=None):
    folder=Path('artifacts/runs_v2')
    report_dir=Path('reports/v2')
    if run_subdir:
        folder/=run_subdir; report_dir/=run_subdir
    folder/=stage
    report_dir.mkdir(parents=True,exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    fields=list(dict.fromkeys(key for row in rows for key in row))
    for destination, writer, value in ((folder/'results.csv',lambda p,v:write_csv(p,v,fields),rows),
                                       (report_dir/(stage+'_results.csv'),lambda p,v:write_csv(p,v,fields),rows),
                                       (folder/'run.json',write_json,meta)):
        partial=destination.with_suffix(destination.suffix+'.partial')
        writer(partial,value)
        partial.replace(destination)
    return folder


def _read_rows(path):
    """Read a CSV checkpoint while restoring scalar types needed by resumable analyses."""
    import csv
    rows=[]
    with Path(path).open(encoding='utf-8',newline='') as stream:
        for source in csv.DictReader(stream):
            row={}
            for key,value in source.items():
                if value=='': row[key]=None
                elif value.lower() in ('true','false'): row[key]=value.lower()=='true'
                else:
                    try: row[key]=int(value)
                    except ValueError:
                        try: row[key]=float(value)
                        except ValueError: row[key]=value
            rows.append(row)
    return rows


def _atomic_csv(path,rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(key for row in rows for key in row))
    partial=path.with_suffix(path.suffix+'.partial')
    write_csv(partial,rows,fields)
    partial.replace(path)


def _refresh_cv_table():
    import csv
    combined=[]
    for stage in ('r2','r3','r4','r5','r6','r7'):
        path=Path('reports/v2')/f'{stage}_results.csv'
        if path.is_file():
            combined.extend(dict(stage=stage.upper(),**r) for r in csv.DictReader(path.open(encoding='utf-8')))
    if combined:
        fields=list(dict.fromkeys(k for row in combined for k in row))
        write_csv(Path('reports/v2/all_cv_metrics.csv'),combined,fields)


def _plot_r4(rows, output_dir=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import csv
    from collections import defaultdict
    grouped=defaultdict(list)
    for r in rows:
        if r.get('status')=='ok': grouped[(r['probe'],r['regime'],r['location'],int(r['missing_groups']))].append(r)
    summary=[]
    for key,values in grouped.items():
        probe,regime,location,k=key
        summary.append({'probe':probe,'regime':regime,'location':location,'missing_groups':k,
                        'mean_auc':float(np.mean([float(r['outer_auc']) for r in values])),
                        'sd_auc':float(np.std([float(r['outer_auc']) for r in values],ddof=1)),
                        'mean_delta_clean':float(np.mean([float(r['delta_from_clean']) for r in values if r.get('delta_from_clean') not in (None,'')]))})
    output_dir=Path('reports/v2') if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    write_csv(output_dir/'r4_heatmap.csv',summary)
    locations=('central','edge_lead','edge_trail','scattered','interior'); ks=(1,2,4,6)
    probes=sorted({key[0] for key in grouped}) or ['LR','attention']
    fig,axes=plt.subplots(len(probes),2,figsize=(11,3.8*len(probes)),constrained_layout=True,squeeze=False)
    for ax,(probe,regime) in zip(axes.flat,((p,r) for p in probes for r in ('matched','clean-trained'))):
        matrix=np.full((len(locations),len(ks)),np.nan)
        for item in summary:
            if item['probe']==probe and item['regime']==regime:
                matrix[locations.index(item['location']),ks.index(item['missing_groups'])]=item['mean_auc']
        image=ax.imshow(matrix,vmin=.5,vmax=1.,cmap='viridis',aspect='auto')
        ax.set_xticks(range(len(ks)),[f'{k}/8' for k in ks]); ax.set_yticks(range(len(locations)),locations)
        ax.set_title(f'{probe} · {regime}'); ax.set_xlabel('Missing depth groups')
        for i in range(len(locations)):
            for j in range(len(ks)):
                if np.isfinite(matrix[i,j]): ax.text(j,i,f'{matrix[i,j]:.3f}',ha='center',va='center',color='white',fontsize=8)
    fig.colorbar(image,ax=axes.ravel().tolist(),label='Outer-fold AUROC')
    if probes==['LR']: fig.suptitle('Exploratory pilot: LR only; 3 preselected folds')
    fig.text(.5,.005,'AUROC conditional on one annotated neuron; CV folds share training data.',ha='center',fontsize=8)
    for ext in ('png','svg','pdf'): fig.savefig(output_dir/f'r4_heatmap.{ext}',dpi=180)
    plt.close(fig)


def _plot_r6(rows, output_dir=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    items=[r for r in rows if r.get('probe')=='LR' and r.get('H_auroc_points') is not None]
    if not items: return
    labels=[f"{r['location']} k={r['missing_groups']}\n{r['regime']}" for r in items]
    x=np.arange(len(items)); values=np.array([r['H_auroc_points'] for r in items])
    low=values-np.array([r['ci95_low'] for r in items]); high=np.array([r['ci95_high'] for r in items])-values
    fig,ax=plt.subplots(figsize=(max(9,len(items)*.65),4.5),constrained_layout=True)
    ax.bar(x,values,color=['#2878a5' if r['regime']=='matched' else '#d38a2c' for r in items])
    ax.errorbar(x,values,yerr=np.vstack((low,high)),fmt='none',ecolor='#222222',capsize=3)
    ax.axhline(3,color='#a42d2d',linestyle='--',label='G1: H = 3 points')
    ax.axhline(1,color='#666666',linestyle=':',label='G1 CI lower bound > 1')
    ax.set_xticks(x,labels,rotation=45,ha='right'); ax.set_ylabel('Oracle headroom H (AUROC points)'); ax.legend(frameon=False)
    fig.text(.5,.005,'Intervals conditional on one annotated neuron; CV folds share training data.',ha='center',fontsize=8)
    output_dir=Path('reports/v2') if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    for ext in ('png','svg','pdf'): fig.savefig(output_dir/f'r6_ceiling.{ext}',dpi=180)
    plt.close(fig)


def r2(protocol, settings, *, pilot_folds=None):
    """Compare F0–F4 on clean and 25% central observed-only inputs; choose F* on clean inner AUROC."""
    import csv
    run_subdir='pilot3' if pilot_folds is not None else None
    run_scope='exploratory three-fold LR-only pilot' if pilot_folds is not None else 'full 2x5 CV'
    report_dir=Path('reports/v2')/run_subdir if run_subdir else Path('reports/v2')
    progress=report_dir/'r2_progress.json'
    prior=report_dir/'r2_results.csv'
    rows=_read_rows(prior) if prior.is_file() else []
    state=json.loads(progress.read_text(encoding='utf-8')) if progress.is_file() else {}
    completed=set(state.get('completed_arms',[]))
    completed_folds={arm:set(values) for arm,values in state.get('completed_folds',{}).items()}
    _,y,all_ids,assignments,repeats=fold_rows(protocol,settings)
    folds_to_run=_cv_folds(settings,repeats,pilot_folds)
    for arm in ('F0','F1','F2','F3','F4'):
        if arm in completed: continue
        print(f'R2 loading {arm} features', flush=True)
        done=completed_folds.setdefault(arm,set())
        ids, data, info = feature_arm(protocol, arm)
        clean=_join_ids(ids,data['clean'],all_ids); gap=_join_ids(ids,data['gap'],all_ids)
        clean=clean.reshape(len(clean),-1,clean.shape[-1]); gap=gap.reshape(len(gap),-1,gap.shape[-1])
        print(f'R2 {arm}: {len(clean)} rows, {clean.shape[1]} tokens x {clean.shape[2]} features', flush=True)
        mask=None if data['mask'] is None else _join_ids(ids,data['mask'],all_ids)
        for repeat,fold in folds_to_run:
                fold_key=f'{repeat}-{fold}'
                if fold_key in done: continue
                column=repeat-1; subset=np.arange(len(y)); val=subset[assignments[:,column]==fold]; tr=subset[assignments[:,column]!=fold]
                fi,ii=inner_split(y[tr],settings['inner_fraction'],int(2027+repeat*10+fold)); fit,inner=tr[fi],tr[ii]
                zc=_prepare(clean,arm,fit,None,clean); zg=_prepare(gap,arm,fit,mask,clean)
                for condition,z,mm in (('clean',zc,None),('central25',zg,mask)):
                    mm=None if condition=='clean' else mask
                    if arm != 'F3':
                        candidate=_lr_inner(z,y,None,fit,inner,mm)
                        auc,_,coef,bias,c=candidate
                        valid=np.ones((len(val),z.shape[1]),bool) if mm is None else ~mm[val]
                        xval=torch.from_numpy((z[val]*valid[...,None]).sum(1)/valid.sum(1,keepdims=True))
                        p=(xval.double()@coef+bias).sigmoid().numpy()
                        rows.append(dict(arm=arm,probe='LR',repeat=repeat,fold=fold,condition=condition,inner_auc=auc,outer_auc=_auc(y[val],p),**_aux_metrics(y[val],p),C=c,tokens=z.shape[2]*z.shape[1]))
                    if condition!='clean':
                        continue
                    token=zc.reshape(len(y),-1,zc.shape[-1]); miss=np.zeros(token.shape[:2],bool)
                    clean_token=zc.reshape(len(y),-1,zc.shape[-1]); gap_token=zg.reshape(len(y),-1,zg.shape[-1])
                    clean_miss=np.zeros_like(miss); gap_miss=np.zeros_like(miss) if mask is None else mask
                    regimes=torch.from_numpy(np.stack([clean_token,gap_token])).half().cuda(); masks=torch.from_numpy(np.stack([clean_miss,gap_miss])).cuda(); visible=~masks
                    history_root=Path('artifacts/runs_v2')/(run_subdir or '')/'r2'/'histories'
                    history_prefix=f'{arm}-repeat{repeat}-fold{fold}'
                    candidates=_attention_grid(regimes,masks,visible,torch.from_numpy(y.astype(np.float32)).cuda(),
                                               torch.from_numpy(fit).cuda(),torch.from_numpy(inner).cuda(),
                                               settings['attentive']['seeds'],settings['attentive']['learning_rates'],
                                               settings['attentive'],selection_regime=0,
                                               history_dir=history_root,history_prefix=history_prefix)
                    by_seed={}
                    for seed0,rate0,model0,hist0,info0 in candidates:
                        by_seed.setdefault(seed0,[]).append((rate0,model0,hist0,info0))
                    for seed in settings['attentive']['seeds']:
                        best_attention=None
                        for rate,model,hist,fit_info in by_seed[seed]:
                            rank=(not fit_info['failed'],fit_info['inner_auroc'])
                            if best_attention is None or rank>best_attention[0]: best_attention=(rank,model,fit_info,rate)
                        _,model,fit_info,rate=best_attention
                        clean_p=scores(model,torch.from_numpy(clean_token[val]).half().cuda(),torch.from_numpy(clean_miss[val]).cuda(),torch.ones_like(torch.from_numpy(clean_miss[val])).cuda(),32)
                        gap_p=scores(model,torch.from_numpy(gap_token[val]).half().cuda(),torch.from_numpy(gap_miss[val]).cuda(),(~torch.from_numpy(gap_miss[val])).cuda(),32)
                        for condition,p in (('clean',clean_p),('central25',gap_p)):
                            rows.append(dict(arm=arm,probe='attention',repeat=repeat,fold=fold,condition=condition,inner_auc=fit_info['inner_auroc'],outer_auc=_auc(y[val],p),**_aux_metrics(y[val],p),seed=seed,learning_rate=rate,failed=fit_info['failed'],tokens=clean_token.shape[1]))
                done.add(fold_key)
                _write('r2',rows,{'stage':'R2','completed_arms':sorted(completed),'test_access':False,
                                  'scope':'exploratory three-fold pilot' if pilot_folds is not None else 'full 2x5 CV'},run_subdir=run_subdir)
                write_json(progress,{'completed_arms':sorted(completed),'completed_folds':{a:sorted(v) for a,v in completed_folds.items()},'status':'running'})
                print(f'R2 saved {arm} repeat {repeat} fold {fold+1}/{settings["folds"]}', flush=True)
        completed.add(arm)
        _write('r2',rows,{'stage':'R2','completed_arms':sorted(completed),'test_access':False,
                          'scope':'exploratory three-fold pilot' if pilot_folds is not None else 'full 2x5 CV'},run_subdir=run_subdir)
        write_json(progress,{'completed_arms':sorted(completed),'status':'running'})
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    # F* ranking is clean inner AUROC averaged across outer training folds; tie-break by fewer tokens.
    clean=[r for r in rows if r['condition']=='clean']
    ranking=[]
    for arm in ('F0','F1','F2','F3','F4'):
        rr=[r for r in clean if r['arm']==arm]
        if rr:
            family_scores=[]
            lr=[r['inner_auc'] for r in rr if r['probe']=='LR']
            if lr: family_scores.append(float(np.mean(lr)))
            att={}
            for r in rr:
                if r['probe']=='attention': att.setdefault((r['repeat'],r['fold']),[]).append(r['inner_auc'])
            if att: family_scores.append(float(np.mean([np.mean(v) for v in att.values()])))
            ranking.append((float(np.mean(family_scores)),-int(rr[0]['tokens']),-('F0','F1','F2','F3','F4').index(arm),arm))
    if ranking:
        best=max(ranking); chosen=best[3]
        write_json(report_dir/'f_star.json',{'interface':chosen,'selection':'equal mean of probe-family clean inner AUROC; attention seeds averaged within fold; ties fewer tokens, then simpler interface order F0→F4','scores':{a:score for score,_,_,a in ranking},'token_counts':{a:-tokens for _,tokens,_,a in ranking},'scope':'exploratory three-fold pilot' if pilot_folds is not None else 'full 2x5 CV'})
    result=_write('r2',rows,{'stage':'R2','f_star':ranking and max(ranking)[3],'selection_split':'inner only','test_access':False,'completed_arms':sorted(completed),'scope':'exploratory three-fold pilot' if pilot_folds is not None else 'full 2x5 CV'},run_subdir=run_subdir)
    write_json(progress,{'completed_arms':sorted(completed),'f_star':ranking and max(ranking)[3],'status':'complete'})
    _refresh_cv_table()
    return result


def _star_cache(protocol, arm, loc, count):
    grid = 4 if arm == 'F3' else 2
    ids, raw, missing = _grid_cache(grid, loc, count)
    clean_ids, clean, _ = _grid_cache(grid, 'central', 0)
    if not np.array_equal(ids, clean_ids): raise ValueError('R0 IDs are not aligned')
    if arm in ('F0','F1','F4'):
        raw=raw.mean(axis=2); clean=clean.mean(axis=2)
        # F0 is L2 only; F1/F4 apply fold-local conditioning below.
    else:
        raw=raw.reshape(len(raw),-1,raw.shape[-1]); clean=clean.reshape(len(clean),-1,clean.shape[-1])
        missing=np.repeat(missing[:,:,None],grid**2,axis=2).reshape(len(missing),-1)
    return ids, clean, raw, missing


def _fold_lr(clean, damaged, mask, y, fit, inner, val, arm, *, train_clean_only=False,
             oracle=False, recovery=None, fully_filled=False, return_clean=False):
    """Fit scaling/PCA and LR on this fold only, select C on inner data, score outer rows."""
    zc=_prepare(clean,arm,fit,None,clean)
    zd=_prepare(damaged,arm,fit,None if fully_filled else mask,clean)
    if recovery is not None: zd=recovery(zc,zd,mask,fit)
    if oracle:
        from .oracle import oracle_fill
        zd=oracle_fill(torch.from_numpy(zd),torch.from_numpy(zc),torch.from_numpy(mask)).numpy()
        train_mask=None
    else: train_mask=mask
    fit_x=zc[fit] if train_clean_only else np.concatenate((zc[fit],zd[fit]))
    fit_y=y[fit] if train_clean_only else np.tile(y[fit],2)
    fit_mask=None if train_clean_only or oracle or fully_filled else np.concatenate((np.zeros_like(mask[fit]),mask[fit]))
    inner_x=zc[inner] if train_clean_only else zd[inner]
    good=np.ones(fit_x.shape[:2],bool) if fit_mask is None else ~fit_mask
    a=(fit_x*good[...,None]).sum(1)/good.sum(1,keepdims=True)
    im=np.ones(inner_x.shape[:2],bool) if train_clean_only or oracle or fully_filled else ~mask[inner]
    b=(inner_x*im[...,None]).sum(1)/im.sum(1,keepdims=True)
    def candidate(c):
        coef,bias=fit_logistic(torch.from_numpy(a),torch.from_numpy(fit_y.astype(np.float32)),c)
        auc=_auc(y[inner],(torch.from_numpy(b).double()@coef+bias).sigmoid().numpy())
        return auc,-c,coef,bias,c
    with ThreadPoolExecutor(max_workers=2) as pool: best=max(pool.map(candidate,(.01,.1,1.,10.)),key=lambda item:item[:2])
    best_auc,_,coef,bias,best_c=best
    eval_mask=np.ones((len(val),zd.shape[1]),bool) if oracle or fully_filled else ~mask[val]
    xv=(zd[val]*eval_mask[...,None]).sum(1)/eval_mask.sum(1,keepdims=True)
    p=(torch.from_numpy(xv).double()@coef+bias).sigmoid().numpy()
    if return_clean:
        clean_x=zc[val].mean(axis=1)
        clean_p=(torch.from_numpy(clean_x).double()@coef+bias).sigmoid().numpy()
        return _auc(y[val],p),best_auc,best_c,p,clean_p
    return _auc(y[val],p),best_auc,best_c,p


def _attention_grid(train, missing, visible, labels, fit, inner, seeds, rates, settings, *,
                    selection_regime, history_dir=None, history_prefix='attention'):
    """Train independent seed/rate candidates concurrently on two CUDA streams.

    Initialization and candidate order are deterministic. Each candidate retains its own
    seed-local batch-order generator; concurrency changes scheduling, not the fit settings.
    """
    import copy
    tasks=[]
    default_stream=torch.cuda.current_stream(train.device)
    for seed in seeds:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            base=AttentionProbe(train.shape[-1],train.shape[-2],128).to(train.device)
        for rate in rates:
            model=copy.deepcopy(base)
            stream=torch.cuda.Stream(device=train.device)
            stream.wait_stream(default_stream)
            tasks.append((int(seed),float(rate),model,stream))
    def run(task):
        seed,rate,model,stream=task
        wall_start=time(); mono_start=perf_counter()
        with torch.cuda.stream(stream):
            model,history,info=fit_attentive(train,missing,visible,labels,fit,inner,seed,rate,settings,
                                             selection_regime=selection_regime,model=model)
            stream.synchronize()
        wall_seconds=time()-wall_start; mono_seconds=perf_counter()-mono_start
        info.update({'wall_seconds':wall_seconds,'monotonic_seconds':mono_seconds,
                     'suspected_suspend':abs(wall_seconds-mono_seconds)>=5.0})
        if history:
            history[-1].update({'run_wall_seconds':wall_seconds,'run_monotonic_seconds':mono_seconds,
                                'suspected_suspend':info['suspected_suspend']})
        if history_dir is not None:
            path=Path(history_dir)/f'{history_prefix}-seed{seed}-lr{rate:g}.csv'
            _atomic_csv(path,history)
        return seed,rate,model,history,info
    with ThreadPoolExecutor(max_workers=min(2,len(tasks))) as pool:
        return list(pool.map(run,tasks))


def _fold_attention(clean, damaged, mask, y, fit, inner, val, arm, settings, *,
                    clean_trained=False, fill=False, fully_filled=False,
                    history_dir=None, history_prefix='attention'):
    """Fit attentive probes with inner-only checkpoint/LR selection, return mean-seed AUROC."""
    zc=_prepare(clean,arm,fit,None,clean)
    zd=_prepare(damaged,arm,fit,None if (fill or fully_filled) else mask,clean)
    if fill:
        from .oracle import oracle_fill
        zd=oracle_fill(torch.from_numpy(zd),torch.from_numpy(zc),torch.from_numpy(mask)).numpy()
    n=len(y); empty=np.zeros(mask.shape,bool)
    gap_mask=empty if (fill or fully_filled) else mask
    if clean_trained:
        xreg=np.stack((zc,)); mreg=np.stack((empty,)); select=0
    else:
        xreg=np.stack((zc,zd)); mreg=np.stack((empty,gap_mask)); select=1
    tx=torch.from_numpy(xreg).half().cuda(); tm=torch.from_numpy(mreg).cuda(); visible=~tm
    yy=torch.from_numpy(y.astype(np.float32)).cuda(); fit_t=torch.from_numpy(fit).cuda(); inner_t=torch.from_numpy(inner).cuda()
    seed_scores=[]; seed_clean_scores=[]; seed_inner=[]; failures=[]
    candidates=_attention_grid(tx,tm,visible,yy,fit_t,inner_t,settings['attentive']['seeds'],
                               settings['attentive']['learning_rates'],settings['attentive'],
                               selection_regime=select,history_dir=history_dir,history_prefix=history_prefix)
    by_seed={}
    for seed,rate,model,history,info in candidates:
        by_seed.setdefault(seed,[]).append((rate,model,history,info))
    for seed in settings['attentive']['seeds']:
        best=None
        for rate,model,history,info in by_seed[seed]:
            rank=(not info['failed'],info['inner_auroc'])
            if best is None or rank>best[0]: best=(rank,model,info,rate)
        _,model,info,rate=best
        test_mask=empty[val] if fill else mask[val]
        probability=scores(model,torch.from_numpy(zd[val]).cuda(),torch.from_numpy(test_mask).cuda(),torch.from_numpy(~test_mask).cuda(),32)
        seed_scores.append(probability); seed_inner.append(info['inner_auroc']); failures.append(info['failed'])
        clean_probability=scores(model,torch.from_numpy(zc[val]).cuda(),torch.from_numpy(empty[val]).cuda(),torch.ones_like(torch.from_numpy(empty[val])).cuda(),32)
        seed_clean_scores.append(clean_probability)
    mean_probability=np.mean(seed_scores,axis=0)
    mean_clean=np.mean(seed_clean_scores,axis=0)
    return (_auc(y[val],mean_probability),float(np.mean(seed_inner)),float(np.std(seed_scores,axis=0).mean()),
            bool(any(failures)),_auc(y[val],mean_clean),mean_probability,mean_clean)


def _latent_metrics(clean, repaired, mask, fit, val, arm, method, loc, count, repeat, fold):
    """Compute standardized withheld-token agreement, three reference skills, and retrieval."""
    from .latent_metrics import distance
    teacher=_prepare(clean,arm,fit,None,clean)
    prediction=_prepare(repaired,arm,fit,None,clean)
    nspatial=teacher.shape[1]//8
    m=mask[val]
    records=[]
    rng=np.random.default_rng(2027)
    for token in range(teacher.shape[1]):
        selected=np.flatnonzero(m[:,token])
        if not len(selected): continue
        crop_rows=val[selected]
        truth=teacher[crop_rows,token]
        estimate=prediction[crop_rows,token]
        mse=float(np.mean((estimate-truth)**2)/max(float(np.mean(truth**2)),1e-12))
        cos,_=distance(estimate,truth)
        token_group=token//nspatial; cell=token%nspatial
        mean_ref=np.repeat(teacher[fit,token].mean(axis=0,keepdims=True),len(selected),axis=0)
        other_idx=np.arange(len(selected))
        if len(selected)>1:
            shift=int(rng.integers(1,len(selected)))
            other=truth[np.roll(other_idx,shift)]
        else: other=np.full_like(truth,np.nan)
        nn_ref=[]
        for row in crop_rows:
            observed=np.flatnonzero(~mask[row].reshape(8,nspatial)[:,cell])
            nearest=observed[np.argmin(np.abs(observed-token_group))]
            nn_ref.append(teacher[row,nearest*nspatial+cell])
        nn_ref=np.asarray(nn_ref)
        dmean,_=distance(mean_ref,truth); dother,_=distance(other,truth); dnn,_=distance(nn_ref,truth)
        # Retrieval ranks each withheld teacher among validation-fold teachers at this same token.
        candidates=teacher[val,token]
        pred_norm=estimate/np.maximum(np.linalg.norm(estimate,axis=1,keepdims=True),1e-12)
        cand_norm=candidates/np.maximum(np.linalg.norm(candidates,axis=1,keepdims=True),1e-12)
        sims=pred_norm@cand_norm.T
        ranks=[]
        for local, score in zip(selected,sims[np.arange(len(selected)),selected]):
            ranks.append(1+np.sum(sims[local]>score)+(np.sum(sims[local]==score)-1)/2)
        records.append({'method':method,'location':loc,'missing_groups':count,'repeat':repeat,'fold':fold,'token':token,
            'withheld_crops':len(selected),'cosine_distance':float(np.mean(cos)),'normalized_mse':mse,
            'skill_vs_train_mean':float(1-np.mean(distance(estimate,truth)[0])/np.mean(dmean)),
            'skill_vs_random_other_crop':float(1-np.mean(distance(estimate,truth)[0])/np.mean(dother)) if np.isfinite(dother).all() and np.mean(dother)>0 else None,
            'skill_vs_nearest_observed':float(1-np.mean(distance(estimate,truth)[0])/np.mean(dnn)) if np.mean(dnn)>0 else None,
            'retrieval_top1':float(np.mean(np.asarray(ranks)==1)),'retrieval_top5':float(np.mean(np.asarray(ranks)<=5)),
            'retrieval_mrr':float(np.mean(1/np.asarray(ranks)))})
    return records


def run_remaining(protocol, settings, stage, *, pilot_folds=None):
    """Run fold-local R4–R7 logistic analyses. R3 has a separate image-training/cache path."""
    run_subdir='pilot3' if pilot_folds is not None else None
    run_scope='exploratory three-fold LR-only pilot' if pilot_folds is not None else 'full 2x5 CV'
    output_dir=Path('reports/v2')/run_subdir if run_subdir else Path('reports/v2')
    output_dir.mkdir(parents=True,exist_ok=True)
    if stage == 'r3':
        if not (output_dir/'f_star.json').is_file(): raise RuntimeError('Freeze F* from R2 before R3')
        return r3_e0(protocol,settings,pilot_folds=pilot_folds)
    fpath=output_dir/'f_star.json'
    if not fpath.is_file(): raise RuntimeError('Run R2 and freeze F* before R4–R7')
    if stage in ('r6','r7'):
        required=('r4','r5') if stage=='r6' else ('r4','r5','r6')
        for required_stage in required:
            status_path=output_dir/f'{required_stage}_progress.json'
            if not status_path.is_file() or json.loads(status_path.read_text(encoding='utf-8')).get('status')!='complete':
                raise RuntimeError(f'{stage.upper()} requires completed {required_stage.upper()} outputs')
    arm=json.loads(fpath.read_text(encoding='utf-8'))['interface']
    _,y,ids,assignments,repeats=fold_rows(protocol,settings)
    folds_to_run=_cv_folds(settings,repeats,pilot_folds)
    selected_repeats=sorted({rep for rep,_ in folds_to_run})
    expected_oof={str(ids[i]) for rep,fold in folds_to_run
                  for i in np.flatnonzero(assignments[:,rep-1]==fold)}
    id_lookup={str(sample_id):i for i,sample_id in enumerate(ids)}
    progress_path=output_dir/f'{stage}_progress.json'
    prior_results=output_dir/f'{stage}_results.csv'
    prior_predictions=output_dir/f'{stage}_predictions.csv'
    prior_latent=output_dir/'latent_metrics.csv'
    state=json.loads(progress_path.read_text(encoding='utf-8')) if progress_path.is_file() else {}
    completed_items=set(state.get('completed_items',[]))
    rows=_read_rows(prior_results) if prior_results.is_file() else []
    prediction_rows=_read_rows(prior_predictions) if prior_predictions.is_file() else []
    latent_rows=_read_rows(prior_latent) if stage=='r7' and prior_latent.is_file() else []
    if stage=='r5':
        from itertools import combinations
        source_ids,clean,_,_=_star_cache(protocol,arm,'central',0)
        clean=_join_ids(source_ids,clean,ids)
        # Single-slot and leave-one-out evidence use clean inputs only.
        for rep,fold in folds_to_run:
                fold_key=f'{rep}-{fold}'
                if fold_key in completed_items: continue
                column=rep-1; subset=np.arange(len(y)); val=subset[assignments[:,column]==fold]; tr=subset[assignments[:,column]!=fold]
                fi,ii=inner_split(y[tr],settings['inner_fraction'],int(2027+rep*10+fold)); fit,inner=tr[fi],tr[ii]
                z=_prepare(clean,arm,fit,None,clean)
                nspatial=z.shape[1]//8
                groups=np.arange(z.shape[1]).reshape(8,nspatial)
                full=_lr_inner(z,y,None,fit,inner,None)
                full_score=(torch.from_numpy(z[val].mean(1)).double()@full[2]+full[3]).sigmoid().numpy()
                clean_auc=_auc(y[val],full_score)
                for nslots in range(1,9):
                    for selected_slots in combinations(range(8),nslots):
                        keep=np.zeros((len(y),z.shape[1]),bool); keep[:,groups[list(selected_slots)].reshape(-1)]=True
                        masked=z*keep[...,None]
                        candidate=_lr_inner(masked,y,None,fit,inner,~keep)
                        outer=(torch.from_numpy(masked[val].sum(1)/keep[val].sum(1,keepdims=True)).double()@candidate[2]+candidate[3]).sigmoid().numpy()
                        rows.append(dict(repeat=rep,fold=fold,mode='placement',observed_slots=nslots,slots=','.join(map(str,selected_slots)),
                                         inner_auc=candidate[0],outer_auc=_auc(y[val],outer),**_aux_metrics(y[val],outer),clean_auc=clean_auc,C=candidate[4]))
                for mode in ('all','single_slot','leave_one_out'):
                    for slot in (range(8) if mode!='all' else (-1,)):
                        keep=np.ones((len(y),z.shape[1]),bool)
                        if mode=='single_slot': keep[:]=False; keep[:,groups[slot]]=True
                        if mode=='leave_one_out': keep[:,groups[slot]]=False
                        xx=z*keep[...,None]
                        best=_lr_inner(xx,y,None,fit,inner,~keep)
                        valid=xx[val].sum(1)/keep[val].sum(1,keepdims=True)
                        p=(torch.from_numpy(valid).double()@best[2]+best[3]).sigmoid().numpy()
                        rows.append(dict(repeat=rep,fold=fold,mode=mode,slot=slot,inner_auc=best[0],outer_auc=_auc(y[val],p),**_aux_metrics(y[val],p),clean_auc=clean_auc,C=best[4]))
                completed_items.add(fold_key)
                _write(stage,rows,{'feature_interface':arm,'test_access':False,'probe':'LR','placement_subsets':255,
                                   'scope':run_scope},run_subdir=run_subdir)
                write_json(progress_path,{'completed_items':sorted(completed_items),'status':'running'})
        summary=[]
        placement=[r for r in rows if r['mode']=='placement']
        for rep,fold in folds_to_run:
                cell=[r for r in placement if r['repeat']==rep and r['fold']==fold]
                if not cell: continue
                clean_auc=cell[0]['clean_auc']; curve=[]
                for nslots in range(1,9):
                    vals=[r['outer_auc'] for r in cell if r['observed_slots']==nslots]
                    curve.append((nslots,max(vals),min(vals)))
                best_min=next((k for k,b,w in curve if b>=.95*clean_auc),None)
                worst_min=next((k for k,b,w in curve if w>=.95*clean_auc),None)
                summary.append({'repeat':rep,'fold':fold,'clean_auc':clean_auc,'best_placement_min_slots_95pct':best_min,
                                'worst_placement_min_slots_95pct':worst_min,'best_curve':json.dumps(curve)})
        _atomic_csv(output_dir/'r5_slot_summary.csv',summary)
        if summary:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            curves=[json.loads(r['best_curve']) for r in summary]
            fig,ax=plt.subplots(figsize=(6,4),constrained_layout=True)
            for column,label,color in ((1,'Best placement','#2878a5'),(2,'Worst placement','#d38a2c')):
                vals=np.array([[point[column] for point in curve] for curve in curves])
                ax.plot(range(1,9),vals.mean(0),marker='o',label=label,color=color)
                ax.fill_between(range(1,9),vals.mean(0)-vals.std(0),vals.mean(0)+vals.std(0),alpha=.15,color=color)
            ax.set(xlabel='Observed depth groups',ylabel='Outer-fold AUROC'); ax.legend(frameon=False)
            fig.text(.5,.005,'Exploratory pilot; folds share training data; conditional on one annotated neuron.',ha='center',fontsize=8)
            for ext in ('png','svg','pdf'): fig.savefig(output_dir/f'r5_slot_evidence.{ext}',dpi=180)
            plt.close(fig)
        result=_write(stage,rows,{'feature_interface':arm,'test_access':False,'probe':'LR','placement_subsets':255,
                                  'scope':run_scope},run_subdir=run_subdir)
        write_json(progress_path,{'completed_items':sorted(completed_items),'status':'complete'})
        return result
    locations=('central','edge_lead','edge_trail','scattered','interior')
    for loc in locations:
        for k in (1,2,4,6):
            cell_prefix=f'{loc}:{k}'
            try: cids,clean,damaged,missing=_star_cache(protocol,arm,loc,k)
            except FileNotFoundError:
                if cell_prefix+':na' not in completed_items:
                    rows.append(dict(location=loc,missing_groups=k,status='NA: R0 cache absent'))
                    completed_items.add(cell_prefix+':na')
                    _write(stage,rows,{'feature_interface':arm,'stage':stage.upper(),'test_access':False,
                                       'scope':run_scope},run_subdir=run_subdir)
                    write_json(progress_path,{'completed_items':sorted(completed_items),'status':'running'})
                continue
            clean=_join_ids(cids,clean,ids); damaged=_join_ids(cids,damaged,ids); missing=_join_ids(cids,missing,ids)
            for rep,fold in folds_to_run:
                    item_key=f'{cell_prefix}:{rep}:{fold}'
                    if item_key in completed_items: continue
                    column=rep-1; subset=np.arange(len(y)); val=subset[assignments[:,column]==fold]; tr=subset[assignments[:,column]!=fold]
                    fi,ii=inner_split(y[tr],settings['inner_fraction'],int(2027+rep*10+fold)); fit,inner=tr[fi],tr[ii]
                    if stage=='r4':
                        for clean_only in (False,True):
                            auc,inner_auc,c,prob,clean_prob=_fold_lr(clean,damaged,missing,y,fit,inner,val,arm,train_clean_only=clean_only,return_clean=True)
                            clean_auc=_auc(y[val],clean_prob)
                            rows.append(dict(repeat=rep,fold=fold,location=loc,missing_groups=k,regime='clean-trained' if clean_only else 'matched',probe='LR',inner_auc=inner_auc,outer_auc=auc,**_aux_metrics(y[val],prob),clean_auc=clean_auc,delta_from_clean=auc-clean_auc,C=c,status='ok'))
                            rows[-1].update({f'clean_{name}':value for name,value in _aux_metrics(y[val],clean_prob).items()})
                            regime='clean-trained' if clean_only else 'matched'
                            prediction_rows.extend(dict(sample_id=ids[i],repeat=rep,fold=fold,location=loc,missing_groups=k,regime=regime,probe='LR',condition='gap',probability=float(p)) for i,p in zip(val,prob))
                            prediction_rows.extend(dict(sample_id=ids[i],repeat=rep,fold=fold,location=loc,missing_groups=k,regime=regime,probe='LR',condition='clean',probability=float(p)) for i,p in zip(val,clean_prob))
                            if pilot_folds is None:
                                history_root=Path('artifacts/runs_v2')/(run_subdir or '')/stage/'histories'
                                history_prefix=f'{loc}-k{k}-repeat{rep}-fold{fold}-'+('clean-trained' if clean_only else 'matched')
                                att_auc,att_inner,seed_sd,failed,att_clean_auc,att_prob,att_clean_prob=_fold_attention(clean,damaged,missing,y,fit,inner,val,arm,settings,clean_trained=clean_only,history_dir=history_root,history_prefix=history_prefix)
                                rows.append(dict(repeat=rep,fold=fold,location=loc,missing_groups=k,regime='clean-trained' if clean_only else 'matched',probe='attention',inner_auc=att_inner,outer_auc=att_auc,**_aux_metrics(y[val],att_prob),clean_auc=att_clean_auc,delta_from_clean=att_auc-att_clean_auc,seed_sd=seed_sd,failed=failed,status='ok'))
                                prediction_rows.extend(dict(sample_id=ids[i],repeat=rep,fold=fold,location=loc,missing_groups=k,regime=regime,probe='attention',condition='gap',probability=float(p)) for i,p in zip(val,att_prob))
                                prediction_rows.extend(dict(sample_id=ids[i],repeat=rep,fold=fold,location=loc,missing_groups=k,regime=regime,probe='attention',condition='clean',probability=float(p)) for i,p in zip(val,att_clean_prob))
                    elif stage=='r6':
                        for clean_only in (False,True):
                            auc,inner_auc,c,prob=_fold_lr(clean,damaged,missing,y,fit,inner,val,arm,train_clean_only=clean_only,oracle=True)
                            rows.append(dict(repeat=rep,fold=fold,location=loc,missing_groups=k,regime='clean-trained' if clean_only else 'matched',probe='LR',arm='ORACLE-fill',inner_auc=inner_auc,outer_auc=auc,**_aux_metrics(y[val],prob),C=c,status='diagnostic'))
                            regime='clean-trained' if clean_only else 'matched'
                            prediction_rows.extend(dict(sample_id=ids[i],repeat=rep,fold=fold,location=loc,missing_groups=k,regime=regime,probe='LR',condition='oracle',probability=float(p)) for i,p in zip(val,prob))
                            if pilot_folds is None:
                                history_root=Path('artifacts/runs_v2')/(run_subdir or '')/stage/'histories'
                                history_prefix=f'{loc}-k{k}-repeat{rep}-fold{fold}-'+('clean-trained' if clean_only else 'matched')+'-oracle'
                                att_auc,att_inner,seed_sd,failed,att_clean_auc,att_prob,att_clean_prob=_fold_attention(clean,damaged,missing,y,fit,inner,val,arm,settings,clean_trained=clean_only,fill=True,history_dir=history_root,history_prefix=history_prefix)
                                rows.append(dict(repeat=rep,fold=fold,location=loc,missing_groups=k,regime='clean-trained' if clean_only else 'matched',probe='attention',arm='ORACLE-fill',inner_auc=att_inner,outer_auc=att_auc,**_aux_metrics(y[val],att_prob),clean_auc=att_clean_auc,seed_sd=seed_sd,failed=failed,status='diagnostic'))
                                prediction_rows.extend(dict(sample_id=ids[i],repeat=rep,fold=fold,location=loc,missing_groups=k,regime=regime,probe='attention',condition='oracle',probability=float(p)) for i,p in zip(val,att_prob))
                    elif stage=='r7':
                        for method in ('E4-pixel','E5-linear','E5-nn','E5-mean'):
                            repaired=damaged
                            if method=='E4-pixel':
                                try:
                                    _,_,repaired,_=_star_cache(protocol,arm,loc,k)
                                    # pixel cache is separately provenance-keyed and is loaded below
                                    grid=4 if arm=='F3' else 2
                                    pids,praw,_=_grid_cache(grid,loc,k,'pixel')
                                    repaired=_join_ids(pids,praw,ids)
                                    if arm in ('F0','F1','F4'): repaired=repaired.mean(axis=2)
                                    else: repaired=repaired.reshape(len(repaired),-1,repaired.shape[-1])
                                except FileNotFoundError:
                                    rows.append(dict(repeat=rep,fold=fold,location=loc,missing_groups=k,method=method,status='NA: pixel cache absent')); continue
                            elif method in ('E5-linear','E5-nn','E5-mean'):
                                from ..probes import recover_linear
                                grid=4 if arm=='F3' else 2
                                spatial=grid**2 if arm not in ('F0','F1','F4') else 1
                                shaped=damaged.reshape(len(y),8,spatial,-1).transpose(0,2,1,3).reshape(-1,8,damaged.shape[-1])
                                m=missing.reshape(len(y),8,spatial)[:,:,0]
                                if method=='E5-linear':
                                    t=torch.from_numpy(shaped); mt=torch.from_numpy(np.repeat(m[:,None,:],spatial,axis=1).reshape(-1,8))
                                    repaired=recover_linear(t,mt).numpy().reshape(len(y),spatial,8,-1).transpose(0,2,1,3).reshape(len(y),-1,damaged.shape[-1])
                                elif method=='E5-nn':
                                    repaired=damaged.copy().reshape(len(y),8,spatial,-1)
                                    for row in range(len(y)):
                                        known=np.flatnonzero(~m[row])
                                        for group in np.flatnonzero(m[row]):
                                            nearest=known[np.argmin(np.abs(known-group))]
                                            repaired[row,group]=repaired[row,nearest]
                                    repaired=repaired.reshape(len(y),-1,damaged.shape[-1])
                                else:
                                    slot_mean=clean[fit].reshape(len(fit),8,spatial,-1).mean(axis=0)
                                    repaired=damaged.copy().reshape(len(y),8,spatial,-1)
                                    mask3=missing.reshape(len(y),8,spatial)
                                    repaired[mask3]=np.broadcast_to(slot_mean,repaired.shape)[mask3]
                                    repaired=repaired.reshape(len(y),-1,damaged.shape[-1])
                            latent_rows.extend(_latent_metrics(clean,repaired,missing,fit,val,arm,method,loc,k,rep,fold))
                            for clean_only in (False,True):
                                auc,inner_auc,c,prob=_fold_lr(clean,repaired,missing,y,fit,inner,val,arm,train_clean_only=clean_only,fully_filled=True)
                                rows.append(dict(repeat=rep,fold=fold,location=loc,missing_groups=k,regime='clean-trained' if clean_only else 'matched',method=method,probe='LR',inner_auc=inner_auc,outer_auc=auc,**_aux_metrics(y[val],prob),C=c,status='ok'))
                                regime='clean-trained' if clean_only else 'matched'
                                prediction_rows.extend(dict(sample_id=ids[i],repeat=rep,fold=fold,location=loc,missing_groups=k,regime=regime,method=method,probe='LR',condition='recovered',probability=float(p)) for i,p in zip(val,prob))
                                if pilot_folds is None:
                                    history_root=Path('artifacts/runs_v2')/(run_subdir or '')/stage/'histories'
                                    history_prefix=f'{method}-{loc}-k{k}-repeat{rep}-fold{fold}-'+('clean-trained' if clean_only else 'matched')
                                    att_auc,att_inner,seed_sd,failed,_,att_prob,_=_fold_attention(clean,repaired,missing,y,fit,inner,val,arm,settings,clean_trained=clean_only,fully_filled=True,history_dir=history_root,history_prefix=history_prefix)
                                    rows.append(dict(repeat=rep,fold=fold,location=loc,missing_groups=k,regime='clean-trained' if clean_only else 'matched',method=method,probe='attention',inner_auc=att_inner,outer_auc=att_auc,**_aux_metrics(y[val],att_prob),seed_sd=seed_sd,failed=failed,status='ok'))
                                    prediction_rows.extend(dict(sample_id=ids[i],repeat=rep,fold=fold,location=loc,missing_groups=k,regime=regime,method=method,probe='attention',condition='recovered',probability=float(p)) for i,p in zip(val,att_prob))
                    else: raise ValueError(stage)
                    completed_items.add(item_key)
                    _write(stage,rows,{'feature_interface':arm,'stage':stage.upper(),'test_access':False,
                                       'scope':run_scope},run_subdir=run_subdir)
                    if prediction_rows: _atomic_csv(prior_predictions,prediction_rows)
                    if stage=='r7' and latent_rows: _atomic_csv(prior_latent,latent_rows)
                    write_json(progress_path,{'completed_items':sorted(completed_items),'status':'running'})
                    print(f'{stage.upper()} saved {loc} k={k}, repeat {rep} fold {fold}',flush=True)
    if stage=='r6':
        r4pred=output_dir/'r4_predictions.csv'
        if not r4pred.is_file(): raise RuntimeError('R6 requires the completed R4 out-of-fold prediction file')
        import csv
        baseline=list(csv.DictReader(r4pred.open(encoding='utf-8')))
        for row in rows:
            if row.get('status') != 'diagnostic':
                continue
            key=(row['repeat'],row['fold'],row['location'],row['missing_groups'],row['regime'],row['probe'])
            same=[p for p in baseline if (int(p['repeat']),int(p['fold']),p['location'],int(p['missing_groups']),p['regime'],p['probe'])==key and p['condition']=='gap']
            row['observed_only_auc']=_auc(np.array([y[id_lookup[p['sample_id']]] for p in same]),np.array([float(p['probability']) for p in same])) if same else None
            clean=[p for p in baseline if (int(p['repeat']),int(p['fold']),p['location'],int(p['missing_groups']),p['regime'],p['probe'])==key and p['condition']=='clean']
            row['loose_clean_ceiling']=None if not clean or not same else _auc(np.array([y[id_lookup[p['sample_id']]] for p in clean]),np.array([float(p['probability']) for p in clean]))-row['observed_only_auc']
            row['oracle_headroom_split_auc']=None if row['observed_only_auc'] is None else row['outer_auc']-row['observed_only_auc']
        oracle_predictions=prediction_rows
        headroom=[]; gate_candidates=[]
        for loc,k in (('central',2),('central',4),('central',6),('edge_lead',4),('edge_lead',6)):
            for regime in ('matched','clean-trained'):
                for probe in ('LR','attention'):
                    draws=[]
                    for rep in selected_repeats:
                        obs=[p for p in baseline if int(p['repeat'])==rep and p['location']==loc and int(p['missing_groups'])==k and p['regime']==regime and p['probe']==probe and p['condition']=='gap']
                        ora=[p for p in oracle_predictions if p['repeat']==rep and p['location']==loc and p['missing_groups']==k and p['regime']==regime and p['probe']==probe]
                        omap={p['sample_id']:float(p['probability']) for p in obs}; qmap={p['sample_id']:float(p['probability']) for p in ora}
                        sample_ids=sorted(set(omap)&set(qmap)); labels=np.array([y[id_lookup[sid0]] for sid0 in sample_ids])
                        op=np.array([omap[s] for s in sample_ids]); qp=np.array([qmap[s] for s in sample_ids])
                        if set(sample_ids)!=expected_oof or len(np.unique(labels))<2: continue
                        delta=(_auc(labels,qp)-_auc(labels,op))*100
                        rng=np.random.default_rng(int(settings.get('bootstrap_seed',2027)))
                        neg=np.flatnonzero(labels==0); pos=np.flatnonzero(labels==1); boot=[]
                        for _ in range(int(settings.get('bootstrap_replicates',2000))):
                            draw=np.concatenate((rng.choice(neg,len(neg),replace=True),rng.choice(pos,len(pos),replace=True)))
                            boot.append((_auc(labels[draw],qp[draw])-_auc(labels[draw],op[draw]))*100)
                        draws.append((delta,np.asarray(boot)))
                    if not draws: continue
                    point=float(np.mean([d[0] for d in draws]))
                    boot_mean=np.mean(np.stack([d[1] for d in draws]),axis=0)
                    lower,upper=np.quantile(boot_mean,[.025,.975])
                    item={'location':loc,'missing_groups':k,'missing_fraction':k/8,'regime':regime,'probe':probe,
                          'H_auroc_points':point,'ci95_low':float(lower),'ci95_high':float(upper),'repeat_deltas':[d[0] for d in draws],
                          'bootstrap_replicates':int(settings.get('bootstrap_replicates',2000)),'bootstrap_seed':int(settings.get('bootstrap_seed',2027))}
                    headroom.append(item)
                    if probe=='LR' and point>=3.0 and lower>1.0: gate_candidates.append(item)
        write_csv(output_dir/'headroom.csv',headroom)
        _plot_r6(headroom,output_dir)
        gate=bool(gate_candidates)
        if gate:
            primary=min(gate_candidates,key=lambda c:(c['missing_fraction'],0 if c['regime']=='clean-trained' else 1,0 if c['location']=='central' else 1))
            gate_decision={'G1':'OPEN','primary_candidate':primary}
        else: gate_decision={'G1':'CLOSED','primary_candidate':None}
        write_json(output_dir/'g1_preliminary.json',{**gate_decision,'rule':'LR H >= 3 AUROC points and paired stratified bootstrap lower 95% bound > 1 point','test_access':False,'status':'pending R7','scope':run_scope})
    if prediction_rows and stage in ('r4','r6','r7'):
        write_csv(output_dir/(stage+'_predictions.csv'),prediction_rows)
    if stage=='r7':
        import csv
        r4path,r6path=output_dir/'r4_results.csv',output_dir/'r6_results.csv'
        if r4path.is_file() and r6path.is_file():
            r4=list(csv.DictReader(r4path.open(encoding='utf-8'))); r6=list(csv.DictReader(r6path.open(encoding='utf-8')))
            key=lambda r:(int(r['repeat']),int(r['fold']),r['location'],int(r['missing_groups']),r['regime'],r['probe'])
            obs={key(r):float(r['outer_auc']) for r in r4 if r.get('status')=='ok'}
            oracle={key(r):float(r['outer_auc']) for r in r6 if r.get('status')=='diagnostic'}
            for row in rows:
                if row.get('status') != 'ok':
                    continue
                hkey=(row['repeat'],row['fold'],row['location'],row['missing_groups'],row['regime'],row['probe'])
                base=obs.get(hkey); ceiling=oracle.get(hkey)
                row['observed_only_auc']=base; row['oracle_auc']=ceiling
                row['gain_vs_observed']=None if base is None else row['outer_auc']-base
                row['oracle_headroom']=None if base is None or ceiling is None else ceiling-base
                row['fraction_of_headroom']=None if row['oracle_headroom'] in (None,0) or row['gain_vs_observed'] is None else row['gain_vs_observed']/row['oracle_headroom']
        if latent_rows:
            write_csv(output_dir/'latent_metrics.csv',latent_rows)
            correlations=[]
            latent_by={}
            for r in latent_rows:
                key=(r['method'],r['location'],r['missing_groups'],r['repeat'],r['fold'])
                latent_by.setdefault(key,[]).append(r)
            pairs=[]
            for row in rows:
                if row.get('status') != 'ok':
                    continue
                key=(row['method'],row['location'],row['missing_groups'],row['repeat'],row['fold'])
                latent=latent_by.get(key); fraction=row.get('fraction_of_headroom')
                if latent and fraction is not None:
                    for metric in ('skill_vs_train_mean','skill_vs_random_other_crop','skill_vs_nearest_observed'):
                        values=[float(item[metric]) for item in latent if item[metric] is not None]
                        if values: pairs.append((metric,float(np.mean(values)),float(fraction)))
            def rankdata(values):
                order=np.argsort(values,kind='stable'); ranks=np.empty(len(values),float); i=0
                while i<len(order):
                    j=i+1
                    while j<len(order) and values[order[j]]==values[order[i]]: j+=1
                    ranks[order[i:j]]=(i+j-1)/2+1; i=j
                return ranks
            for metric in ('skill_vs_train_mean','skill_vs_random_other_crop','skill_vs_nearest_observed'):
                selected=[p for p in pairs if p[0]==metric]
                if len(selected)>2:
                    a=rankdata(np.array([p[1] for p in selected])); b=rankdata(np.array([p[2] for p in selected]))
                    rho=float(np.corrcoef(a,b)[0,1])
                    correlations.append({'latent_reference':metric,'spearman_rho':rho,'n_method_cell_fold_rows':len(selected),'status':'descriptive; dependent CV folds'})
            if correlations: write_csv(output_dir/'rq5_spearman.csv',correlations)
        write_csv(output_dir/'recovery_fraction.csv',[r for r in rows if r.get('fraction_of_headroom') is not None])
    if stage=='r4': _plot_r4(rows,output_dir)
    result=_write(stage,rows,{'feature_interface':arm,'test_access':False,'stage':stage.upper(),'probes':['LR','attention'],'cv':'2x5 grouped folds',
                              'scope':run_scope},run_subdir=run_subdir)
    if run_subdir is None: _refresh_cv_table()
    if stage=='r7' and latent_rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        complete=[r for r in rows if r.get('fraction_of_headroom') is not None]
        latent_group={}
        for r in latent_rows:
            key=(r['method'],r['location'],r['missing_groups'],r['repeat'],r['fold'])
            latent_group.setdefault(key,[]).append(r)
        for metric,color in (('skill_vs_train_mean','#c45142'),('skill_vs_random_other_crop','#2878a5'),('skill_vs_nearest_observed','#b18322')):
            pts=[]
            for r in complete:
                key=(r['method'],r['location'],r['missing_groups'],r['repeat'],r['fold'])
                vals=[x[metric] for x in latent_group.get(key,[]) if x[metric] is not None]
                if vals: pts.append((float(np.mean(vals)),float(r['fraction_of_headroom'])))
            if len(pts)>1:
                fig,ax=plt.subplots(figsize=(5,4),constrained_layout=True)
                ax.scatter([p[0] for p in pts],[p[1] for p in pts],color=color,alpha=.75)
                ax.set(xlabel=f'Latent skill vs {metric.removeprefix("skill_vs_")}',ylabel='Fraction of oracle headroom recovered')
                fig.text(.5,.005,'CV folds share training data; conditional on one annotated neuron.',ha='center',fontsize=8)
                for ext in ('png','svg','pdf'): fig.savefig(output_dir/f'r7_latent_skill_{metric}.{ext}',dpi=180)
                plt.close(fig)
    if stage=='r7':
        preliminary=output_dir/'g1_preliminary.json'
        if not preliminary.is_file(): raise RuntimeError('G1 cannot be finalized before the R6 headroom analysis')
        gate=json.loads(preliminary.read_text(encoding='utf-8'))
        if pilot_folds is not None:
            gate['status']='exploratory pilot only; does not finalize G1'
            gate['scope']='three selected folds; rerun full 2x5 CV before any confirmatory decision'
            write_json(output_dir/'g1_pilot_decision.json',gate)
        else:
            gate['status']='final after R7'; gate['test_access']=False
            write_json(output_dir/'g1_decision.json',gate)
        import csv
        r4p=list(csv.DictReader((output_dir/'r4_predictions.csv').open(encoding='utf-8')))
        r6p=list(csv.DictReader((output_dir/'r6_predictions.csv').open(encoding='utf-8')))
        pooled=[]
        methods=sorted({p.get('method') for p in prediction_rows if p.get('method')})
        for method in methods:
            for rep in selected_repeats:
                for loc,k in sorted({(p['location'],int(p['missing_groups'])) for p in prediction_rows if p.get('method')==method}):
                    for regime in ('matched','clean-trained'):
                        for probe in ('LR','attention'):
                            key=lambda p:(int(p['repeat'])==rep and p['location']==loc and int(p['missing_groups'])==k and p['regime']==regime and p['probe']==probe)
                            obs={p['sample_id']:float(p['probability']) for p in r4p if key(p) and p['condition']=='gap'}
                            ora={p['sample_id']:float(p['probability']) for p in r6p if key(p) and p['condition']=='oracle'}
                            rec={p['sample_id']:float(p['probability']) for p in prediction_rows if key(p) and p.get('method')==method and p['condition']=='recovered'}
                            sample_ids=sorted(set(obs)&set(ora)&set(rec))
                            if not sample_ids: continue
                            labels=np.array([y[id_lookup[s]] for s in sample_ids])
                            auc_obs,auc_oracle,auc_recovery=(_auc(labels,np.array([d[s] for s in sample_ids])) for d in (obs,ora,rec))
                            headroom=auc_oracle-auc_obs
                            pooled.append({'method':method,'location':loc,'missing_groups':k,'repeat':rep,'regime':regime,'probe':probe,
                                           'n_oof':len(sample_ids),'observed_auroc':auc_obs,'oracle_auroc':auc_oracle,'recovery_auroc':auc_recovery,
                                           'gain_auroc_points':100*(auc_recovery-auc_obs),'headroom_auroc_points':100*headroom,
                                           'fraction_of_headroom':None if headroom==0 else (auc_recovery-auc_obs)/headroom})
        write_csv(output_dir/'recovery_fraction.csv',pooled)
    write_json(progress_path,{'completed_items':sorted(completed_items),'status':'complete'})
    return result


def r3_e0(protocol,settings,*,pilot_folds=None):
    """R3 E0 handcrafted-intensity baseline under the frozen grouped CV folds."""
    from ..baseline import features as e0_features
    cubes,y,ids,assignments,repeats=fold_rows(protocol,settings,load_images=True)
    from ..masks import frame_indices
    indices=frame_indices(protocol['dataset']['shape'][protocol['sampling']['axis']],protocol['sampling']['frames'])
    axis,tubelet=protocol['sampling']['axis'],protocol['sampling']['tubelet']
    rows=[]
    cache={}
    for k in (0,2,4):
        cache[k]=np.stack([e0_features(c,indices,k,tubelet,axis) for c in cubes]).astype(np.float32)[:,None,:]
    for rep,fold in _cv_folds(settings,repeats,pilot_folds):
            column=rep-1; subset=np.arange(len(y)); val=subset[assignments[:,column]==fold]; tr=subset[assignments[:,column]!=fold]
            fi,ii=inner_split(y[tr],settings['inner_fraction'],int(2027+rep*10+fold)); fit,inner=tr[fi],tr[ii]
            for k in (0,2,4):
                x=cache[k]
                best=_lr_inner(x,y,None,fit,inner)
                p=(torch.from_numpy(x[val,0]).double()@best[2]+best[3]).sigmoid().numpy()
                rows.append(dict(method='E0',repeat=rep,fold=fold,missing_groups=k,probe='LR',inner_auc=best[0],outer_auc=_auc(y[val],p),**_aux_metrics(y[val],p),C=best[4],status='exploratory-baseline'))
    run_subdir='pilot3' if pilot_folds is not None else None
    run_scope='exploratory three-fold E0-only pilot' if pilot_folds is not None else 'full 2x5 CV'
    result=_write('r3',rows,{'stage':'R3','implemented_arm':'E0 handcrafted features','test_access':False,
                              'remaining':'E1, random-init, per-slice and depth-shuffled arms need fold-local training/extraction code',
                              'scope':run_scope},run_subdir=run_subdir)
    if run_subdir is None: _refresh_cv_table()
    return result

