"""Fold-transaction recovery, including import from previous EEG Conformer runs."""
import csv
import json
import shutil
import pickle
from pathlib import Path
import numpy as np
import torch

KEYS=['dataset_name','X_shape','label_values','seeds','max_epochs','patience','batch_size','lr',
      'embedding','depth','heads','dropout','augmentation','data_sha256','architecture','preprocessing','selection']

def read_csv(path):
    if not path.is_file():return []
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

class FoldRecovery:
    def __init__(self,folder,config,report,explicit=None,enabled=True):
        self.config=config;self.report=report;self.sources=[]
        if not enabled:return
        folders=[Path(explicit)] if explicit else sorted(folder.glob('*'),reverse=True)
        for d in folders:
            try:
                if not (d/'fold_results.csv').exists() and not any((d/'completed_folds').glob('*.json')):
                    continue
                old=json.loads((d/'config.json').read_text(encoding='utf-8'))
                mismatches=[k for k in KEYS if old.get(k)!=config.get(k)]
                for k in ['torch','numpy','sklearn']:
                    if old.get('versions',{}).get(k)!=config['versions'][k]:mismatches.append('version:'+k)
                if mismatches:
                    if explicit:raise ValueError('Incompatible resume configuration: '+str(mismatches))
                    report(f'[resume] incompatible, skipped: {d.name}: {mismatches}')
                    continue
                self.sources.append((d,read_csv(d/'fold_results.csv'),read_csv(d/'oof_predictions.csv'),read_csv(d/'epochs.csv')))
            except (OSError,json.JSONDecodeError,csv.Error) as e:
                report(f'[resume] cannot read {d}: {e}')
        if explicit and not self.sources:raise ValueError('Explicit resume folder has no readable compatible results')
        report(f'[resume] compatible previous folders: {len(self.sources)}')

    def recover(self,tag,seed,sid,fold,tr,te,global_rows,y,out):
        for d,folds,predictions,epochs in self.sources:
            try:
                marker=d/'completed_folds'/f'{tag}.json'
                if marker.exists():
                    saved=json.loads(marker.read_text(encoding='utf-8'))
                    fr=saved['fold'];pr=saved['predictions'];ep=saved['epochs']
                else:
                    match=lambda r:int(r['seed'])==seed and int(r['subject_id'])==sid and int(r['fold'])==fold
                    candidates=[r for r in folds if match(r)]
                    if len(candidates)!=1:continue
                    fr=candidates[0];pr=[r for r in predictions if match(r)];ep=[r for r in epochs if match(r)]
                if len(pr)!=len(te):continue
                assert int(fr['seed'])==seed and int(fr['subject_id'])==sid and int(fr['fold'])==fold
                assert int(fr['train_n'])==len(tr) and int(fr['test_n'])==len(te)
                a=np.load(d/'splits'/f'{tag}.npz')
                for key,value in [('train_local',tr),('test_local',te),('train_global',global_rows[tr]),('test_global',global_rows[te]),('train_labels',y[tr]),('test_labels',y[te])]:
                    assert np.array_equal(a[key],value)
                assert len({int(r['global_row']) for r in pr})==len(te)
                by_row={int(r['global_row']):r for r in pr}
                pr=[by_row[int(g)] for g in global_rows[te]]
                k=len(self.config['label_values'])
                probs=np.array([[float(r[f'p{c}']) for c in range(k)] for r in pr])
                p=np.array([int(r['prediction']) for r in pr])
                assert np.isfinite(probs).all() and np.all(probs>=0) and np.all(probs<=1)
                assert np.allclose(probs.sum(1),1,atol=1e-5)
                assert np.array_equal(probs.argmax(1),p)
                assert np.array_equal([int(r['label']) for r in pr],y[te])
                assert abs(float(fr['test_acc'])-100*np.mean(p==y[te]))<1e-5
                ckpt=torch.load(d/'checkpoints'/f'{tag}.pt',map_location='cpu',weights_only=True)
                assert ckpt['classes']==k and ckpt['channels']==self.config['X_shape'][1]
                assert ckpt['samples']==self.config['X_shape'][2]
                for key in ['embedding','depth','heads','dropout']:assert ckpt[key]==self.config[key]
                assert ckpt['model_state'] and all(torch.isfinite(v).all() for v in ckpt['model_state'].values())
                scale=np.load(d/'preprocessing'/f'{tag}.npz')
                assert np.isfinite(scale['mean']).all() and np.isfinite(scale['std']).all() and (scale['std']>0).all()
                for folder,suffix in [('splits','.npz'),('checkpoints','.pt'),('preprocessing','.npz')]:
                    shutil.copy2(d/folder/(tag+suffix),out/folder/(tag+suffix))
                self.report(f'[resume] SKIP completed {tag}; imported from {d.name}')
                return fr,pr,ep,p,str(d)
            except (OSError,ValueError,KeyError,AssertionError,RuntimeError,EOFError,pickle.UnpicklingError,json.JSONDecodeError) as e:
                self.report(f'[resume] incomplete/invalid {tag} in {d.name}: {type(e).__name__}; trying next source')
        return None
