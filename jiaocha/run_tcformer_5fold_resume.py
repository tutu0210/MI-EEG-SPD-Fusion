"""TCFormer baseline, within-subject stratified five-fold CV.
Run directly: defaults to both datasets, automatic CUDA, seed 666.
Keep tcformer_model.py beside this runner. No pretrained weights.
Reference: https://github.com/Altaheri/TCFormer
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import csv
import pickle
import shutil
import hashlib
import json
import platform
import random
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import sklearn
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset, DataLoader

HERE=Path(__file__).resolve().parent
METRICS=['accuracy_pct','precision_macro_pct','recall_macro_pct','f1_macro_pct']

from tcformer_model import TCFormer

def reconstruct_trials(x,y,count,segments=8):
    """Same-class temporal reconstruction from this stage's TRAINING pool only."""
    labels=np.asarray(y,dtype=np.int64)
    classes=np.unique(labels)
    targets=np.resize(np.random.permutation(classes),count)
    np.random.shuffle(targets)
    bounds=np.linspace(0,x.shape[-1],segments+1,dtype=int)
    if np.any(np.diff(bounds)<1):raise ValueError('Too few samples for reconstruction')
    aug=np.empty((count,*x.shape[1:]),dtype=np.float32)
    for i,c in enumerate(targets):
        candidates=np.flatnonzero(labels==c)
        sources=np.random.choice(candidates,size=segments,replace=True)
        for j,src in enumerate(sources):aug[i,:,bounds[j]:bounds[j+1]]=x[src,:,bounds[j]:bounds[j+1]]
    return aug,targets

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def scaler_fit(x):
    a=np.asarray(x,dtype=np.float64)
    mean=a.mean(axis=(0,2),keepdims=True)
    std=a.std(axis=(0,2),keepdims=True)
    if np.any(std<=1e-12):raise ValueError('Near-zero variance EEG channel')
    return mean,std

def transform(x,mean,std):
    a=np.asarray((np.asarray(x,dtype=np.float64)-mean)/std,dtype=np.float32)
    if not np.isfinite(a).all():raise ValueError('Non-finite standardized input')
    return a

def loader(x,y,batch,shuffle,seed):
    gen=torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(np.asarray(y,dtype=np.int64))),
        batch_size=batch,shuffle=shuffle,generator=gen,num_workers=0,drop_last=False)

def train_epoch(model,data,opt,device,augmentation='sr'):
    model.train();total=0.;count=0
    for x,y in data:
        if augmentation=='sr':
            pool_x,pool_y=data.dataset.tensors
            aug,ay=reconstruct_trials(pool_x.numpy(),pool_y.numpy(),len(y))
            x=torch.cat((x,torch.from_numpy(aug)))
            y=torch.cat((y,torch.from_numpy(ay)))
        x,y=x.to(device),y.to(device)
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model(x),y)
        if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
        loss.backward();opt.step();model.constrain()
        total+=loss.item()*len(y);count+=len(y)
    return total/count

@torch.no_grad()
def evaluate(model,x,y,device):
    model.eval();probs=[];loss=0.
    for bx,by in loader(x,y,128,False,0):
        logits=model(bx.to(device))
        loss+=F.cross_entropy(logits,by.to(device),reduction='sum').item()
        probs.append(logits.softmax(dim=1).cpu().numpy())
    return loss/len(y),np.concatenate(probs)

def metrics(y,p,k):
    return dict(zip(METRICS,[100*accuracy_score(y,p),
        100*precision_score(y,p,labels=range(k),average='macro',zero_division=0),
        100*recall_score(y,p,labels=range(k),average='macro',zero_division=0),
        100*f1_score(y,p,labels=range(k),average='macro',zero_division=0)]))

def csv_save(path,rows):
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
def json_save(path,value):
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def find_data(explicit):
    options=[Path(explicit)] if explicit else [HERE/'data',HERE.parent/'data',
        Path('/root/autodl-tmp/Code_MIRepNet/MIRepNet-main/data'),Path('E:/Code_MIRepNet/MIRepNet-main/data')]
    for p in options:
        if all((p/f/'X.npy').is_file() for f in ['3ClassMI','AlexMI2']):return p.resolve()
    raise FileNotFoundError('Cannot find data root; use --data_root /path/to/data')

KEYS=['dataset_name','X_shape','label_values','seeds','max_epochs','patience','batch_size','lr',
      'depth','warmup','augmentation','model_sha256','lr_policy','threads','device','outer_cv','optimizer','weight_decay','data_sha256','architecture','preprocessing','selection']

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
                for key in ['depth']:assert ckpt[key]==self.config[key]
                assert ckpt['model_state'] and all(torch.isfinite(v).all() for v in ckpt['model_state'].values())
                scale=np.load(d/'preprocessing'/f'{tag}.npz')
                assert np.isfinite(scale['mean']).all() and np.isfinite(scale['std']).all() and (scale['std']>0).all()
                for folder,suffix in [('splits','.npz'),('checkpoints','.pt'),('preprocessing','.npz')]:
                    shutil.copy2(d/folder/(tag+suffix),out/folder/(tag+suffix))
                self.report(f'[resume] SKIP completed {tag}; imported from {d.name}')
                return fr,pr,ep,p,str(d)
            except (OSError,ValueError,KeyError,AssertionError,RuntimeError,TypeError,IndexError,EOFError,pickle.UnpicklingError,json.JSONDecodeError) as e:
                self.report(f'[resume] incomplete/invalid {tag} in {d.name}: {type(e).__name__}; trying next source')
        return None



def run_dataset(args,root,name,folder,k,device):
    data=root/folder
    x=np.load(data/'X.npy',mmap_mode='r',allow_pickle=False)
    raw_y=np.load(data/'labels.npy',allow_pickle=False).reshape(-1)
    raw_s=np.load(data/'subjects.npy',allow_pickle=False).reshape(-1)
    if x.ndim!=3 or len(x)!=len(raw_y) or len(x)!=len(raw_s):raise ValueError('Invalid data shapes')
    if not np.isfinite(raw_y).all() or not np.isfinite(raw_s).all():raise ValueError('Invalid labels or subject IDs')
    label_values,y=np.unique(raw_y,return_inverse=True);ids=raw_s.astype(np.int64)
    if len(label_values)!=k or not np.array_equal(ids,raw_s) or np.any(ids<1):raise ValueError('Invalid labels/IDs')
    subjects=np.unique(ids)
    if args.max_subjects:subjects=subjects[:args.max_subjects]
    base=Path(args.output_root) if args.output_root else HERE/'result_tcformer_5fold'
    out=base/name/(datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')+('_SMOKE' if args.max_subjects else '_tcformer'))
    out.mkdir(parents=True,exist_ok=False)
    for f in ['splits','checkpoints','preprocessing','completed_folds']:(out/f).mkdir()
    config=dict(vars(args),dataset_name=name,data_dir=str(data),device=str(device),
        device_name=torch.cuda.get_device_name(device) if device.type=='cuda' else platform.processor(),
        X_shape=list(x.shape),label_values=label_values.tolist(),subjects=subjects.tolist(),
        architecture='TCFormer YAML adaptation: kernels20/32/64,F1=32,D=2,d_group=16,group_attention,GQA4/2+RoPE,groupedTCN2',
        tokens=int(x.shape[2]//8//7),
        rope_convention='reference duplicated-frequency cache and pairwise rotation retained',
        augmentation_description='same-class 8-segment reconstruction; training pool only; len(batch) synthetic trials per batch; all 751 samples retained',
        preprocessing='channel-wise mean/std fitted on training only; no EA, channel mapping or extra filtering',
        selection='outer train internal stratified 20% validation; minimum val CE; fresh refit on all outer train for selected epoch count',
        outer_cv='StratifiedKFold(5,shuffle=True,random_state=seed); original within-subject row order',
        initialization='Xavier for multi-kernel front end/GQA; other layers PyTorch default, as reference module; no pretraining',
        optimizer='Adam, eps=1e-8, betas=(0.5,0.999), L2 weight_decay',
        lr_policy='linear warmup then cosine, fixed max_epochs horizon; replay same LR schedule for refit',
        reporting='per-subject pooled five-fold OOF; percent macro P/R/F1; sample SD across subjects ddof=1',
        versions=dict(python=sys.version,numpy=np.__version__,sklearn=sklearn.__version__,torch=torch.__version__),
        platform=platform.platform(),source_sha256=sha256(Path(__file__)),model_sha256=sha256(HERE/'tcformer_model.py'),
        data_sha256={f:sha256(data/f) for f in ['X.npy','labels.npy','subjects.npy']})
    json_save(out/'config.json',config);json_save(out/'status.json',{'status':'running'})
    folds=[];predictions=[];subject_rows=[];epochs=[];confusions={}
    with (out/'train.log').open('w',encoding='utf-8') as log:
        def report(s):print(s,flush=True);log.write(s+'\n');log.flush()
        recovery=FoldRecovery(base/name,config,report,args.resume_dir,args.resume=='auto')
        def commit(tag,seed,sid,fold,imported_from=None):
            match=lambda r:int(r['seed'])==seed and int(r['subject_id'])==sid and int(r['fold'])==fold
            record=dict(fold=next(r for r in folds if match(r)),
                predictions=[r for r in predictions if match(r)],epochs=[r for r in epochs if match(r)],
                imported_from=imported_from)
            json_save(out/'completed_folds'/f'{tag}.json',record)
            csv_save(out/'fold_results.csv',folds);csv_save(out/'oof_predictions.csv',predictions)
            if epochs:csv_save(out/'epochs.csv',epochs)
        def fresh(seed):
            seed_all(seed)
            net=TCFormer(x.shape[1],x.shape[2],k,args.depth).to(device)
            opt=torch.optim.Adam(net.parameters(),lr=args.lr,betas=(0.5,0.999),eps=1e-8,weight_decay=args.weight_decay)
            return net,opt
        def set_lr(opt,epoch):
            if args.warmup and epoch<=args.warmup:factor=epoch/args.warmup
            else:
                progress=(epoch-args.warmup)/max(1,args.max_epochs-args.warmup)
                factor=0.5*(1+np.cos(np.pi*min(1,max(0,progress))))
            for group in opt.param_groups:group['lr']=args.lr*factor
        try:
            report(f'{name} | device={device} | subjects={len(subjects)} | output={out}')
            for sid in subjects:
                global_rows=np.flatnonzero(ids==sid)
                sx=np.asarray(x[global_rows],dtype=np.float32);sy=y[global_rows]
                if not np.isfinite(sx).all() or np.bincount(sy,minlength=k).min()<5:raise ValueError('Invalid subject data')
                for seed in args.seeds:
                    seen=np.zeros(len(sy),int);oof=np.full(len(sy),-1,int)
                    for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(np.zeros(len(sy)),sy),1):
                        tag=f'seed{seed}_sub{sid:02d}_fold{fold}'
                        recovered=recovery.recover(tag,seed,int(sid),fold,tr,te,global_rows,sy,out)
                        if recovered is not None:
                            fr,pr,ep,p,source=recovered
                            folds.append(fr);predictions.extend(pr);epochs.extend(ep)
                            oof[te]=p;seen[te]+=1
                            commit(tag,seed,int(sid),fold,source)
                            continue
                        inner_train,inner_val=train_test_split(tr,test_size=0.2,stratify=sy[tr],random_state=seed)
                        assert not np.intersect1d(inner_train,inner_val).size and not np.intersect1d(tr,te).size
                        np.savez_compressed(out/'splits'/f'{tag}.npz',train_local=tr,test_local=te,
                            train_global=global_rows[tr],test_global=global_rows[te],train_labels=sy[tr],test_labels=sy[te],
                            inner_train_local=inner_train,inner_val_local=inner_val)
                        mean,std=scaler_fit(sx[inner_train])
                        tx=transform(sx[inner_train],mean,std);vx=transform(sx[inner_val],mean,std)
                        model,opt=fresh(seed)
                        dl=loader(tx,sy[inner_train],args.batch_size,True,seed)
                        best=float('inf');best_epoch=1;stale=0
                        for epoch in range(1,args.max_epochs+1):
                            set_lr(opt,epoch)
                            tl=train_epoch(model,dl,opt,device,args.augmentation)
                            vl,vp=evaluate(model,vx,sy[inner_val],device)
                            if not np.isfinite(vl):raise RuntimeError('Non-finite validation loss')
                            epochs.append(dict(seed=seed,subject_id=int(sid),fold=fold,phase='selection',epoch=epoch,
                                train_loss=tl,val_loss=vl,val_acc=100*accuracy_score(sy[inner_val],vp.argmax(1))))
                            if vl<best-1e-6:best=vl;best_epoch=epoch;stale=0
                            else:stale+=1
                            if epoch==1 or epoch%25==0:report(f'{tag} select {epoch}/{args.max_epochs}: loss={tl:.4f}, val_loss={vl:.4f}, best_epoch={best_epoch}')
                            if stale>=args.patience:break
                        # Discard selection model, refit freshly on all 80% outer training data.
                        mean,std=scaler_fit(sx[tr]);tx=transform(sx[tr],mean,std)
                        model,opt=fresh(seed);dl=loader(tx,sy[tr],args.batch_size,True,seed)
                        for epoch in range(1,best_epoch+1):
                            set_lr(opt,epoch)
                            tl=train_epoch(model,dl,opt,device,args.augmentation)
                            epochs.append(dict(seed=seed,subject_id=int(sid),fold=fold,phase='refit',epoch=epoch,
                                               train_loss=tl,val_loss='',val_acc=''))
                        test_loss,prob=evaluate(model,transform(sx[te],mean,std),sy[te],device)
                        p=prob.argmax(1);oof[te]=p;seen[te]+=1
                        m=metrics(sy[te],p,k)
                        folds.append(dict(seed=seed,subject_id=int(sid),fold=fold,train_n=len(tr),test_n=len(te),
                            selected_epochs=best_epoch,best_inner_val_loss=best,test_loss=test_loss,test_acc=m['accuracy_pct'],**m))
                        for j,t in enumerate(te):
                            predictions.append(dict(seed=seed,subject_id=int(sid),fold=fold,global_row=int(global_rows[t]),
                                label=int(sy[t]),prediction=int(p[j]),**{f'p{c}':float(prob[j,c]) for c in range(k)}))
                        np.savez_compressed(out/'preprocessing'/f'{tag}.npz',mean=mean,std=std)
                        torch.save(dict(model_state={k:v.detach().cpu() for k,v in model.state_dict().items()},
                            channels=x.shape[1],samples=x.shape[2],classes=k,depth=args.depth,
                            selected_epochs=best_epoch),out/'checkpoints'/f'{tag}.pt')
                        report(f'{name} {tag}: refit_epochs={best_epoch}, test={m["accuracy_pct"]:.2f}%')
                        commit(tag,seed,int(sid),fold)
                    assert np.all(seen==1) and np.all(oof>=0)
                    m=metrics(sy,oof,k)
                    subject_rows.append(dict(seed=seed,subject_id=int(sid),oof_n=len(sy),oof_acc=m['accuracy_pct'],**m))
                    confusions[f'{seed}_{sid}']=confusion_matrix(sy,oof,labels=range(k)).tolist()
                    csv_save(out/'subject_metrics.csv',subject_rows)
            summary=[]
            for seed in args.seeds:
                a=[r for r in subject_rows if r['seed']==seed];row=dict(dataset=name,seed=seed,n_subjects=len(a))
                for key in METRICS:
                    v=np.array([r[key] for r in a]);row[key+'_mean']=float(v.mean());row[key+'_sd']=float(v.std(ddof=1)) if len(v)>1 else None
                summary.append(row)
            csv_save(out/'summary.csv',summary);json_save(out/'confusion_matrices.json',confusions)
            json_save(out/'status.json',{'status':'complete','smoke':bool(args.max_subjects),'max_epochs':args.max_epochs})
            report('Complete. '+str(summary))
        except Exception as e:
            json_save(out/'status.json',{'status':'failed','error':repr(e)});raise

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data_root',default=None);p.add_argument('--output_root',default=None)
    p.add_argument('--dataset',choices=['both','Jeong2020','AlexMI'],default='both')
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    p.add_argument('--seeds',nargs='+',type=int,default=[666])
    p.add_argument('--max_epochs',type=int,default=300);p.add_argument('--patience',type=int,default=50)
    p.add_argument('--batch_size',type=int,default=16);p.add_argument('--lr',type=float,default=9e-4)
    p.add_argument('--depth',type=int,default=5)
    p.add_argument('--weight_decay',type=float,default=1e-3);p.add_argument('--warmup',type=int,default=20)
    p.add_argument('--augmentation',choices=['sr','none'],default='sr')
    p.add_argument('--max_subjects',type=int,default=0);p.add_argument('--threads',type=int,default=1)
    p.add_argument('--resume',choices=['auto','off'],default='auto')
    p.add_argument('--resume_dir',default=None,help='Optional exact previous dataset run directory; requires single dataset')
    args=p.parse_args()
    if args.resume_dir and (args.dataset=='both' or args.resume=='off'):p.error('--resume_dir requires a single --dataset and resume auto')
    if min(args.max_epochs,args.patience,args.batch_size,args.depth,args.threads)<1 or args.max_subjects<0 or args.lr<=0 or args.weight_decay<0 or args.warmup<0:p.error('Invalid hyperparameters')
    if len(set(args.seeds))!=len(args.seeds) or any(s<0 or s>2**32-1 for s in args.seeds):p.error('Invalid seeds')
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    if hasattr(torch.backends.cuda.matmul,'allow_tf32'):torch.backends.cuda.matmul.allow_tf32=False
    if hasattr(torch.backends.cudnn,'allow_tf32'):torch.backends.cudnn.allow_tf32=False
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    device=torch.device('cuda' if args.device=='auto' and torch.cuda.is_available() else 'cpu' if args.device=='auto' else args.device)
    root=find_data(args.data_root)
    for name,folder,k in [('Jeong2020','3ClassMI',3),('AlexMI','AlexMI2',2)]:
        if args.dataset in ('both',name):run_dataset(args,root,name,folder,k,device)

if __name__=='__main__':main()
