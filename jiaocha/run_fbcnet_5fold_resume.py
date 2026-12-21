"""FBCNet baseline adapted to existing 8-30Hz EEG, within-subject five-fold CV.
Fold recovery is enabled by default. Run directly: defaults to both datasets, automatic CUDA, seed 666.
Independent PyTorch adaptation; no pretraining. Requires scipy as well.
Reference: https://github.com/ravikiran-mane/FBCNet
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
import scipy
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import TensorDataset, DataLoader

HERE=Path(__file__).resolve().parent
METRICS=['accuracy_pct','precision_macro_pct','recall_macro_pct','f1_macro_pct']

BANDS=[(8.,12.),(12.,16.),(16.,20.),(20.,24.),(24.,28.),(28.,30.)]

def filter_bank(x,fs=250.,segments=4):
    """Independent per-trial zero-phase SOS filtering; output N,B,C,T."""
    if fs<=2*max(b for _,b in BANDS):raise ValueError('Invalid sampling rate')
    a=np.asarray(x,dtype=np.float64)
    a=a-a.mean(axis=-1,keepdims=True)
    usable=a.shape[-1]//segments*segments
    if usable//segments<2:raise ValueError('Too few samples per temporal segment')
    result=[]
    for lo,hi in BANDS:
        sos=butter(4,[lo,hi],btype='bandpass',fs=fs,output='sos')
        result.append(sosfiltfilt(sos,a,axis=-1)[...,:usable])
    out=np.asarray(np.stack(result,axis=1),dtype=np.float32)
    if not np.isfinite(out).all():raise ValueError('Non-finite filter bank output')
    return out

class FBCNet(nn.Module):
    def __init__(self,channels,samples,classes,m=32,segments=4):
        super().__init__()
        self.segments=segments
        self.spatial=nn.Conv2d(len(BANDS),len(BANDS)*m,(channels,1),groups=len(BANDS),bias=True)
        self.bn=nn.BatchNorm2d(len(BANDS)*m)
        self.classifier=nn.Linear(len(BANDS)*m*segments,classes)
        self.constrain()
    def forward(self,x):
        if x.ndim!=4 or x.shape[1]!=len(BANDS):raise ValueError('Expected N,B,C,T filter-bank tensor')
        z=F.silu(self.bn(self.spatial(x)))
        if z.shape[-1]%self.segments:raise ValueError('Time dimension not divisible by segments')
        z=z.reshape(z.shape[0],z.shape[1],self.segments,z.shape[-1]//self.segments)
        z=torch.log(z.var(dim=-1,unbiased=True).clamp(1e-6,1e6))
        return self.classifier(z.flatten(1))
    @torch.no_grad()
    def constrain(self):
        for weight,limit in [(self.spatial.weight,2.0),(self.classifier.weight,0.5)]:
            norms=weight.flatten(1).norm(dim=1)
            scale=torch.clamp(limit/norms.clamp_min(1e-12),max=1)
            weight.mul_(scale.reshape((-1,)+(1,)*(weight.ndim-1)))

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def scaler_fit(x):
    a=np.asarray(x,dtype=np.float64)
    mean=a.mean(axis=(0,3),keepdims=True)
    std=a.std(axis=(0,3),keepdims=True)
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

def train_epoch(model,data,opt,device):
    model.train();total=0.;count=0
    for x,y in data:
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
      'm','segments','fs','filter_bands_hz','filter','threads','device','outer_cv','optimizer','weight_decay','data_sha256','architecture','preprocessing','selection']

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
                for k in ['torch','numpy','scipy','sklearn']:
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
                for key in ['m','segments','fs']:assert ckpt[key]==self.config[key]
                assert ckpt['bands_hz']==BANDS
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
    base=Path(args.output_root) if args.output_root else HERE/'result_fbcnet_5fold'
    out=base/name/(datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')+('_SMOKE' if args.max_subjects else '_fbcnet'))
    out.mkdir(parents=True,exist_ok=False)
    for f in ['splits','checkpoints','preprocessing','completed_folds']:(out/f).mkdir()
    config=dict(vars(args),dataset_name=name,data_dir=str(data),device=str(device),
        device_name=torch.cuda.get_device_name(device) if device.type=='cuda' else platform.processor(),
        X_shape=list(x.shape),label_values=label_values.tolist(),subjects=subjects.tolist(),
        architecture='FBCNet: band-wise grouped spatial convolution, BN, Swish, segmented log-variance, linear logits',
        filter_bands_hz=[list(band) for band in BANDS],filter='Butterworth order4 SOS, zero-phase sosfiltfilt within each trial',
        input_frequency_limit='already 8-30Hz; not original wideband FBCNet protocol',
        used_samples=int(x.shape[2]//args.segments*args.segments),
        dropped_tail_samples=int(x.shape[2]%args.segments),
        preprocessing='per-band per-channel mean/std fitted on training only; no EA or channel mapping',
        selection='outer train internal stratified 20% validation; minimum val CE; fresh refit on all outer train for selected epoch count',
        outer_cv='StratifiedKFold(5,shuffle=True,random_state=seed); original within-subject row order',
        initialization='PyTorch default Kaiming uniform Conv/Linear; no pretrained weights',weight_decay=0.0,
        optimizer='Adam, eps=1e-7, betas=(0.9,0.999)',
        reporting='per-subject pooled five-fold OOF; percent macro P/R/F1; sample SD across subjects ddof=1',
        versions=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,torch=torch.__version__),
        platform=platform.platform(),source_sha256=sha256(Path(__file__)),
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
            net=FBCNet(x.shape[1],x.shape[2],k,args.m,args.segments).to(device)
            opt=torch.optim.Adam(net.parameters(),lr=args.lr,eps=1e-7,weight_decay=0)
            return net,opt
        try:
            report(f'{name} | device={device} | subjects={len(subjects)} | output={out}')
            for sid in subjects:
                global_rows=np.flatnonzero(ids==sid)
                sx=np.asarray(x[global_rows],dtype=np.float32);sy=y[global_rows]
                if not np.isfinite(sx).all() or np.bincount(sy,minlength=k).min()<5:raise ValueError('Invalid subject data')
                filtered=None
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
                        if filtered is None:filtered=filter_bank(sx,args.fs,args.segments)
                        inner_train,inner_val=train_test_split(tr,test_size=0.2,stratify=sy[tr],random_state=seed)
                        assert not np.intersect1d(inner_train,inner_val).size and not np.intersect1d(tr,te).size
                        np.savez_compressed(out/'splits'/f'{tag}.npz',train_local=tr,test_local=te,
                            train_global=global_rows[tr],test_global=global_rows[te],train_labels=sy[tr],test_labels=sy[te],
                            inner_train_local=inner_train,inner_val_local=inner_val)
                        mean,std=scaler_fit(filtered[inner_train])
                        tx=transform(filtered[inner_train],mean,std);vx=transform(filtered[inner_val],mean,std)
                        model,opt=fresh(seed)
                        dl=loader(tx,sy[inner_train],args.batch_size,True,seed)
                        best=float('inf');best_epoch=1;stale=0
                        for epoch in range(1,args.max_epochs+1):
                            tl=train_epoch(model,dl,opt,device)
                            vl,vp=evaluate(model,vx,sy[inner_val],device)
                            if not np.isfinite(vl):raise RuntimeError('Non-finite validation loss')
                            epochs.append(dict(seed=seed,subject_id=int(sid),fold=fold,phase='selection',epoch=epoch,
                                train_loss=tl,val_loss=vl,val_acc=100*accuracy_score(sy[inner_val],vp.argmax(1))))
                            if vl<best-1e-6:best=vl;best_epoch=epoch;stale=0
                            else:stale+=1
                            if epoch==1 or epoch%25==0:report(f'{tag} select {epoch}/{args.max_epochs}: loss={tl:.4f}, val_loss={vl:.4f}, best_epoch={best_epoch}')
                            if stale>=args.patience:break
                        # Discard selection model, refit freshly on all 80% outer training data.
                        mean,std=scaler_fit(filtered[tr]);tx=transform(filtered[tr],mean,std)
                        model,opt=fresh(seed);dl=loader(tx,sy[tr],args.batch_size,True,seed)
                        for epoch in range(1,best_epoch+1):
                            tl=train_epoch(model,dl,opt,device)
                            epochs.append(dict(seed=seed,subject_id=int(sid),fold=fold,phase='refit',epoch=epoch,
                                               train_loss=tl,val_loss='',val_acc=''))
                        test_loss,prob=evaluate(model,transform(filtered[te],mean,std),sy[te],device)
                        p=prob.argmax(1);oof[te]=p;seen[te]+=1
                        m=metrics(sy[te],p,k)
                        folds.append(dict(seed=seed,subject_id=int(sid),fold=fold,train_n=len(tr),test_n=len(te),
                            selected_epochs=best_epoch,best_inner_val_loss=best,test_loss=test_loss,test_acc=m['accuracy_pct'],**m))
                        for j,t in enumerate(te):
                            predictions.append(dict(seed=seed,subject_id=int(sid),fold=fold,global_row=int(global_rows[t]),
                                label=int(sy[t]),prediction=int(p[j]),**{f'p{c}':float(prob[j,c]) for c in range(k)}))
                        np.savez_compressed(out/'preprocessing'/f'{tag}.npz',mean=mean,std=std)
                        torch.save(dict(model_state={k:v.detach().cpu() for k,v in model.state_dict().items()},
                            channels=x.shape[1],samples=x.shape[2],classes=k,m=args.m,segments=args.segments,
                            fs=args.fs,bands_hz=BANDS,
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
    p.add_argument('--batch_size',type=int,default=16);p.add_argument('--lr',type=float,default=1e-3)
    p.add_argument('--m',type=int,default=32);p.add_argument('--segments',type=int,default=4)
    p.add_argument('--fs',type=float,default=250.)
    p.add_argument('--max_subjects',type=int,default=0);p.add_argument('--threads',type=int,default=1)
    p.add_argument('--resume',choices=['auto','off'],default='auto')
    p.add_argument('--resume_dir',default=None,help='Optional exact previous dataset run directory; requires single dataset')
    args=p.parse_args()
    if args.resume_dir and (args.dataset=='both' or args.resume=='off'):p.error('--resume_dir requires a single --dataset and resume auto')
    if min(args.max_epochs,args.patience,args.batch_size,args.m,args.segments,args.threads)<1 or args.max_subjects<0 or args.lr<=0 or args.fs<=60:p.error('Invalid hyperparameters')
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
