"""EEG Conformer baseline, within-subject stratified five-fold CV.
Run directly: defaults to both datasets, automatic CUDA, seed 666.
Independent PyTorch adaptation of EEG Conformer; no pretrained weights.
Reference: https://github.com/eeyhsong/EEG-Conformer
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import csv
import hashlib
import json
import platform
import random
import sys
from resume_support import FoldRecovery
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

class Attention(nn.Module):
    def __init__(self,dim=40,heads=10,dropout=0.5):
        super().__init__()
        if dim%heads:raise ValueError('Embedding must be divisible by heads')
        self.heads=heads;self.dim=dim
        self.q=nn.Linear(dim,dim);self.k=nn.Linear(dim,dim);self.v=nn.Linear(dim,dim)
        self.out=nn.Linear(dim,dim);self.drop=nn.Dropout(dropout)
    def forward(self,x):
        b,t,d=x.shape
        def reshape(a):return a.reshape(b,t,self.heads,d//self.heads).transpose(1,2)
        q,k,v=reshape(self.q(x)),reshape(self.k(x)),reshape(self.v(x))
        # Match author's sqrt(embedding_dim), rather than sqrt(head_dim).
        a=self.drop(torch.softmax((q@k.transpose(-1,-2))/(self.dim**0.5),dim=-1))
        return self.out((a@v).transpose(1,2).contiguous().reshape(b,t,d))

class EncoderBlock(nn.Module):
    def __init__(self,dim,heads,dropout):
        super().__init__()
        self.norm1=nn.LayerNorm(dim);self.norm2=nn.LayerNorm(dim)
        self.attention=Attention(dim,heads,dropout)
        self.drop1=nn.Dropout(dropout);self.drop2=nn.Dropout(dropout)
        self.ff=nn.Sequential(nn.Linear(dim,4*dim),nn.GELU(),nn.Dropout(dropout),nn.Linear(4*dim,dim))
    def forward(self,x):
        x=x+self.drop1(self.attention(self.norm1(x)))
        return x+self.drop2(self.ff(self.norm2(x)))

class EEGConformer(nn.Module):
    def __init__(self,channels,samples,classes,embedding=40,depth=6,heads=10,dropout=0.5):
        super().__init__()
        tokens=(samples-25+1-75)//15+1
        if tokens<1:raise ValueError('Too few time samples')
        self.tokens=tokens
        self.stem=nn.Sequential(nn.Conv2d(1,40,(1,25)),nn.Conv2d(40,40,(channels,1)),
            nn.BatchNorm2d(40),nn.ELU(),nn.AvgPool2d((1,75),(1,15)),nn.Dropout(dropout))
        self.projection=nn.Conv2d(40,embedding,1)
        self.encoder=nn.Sequential(*[EncoderBlock(embedding,heads,dropout) for _ in range(depth)])
        self.classifier=nn.Sequential(nn.Linear(tokens*embedding,256),nn.ELU(),nn.Dropout(0.5),
            nn.Linear(256,32),nn.ELU(),nn.Dropout(0.3),nn.Linear(32,classes))
    def forward(self,x):
        z=self.projection(self.stem(x.unsqueeze(1))).squeeze(2).transpose(1,2)
        return self.classifier(self.encoder(z).reshape(len(x),-1))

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
        loss.backward();opt.step()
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
    base=Path(args.output_root) if args.output_root else HERE/'result_eeg_conformer_5fold'
    out=base/name/(datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')+('_SMOKE' if args.max_subjects else '_eeg_conformer'))
    out.mkdir(parents=True,exist_ok=False)
    for f in ['splits','checkpoints','preprocessing','completed_folds']:(out/f).mkdir()
    config=dict(vars(args),dataset_name=name,data_dir=str(data),device=str(device),
        device_name=torch.cuda.get_device_name(device) if device.type=='cuda' else platform.processor(),
        X_shape=list(x.shape),label_values=label_values.tolist(),subjects=subjects.tolist(),
        architecture='EEG Conformer: conv25, full-channel conv, pool75/15, projection, pre-LN encoder, flattened MLP256/32/classes',
        attention_scaling='sqrt(embedding_dim), matching author code',
        tokens=int((x.shape[2]-25+1-75)//15+1),
        augmentation_description='same-class 8-segment reconstruction; training pool only; len(batch) synthetic trials per batch; all 751 samples retained',
        preprocessing='channel-wise mean/std fitted on training only; no EA, channel mapping or extra filtering',
        selection='outer train internal stratified 20% validation; minimum val CE; fresh refit on all outer train for selected epoch count',
        outer_cv='StratifiedKFold(5,shuffle=True,random_state=seed); original within-subject row order',
        initialization='PyTorch defaults; no pretrained weights',weight_decay=0.0,
        optimizer='Adam, eps=1e-8, betas=(0.5,0.999)',
        reporting='per-subject pooled five-fold OOF; percent macro P/R/F1; sample SD across subjects ddof=1',
        versions=dict(python=sys.version,numpy=np.__version__,sklearn=sklearn.__version__,torch=torch.__version__),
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
            net=EEGConformer(x.shape[1],x.shape[2],k,args.embedding,args.depth,args.heads,args.dropout).to(device)
            opt=torch.optim.Adam(net.parameters(),lr=args.lr,betas=(0.5,0.999),eps=1e-8,weight_decay=0)
            return net,opt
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
                            channels=x.shape[1],samples=x.shape[2],classes=k,embedding=args.embedding,depth=args.depth,
                            heads=args.heads,dropout=args.dropout,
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
    p.add_argument('--batch_size',type=int,default=16);p.add_argument('--lr',type=float,default=2e-4)
    p.add_argument('--embedding',type=int,default=40);p.add_argument('--depth',type=int,default=6)
    p.add_argument('--heads',type=int,default=10);p.add_argument('--dropout',type=float,default=0.5)
    p.add_argument('--augmentation',choices=['sr','none'],default='sr')
    p.add_argument('--max_subjects',type=int,default=0);p.add_argument('--threads',type=int,default=1)
    p.add_argument('--resume',choices=['auto','off'],default='auto')
    p.add_argument('--resume_dir',default=None,help='Optional exact previous dataset run directory; requires single dataset')
    args=p.parse_args()
    if args.resume_dir and (args.dataset=='both' or args.resume=='off'):p.error('--resume_dir requires a single --dataset and resume auto')
    if min(args.max_epochs,args.patience,args.batch_size,args.embedding,args.depth,args.heads,args.threads)<1 or args.embedding%args.heads or args.max_subjects<0 or not 0<=args.dropout<1 or args.lr<=0:p.error('Invalid hyperparameters')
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
