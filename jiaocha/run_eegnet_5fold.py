"""EEGNet-8,2 baseline, within-subject 80/20 stratified five-fold CV.
Run directly: defaults to both datasets, automatic CUDA, seed 666.
PyTorch adaptation of EEGNet (Lawhern et al. 2018), not pretrained.
Reference: https://github.com/vlawhern/arl-eegmodels/blob/master/EEGModels.py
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

class SameTemporal(nn.Module):
    def __init__(self, cin, cout, kernel, groups=1):
        super().__init__()
        self.kernel=kernel
        self.conv=nn.Conv2d(cin,cout,(1,kernel),groups=groups,bias=False)
    def forward(self,x):
        n=self.kernel-1
        return self.conv(F.pad(x,(n//2,n-n//2,0,0)))

class EEGNet(nn.Module):
    def __init__(self,channels,samples,classes,kernel=125,dropout=0.5):
        super().__init__()
        if samples<32:raise ValueError('Need at least 32 time samples')
        self.temporal=SameTemporal(1,8,kernel)
        self.bn1=nn.BatchNorm2d(8,eps=1e-3,momentum=0.01)
        self.spatial=nn.Conv2d(8,16,(channels,1),groups=8,bias=False)
        self.bn2=nn.BatchNorm2d(16,eps=1e-3,momentum=0.01)
        self.depthwise=SameTemporal(16,16,16,groups=16)
        self.pointwise=nn.Conv2d(16,16,1,bias=False)
        self.bn3=nn.BatchNorm2d(16,eps=1e-3,momentum=0.01)
        self.dropout=nn.Dropout(dropout)
        self.classifier=nn.Linear(16*((samples//4)//8),classes)
        for layer in self.modules():
            if isinstance(layer,(nn.Conv2d,nn.Linear)):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:nn.init.zeros_(layer.bias)
        self.constrain()
    def forward(self,x):
        x=x.unsqueeze(1)
        x=self.bn1(self.temporal(x))
        x=self.dropout(F.avg_pool2d(F.elu(self.bn2(self.spatial(x))),(1,4)))
        x=self.dropout(F.avg_pool2d(F.elu(self.bn3(self.pointwise(self.depthwise(x)))),(1,8)))
        return self.classifier(x.flatten(1))
    @torch.no_grad()
    def constrain(self):
        for weight,limit in [(self.spatial.weight,1.0),(self.classifier.weight,0.25)]:
            norms=weight.flatten(1).norm(dim=1)
            scale=torch.clamp(limit/norms.clamp_min(1e-12),max=1)
            weight.mul_(scale.reshape((-1,)+(1,)*(weight.ndim-1)))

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
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def json_save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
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
    base=Path(args.output_root) if args.output_root else HERE/'result_eegnet_5fold'
    out=base/name/(datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')+('_SMOKE' if args.max_subjects else '_eegnet'))
    out.mkdir(parents=True,exist_ok=False)
    for f in ['splits','checkpoints','preprocessing']:(out/f).mkdir()
    config=dict(vars(args),dataset_name=name,data_dir=str(data),device=str(device),
        device_name=torch.cuda.get_device_name(device) if device.type=='cuda' else platform.processor(),
        X_shape=list(x.shape),label_values=label_values.tolist(),subjects=subjects.tolist(),
        architecture='EEGNet-8,2; F1=8,D=2,F2=16; temporal kernel=125 at 250Hz; separable kernel=16; pool=4,8',
        preprocessing='channel-wise mean/std fitted on training only; no EA, channel mapping or extra filtering',
        selection='outer train internal stratified 20% validation; minimum val CE; fresh refit on all outer train for selected epoch count',
        outer_cv='StratifiedKFold(5,shuffle=True,random_state=seed); original within-subject row order',
        initialization='random Xavier; no pretrained weights',weight_decay=0.0,
        optimizer='Adam, eps=1e-7, betas=(0.9,0.999)',
        reporting='per-subject pooled five-fold OOF; percent macro P/R/F1; sample SD across subjects ddof=1',
        versions=dict(python=sys.version,numpy=np.__version__,sklearn=sklearn.__version__,torch=torch.__version__),
        platform=platform.platform(),source_sha256=sha256(Path(__file__)),
        data_sha256={f:sha256(data/f) for f in ['X.npy','labels.npy','subjects.npy']})
    json_save(out/'config.json',config);json_save(out/'status.json',{'status':'running'})
    folds=[];predictions=[];subject_rows=[];epochs=[];confusions={}
    with (out/'train.log').open('w',encoding='utf-8') as log:
        def report(s):print(s,flush=True);log.write(s+'\n');log.flush()
        def fresh(seed):
            seed_all(seed)
            net=EEGNet(x.shape[1],x.shape[2],k,args.kernel,args.dropout).to(device)
            opt=torch.optim.Adam(net.parameters(),lr=args.lr,eps=1e-7,weight_decay=0)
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
                        mean,std=scaler_fit(sx[tr]);tx=transform(sx[tr],mean,std)
                        model,opt=fresh(seed);dl=loader(tx,sy[tr],args.batch_size,True,seed)
                        for epoch in range(1,best_epoch+1):
                            tl=train_epoch(model,dl,opt,device)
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
                            channels=x.shape[1],samples=x.shape[2],classes=k,kernel=args.kernel,dropout=args.dropout,
                            selected_epochs=best_epoch),out/'checkpoints'/f'{tag}.pt')
                        report(f'{name} {tag}: refit_epochs={best_epoch}, test={m["accuracy_pct"]:.2f}%')
                        csv_save(out/'fold_results.csv',folds);csv_save(out/'oof_predictions.csv',predictions)
                        csv_save(out/'epochs.csv',epochs)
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
    p.add_argument('--kernel',type=int,default=125);p.add_argument('--dropout',type=float,default=0.5)
    p.add_argument('--max_subjects',type=int,default=0);p.add_argument('--threads',type=int,default=1)
    args=p.parse_args()
    if min(args.max_epochs,args.patience,args.batch_size,args.kernel,args.threads)<1 or args.max_subjects<0 or not 0<=args.dropout<1 or args.lr<=0:p.error('Invalid hyperparameters')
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
