"""Independent TCFormer adaptation following Altaheri/TCFormer main YAML.
Reference: https://github.com/Altaheri/TCFormer
Requires only torch. Native multi-kernel/GQA/RoPE/group attention/grouped TCN.
"""
import torch
from torch import nn
from torch.nn import functional as F

def init_xavier(module):
    for m in module.modules():
        if isinstance(m,(nn.Conv1d,nn.Conv2d,nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:nn.init.zeros_(m.bias)

class MultiKernel(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.branches=nn.ModuleList([nn.Sequential(nn.ZeroPad2d((k//2-1,k//2,0,0)),
            nn.Conv2d(1,32,(1,k),bias=False),nn.BatchNorm2d(32)) for k in (20,32,64)])
        self.spatial=nn.Sequential(nn.Conv2d(96,192,(channels,1),groups=96,bias=False),nn.BatchNorm2d(192),nn.ELU())
        self.pool1=nn.AvgPool2d((1,8));self.drop1=nn.Dropout(0.4)
        self.reduce=nn.Sequential(nn.Conv2d(192,48,1,groups=3,bias=False),nn.BatchNorm2d(48))
        self.temporal=nn.Sequential(nn.ZeroPad2d((7,8,0,0)),nn.Conv2d(48,48,(1,16),groups=3,bias=False),nn.BatchNorm2d(48),nn.ELU())
        self.att1=nn.Conv2d(48,12,1,groups=3,bias=False)
        self.att2=nn.Conv2d(12,3,1,groups=3,bias=False)
        self.pool2=nn.AvgPool2d((1,7));self.drop2=nn.Dropout(0.4)
        init_xavier(self)
    def forward(self,x):
        x=x.unsqueeze(1)
        z=torch.cat([m(x) for m in self.branches],dim=1)
        z=self.drop1(self.pool1(self.spatial(z)))
        z=self.temporal(self.reduce(z))
        weights=torch.sigmoid(self.att2(F.relu(self.att1(z.mean(dim=(2,3),keepdim=True)))))
        weighted=z.reshape(len(z),3,16,1,z.shape[-1])*weights.unsqueeze(2)
        z=z+weighted.reshape_as(z)
        return self.drop2(self.pool2(z)).squeeze(2)

class GQA(nn.Module):
    def __init__(self):
        super().__init__()
        self.query=nn.Linear(48,48,bias=False)
        self.keyvalue=nn.Linear(48,48,bias=False) # 2 kv heads x 2 x 12
        self.output=nn.Linear(48,48,bias=False);self.drop=nn.Dropout(0.4)
        init_xavier(self)
    def forward(self,x):
        b,t,_=x.shape
        q=self.query(x).reshape(b,t,4,12).transpose(1,2)
        kv=self.keyvalue(x).reshape(b,t,2,2,12)
        k=kv[:,:,:,0,:].transpose(1,2).repeat_interleave(2,dim=1)
        v=kv[:,:,:,1,:].transpose(1,2).repeat_interleave(2,dim=1)
        # Preserve the reference repository's duplicated-frequency cache layout
        # and pairwise rotation convention, instead of silently changing RoPE.
        freq=torch.outer(torch.arange(t,device=x.device,dtype=torch.float32),
            10000.**(-torch.arange(0,12,2,device=x.device,dtype=torch.float32)/12))
        phase=torch.cat((freq,freq),dim=-1)
        def rotate(a):return torch.stack((-a[...,1::2],a[...,::2]),dim=-1).flatten(-2)
        q=q*phase.cos()+rotate(q)*phase.sin()
        k=k*phase.cos()+rotate(k)*phase.sin()
        a=self.drop(torch.softmax((q@k.transpose(-1,-2))/(12**0.5),dim=-1))
        return self.output((a@v).transpose(1,2).contiguous().reshape(b,t,48))

class Block(nn.Module):
    def __init__(self,drop_path):
        super().__init__();self.prob=drop_path
        self.n1=nn.LayerNorm(48);self.n2=nn.LayerNorm(48);self.att=GQA()
        self.ff=nn.Sequential(nn.Linear(48,96),nn.GELU(),nn.Linear(96,48),nn.Dropout(0.4))
    def path(self,x):
        if not self.training or self.prob==0:return x
        keep=1-self.prob
        mask=(torch.rand((len(x),1,1),device=x.device)<keep).to(x.dtype)
        return x*mask/keep
    def forward(self,x):
        x=x+self.path(self.att(self.n1(x)))
        return x+self.path(self.ff(self.n2(x)))

class CausalResidual(nn.Module):
    def __init__(self,dilation):
        super().__init__();self.pad=3*dilation
        self.c1=nn.Conv1d(64,64,4,groups=4,dilation=dilation)
        self.c2=nn.Conv1d(64,64,4,groups=4,dilation=dilation)
        nn.init.zeros_(self.c1.bias);nn.init.zeros_(self.c2.bias)
        self.b1=nn.BatchNorm1d(64);self.b2=nn.BatchNorm1d(64)
        self.drop1=nn.Dropout(0.3);self.drop2=nn.Dropout(0.3)
    def forward(self,x):
        z=self.drop1(F.elu(self.b1(self.c1(F.pad(x,(self.pad,0))))))
        z=self.drop2(F.elu(self.b2(self.c2(F.pad(z,(self.pad,0))))))
        return F.elu(x+z)

class TCFormer(nn.Module):
    def __init__(self,channels,samples,classes,depth=5):
        super().__init__()
        if samples//8//7<2:raise ValueError('Input too short')
        self.tokens=samples//8//7;self.classes=classes
        self.features=MultiKernel(channels)
        self.mix=nn.Sequential(nn.Conv1d(48,48,1,bias=False),nn.BatchNorm1d(48),nn.SiLU())
        self.encoder=nn.Sequential(*[Block(float(v*v*0.25)) for v in torch.linspace(0,1,depth)])
        self.reduce=nn.Sequential(nn.Conv1d(48,16,1,bias=False),nn.BatchNorm1d(16),nn.SiLU())
        self.tcn=nn.Sequential(CausalResidual(1),CausalResidual(2))
        self.classifier=nn.Conv1d(64,classes*4,1,groups=4)
        self.constrain()
    def forward(self,x):
        conv=self.features(x)
        z=self.encoder(self.mix(conv).transpose(1,2))
        z=torch.cat((conv,self.reduce(z.transpose(1,2))),dim=1)
        z=self.tcn(z)[:,:,-1:]
        return self.classifier(z).reshape(len(x),4,self.classes).mean(dim=1)
    @torch.no_grad()
    def constrain(self):
        w=self.classifier.weight
        norm=w.flatten(1).norm(dim=1)
        w.mul_((0.25/norm.clamp_min(1e-12)).clamp(max=1).reshape(-1,1,1))
