"""Causal transfer operators with per-branch parameters and explicit token state."""
import math
import torch
from torch import nn
from torch.nn import functional as F

def zero_linear(a,b,bias=False):
    m=nn.Linear(a,b,bias=bias)
    nn.init.zeros_(m.weight)
    if bias:
        nn.init.zeros_(m.bias)
    return m

def gain():
    return nn.Parameter(torch.zeros(()))

def relu_at_zero(x):
    return torch.where(x>=0,x,torch.zeros_like(x))

def rms(x):
    return F.rms_norm(x,(x.size(-1),))

class RoleGroup(nn.Module):
    def __init__(self,d,depth,roles):
        super().__init__()
        self.groups=8
        self.roles=roles
        self.depth=depth
        width=(4*depth//64+1)*64
        self.up=nn.Linear(d,width,bias=False)
        nn.init.normal_(self.up.weight,std=d**-.5)
        self.down=zero_linear(width,roles*self.groups*depth)
        self.prior=nn.Parameter(torch.zeros(roles,self.groups,depth))
        with torch.no_grad():
            self.prior[:,:,-1]=1.

    def forward(self,h,history):
        b,t,d=h.shape
        w=self.down(F.gelu(self.up(rms(h)))).reshape(b,t,self.roles,self.groups,self.depth)
        w=w.to(h.dtype)+self.prior
        x=torch.stack(history,dim=-1).reshape(b,t,self.groups,d//self.groups,self.depth)
        return torch.einsum("btrgl,btgdl->btrgd",w.float(),x.float()).flatten(-2).to(h.dtype).unbind(2)

class DcaRole(nn.Module):
    def __init__(self,d,depth):
        super().__init__()
        self.bias=nn.Parameter(torch.ones(min(depth,4),d))
        self.scores=nn.Parameter(torch.zeros(d))

    def forward(self,x,history):
        short=history if len(history)<=4 else [history[0],sum(history[1:-2]),*history[-2:]]
        h=torch.stack(short,dim=-2)
        delta=relu_at_zero((h*self.scores).sum(-1,keepdim=True))+(self.bias-1.)
        return x+(delta*h).sum(-2)

class AttentionResidual(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.query=nn.Parameter(torch.zeros(d))

    def forward(self,h,history):
        x=torch.stack(history,dim=-2)
        att=(rms(x)*self.query).sum(-1).float().softmax(-1).to(h.dtype)
        # n times the softmax restores native residual sum at the uniform initialization.
        return h+((att*len(history)-1.).unsqueeze(-1)*x).sum(-2)

class WideSub(nn.Module):
    def __init__(self,blocks,live,dim,mode,layer):
        super().__init__()
        self.mode=mode
        self.blocks,self.live=blocks,live
        pre=torch.zeros(live,blocks)
        pre[:,:live]=torch.eye(live)
        self.pre=nn.Parameter(pre)
        post=torch.zeros(blocks,live)
        post[:live]=torch.eye(live)
        self.post=nn.Parameter(post)
        self.mix=nn.Parameter(torch.eye(blocks))
        if mode in ("mHC","HyperConnections"):
            self.pre_dynamic=zero_linear(dim,blocks)
            self.post_dynamic=zero_linear(dim,blocks)
            self.mix_dynamic=zero_linear(dim,blocks**2)
            if mode=="mHC":
                self.pre.data.zero_()
                self.post.data.zero_()
                self.mix.data.zero_()
                self.mix.data.diagonal().fill_(1.)
            else:
                self.pre.data.zero_()
                self.pre.data[0,layer%blocks]=1.
                self.post.data.fill_(1.)

    def coefs(self,state):
        if self.mode not in ("mHC","HyperConnections"):
            return self.pre,self.post,self.mix
        b,t,n,d=state.shape
        merged=rms(state.flatten(-2))
        pre=self.pre+self.pre_dynamic(merged).unsqueeze(-2).tanh()
        post=self.post+self.post_dynamic(merged).unsqueeze(-1).tanh()
        mix=self.mix+self.mix_dynamic(merged).reshape(b,t,n,n).tanh()
        if self.mode=="mHC":
            pre=pre.float().softmax(-1)
            post=2*post.sigmoid()
            # Exact 2x2 doubly stochastic Sinkhorn solution for exp(logits).
            l=mix.float()
            s=((l[...,0,0]+l[...,1,1]-l[...,0,1]-l[...,1,0])/2).sigmoid()
            mix=torch.stack((s,1-s,1-s,s),dim=-1).view(b,t,n,n)
        return pre,post,mix

    def read(self,state,coef):
        return torch.einsum("...ij,...jd->...id",coef.float(),state.float()).flatten(-2).to(state.dtype)

    def write(self,state,delta,post,mix):
        d=delta.reshape(*delta.shape[:-1],self.live,-1)
        result=torch.einsum("...mn,...nd->...md",mix.float(),state.float())
        result+=torch.einsum("...mn,...nd->...md",post.float(),d.float())
        return result.to(state.dtype)

class HiResBlock(nn.Module):
    """Read/write at block boundaries, retaining the entire inner pretrained block."""
    def __init__(self,d):
        super().__init__()
        self.reader=zero_linear(2*d,d)
        self.writer=zero_linear(d,2*d)
        self.gain=gain()

    def begin(self,state):
        packed=torch.cat(state,dim=-1)
        return state[0]+self.reader(packed)

    def finish(self,state,x,z):
        a,b=self.writer(z-x).chunk(2,dim=-1)
        unnorm=torch.cat((state[0]+(z-x)+a,state[1]+b),dim=-1)
        baseline=torch.cat((z,state[1]+b),dim=-1)
        # The post-normalized wider recurrence is admitted from an identity transfer.
        wide=baseline+self.gain*(rms(unnorm)-baseline)
        return wide.chunk(2,dim=-1)

class NormTransfer(nn.Module):
    def __init__(self,old):
        super().__init__()
        self.alpha=nn.Parameter(torch.tensor(.5))
        self.weight=nn.Parameter(old.weight.detach().clone())
        self.bias=nn.Parameter(old.bias.detach().clone())
        self.gain=gain()

    def forward(self,x,normalized):
        new=torch.tanh(self.alpha*x)*self.weight+self.bias
        return normalized+self.gain*(new-normalized)

class ActivationTransfer(nn.Module):
    def __init__(self,method):
        super().__init__()
        self.method=method
        self.gain=gain()
        if method=="xIELU":
            self.pos=nn.Parameter(torch.tensor(math.log(math.expm1(.8))))
            self.neg=nn.Parameter(torch.tensor(math.log(math.expm1(.3))))

    def forward(self,x,old):
        if self.method=="SquaredReLU":
            new=x.relu().square()
        else:
            z=x.float()
            b=.5
            a_p=F.softplus(self.pos)
            a_n=b+F.softplus(self.neg)
            xneg=z.clamp_max(0)
            new=torch.where(z>=0,a_p*z.square()+b*z,a_n*(xneg.expm1()-xneg)+b*z).to(x.dtype)
        return old+self.gain*(new-old)

class Filter(nn.Module):
    """Incremental and dense causal filters on the same lag convention."""
    def __init__(self,d,heads,method):
        super().__init__()
        self.method=method
        self.d=d
        self.heads=heads
        self.gain=gain()
        if method=="MBF":
            self.width=7
            self.branches=nn.Parameter(torch.randn(3,d,7)*.02)
            self.gates=nn.Parameter(torch.zeros(heads,3))
            lags=torch.arange(7)[None,:]
            self.register_buffer("support",lags>=torch.tensor([4,2,0])[:,None])
        else:
            self.width=16
            self.alpha=nn.Parameter(torch.zeros(d))
            self.delta=nn.Parameter(torch.zeros(d))
            self.beta=nn.Parameter(torch.ones(d))

    def coeff(self):
        if self.method=="MBF":
            w=self.gates.softmax(-1).T.repeat_interleave(self.d//self.heads,dim=1)
            return (self.branches*w[...,None]*self.support[:,None]).sum(0)
        a,d=self.alpha.sigmoid(),self.delta.sigmoid()
        lag=torch.arange(self.width-1,-1,-1,device=a.device)
        return (a*self.beta)[:,None]*(1-a*d)[:,None].pow(lag)

    def forward(self,x,state=None):
        k=self.coeff().to(x.dtype)
        h=x.transpose(1,2).contiguous()
        if state is None:
            y=F.conv1d(F.pad(h,(self.width-1,0)),k[:,None],groups=self.d)
        else:
            left=state.get("filter")
            if left is None:
                left=h.new_zeros((len(h),self.d,self.width-1))
            window=torch.cat((left,h),dim=-1)
            state["filter"]=window[:,:,1:]
            y=(window*k).sum(-1,keepdim=True)
        return x+self.gain*y.transpose(1,2)

class EngramLookup(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.gain=gain()
        self.primes=(509,521,523,541)
        self.tables=nn.ModuleList(nn.Embedding(p,32) for p in self.primes)
        self.key=nn.Linear(128,d,bias=False)
        self.value=nn.Linear(128,d,bias=False)
        self.conv=nn.Parameter(torch.randn(d,1,4)*.02)
        self.d=d

    def forward(self,h,ids,state):
        if ids is None:
            return h
        a,b,c=ids.unbind(-1)
        idxs=((a*1793)^(b*1823),(a*4409)^(b*2269),
              (a*9173)^(b*5261)^(c*1069),(a*4973)^(b*9857)^(c*8837))
        mem=torch.cat([table(idx%p) for table,idx,p in zip(self.tables,idxs,self.primes,strict=True)],dim=-1)
        q,k=rms(h),rms(self.key(mem))
        w=(q*k).sum(-1,keepdim=True)/math.sqrt(self.d)
        w=(w.sign()*(w.abs()+1e-8).sqrt()).sigmoid()
        v=self.value(mem)*w
        v=v.masked_fill((a==0).unsqueeze(-1),0.)
        z=v.transpose(1,2).contiguous()
        if state is None:
            filt=F.conv1d(F.pad(z,(9,0)),self.conv,dilation=3,groups=self.d)
        else:
            left=state.get("engram")
            if left is None:
                left=z.new_zeros((len(z),self.d,9))
            window=torch.cat((left,z),dim=-1)
            state["engram"]=window[:,:,1:]
            filt=(window[:,:,::3]*self.conv[:,0].to(v.dtype)).sum(-1,keepdim=True)
        return h+self.gain*(v+F.silu(filt.transpose(1,2)))
