from pathlib import Path
import os,sys,json,math,hashlib,random,copy,time
import numpy as np,pandas as pd
from PIL import Image
root=Path(os.environ['ENDEKGAN_ROOT'])
out=Path(os.environ['JOIG_OUTPUT'])
os.environ['HF_HOME']=os.environ.get('HF_HOME', str(root/'model_cache'/'huggingface'))
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['TORCH_HOME']=str(root/'JOIG_CLEAN_HOLDOUT_20261122'/'model_cache')
import torch,torch.nn as nn,torch.nn.functional as F
from torchvision import transforms
from torchmetrics.image.fid import FrechetInceptionDistance
torch.set_num_threads(4)
assert torch.cuda.is_available()
dev=torch.device('cuda')
TRANSFORMER_NAME='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
n=json.load(open(root/'EndekGAN_T2I_IEEE_FULL_CPU_EarlyStopping_V5.ipynb',encoding='utf-8'))
s='\n'.join(''.join(c.get('source',[])) for c in n['cells'] if c['cell_type']=='code')
exec(s[s.index('def torch_import():'):s.index('def seam_loss(')])
Generator,Discriminator=model_classes()
v=root/'EndekGAN_IEEE_V5_OUTPUT'
train=pd.read_csv(v/'fixed_split'/'train_split.csv');val=pd.read_csv(root/'JOIG_CLEAN_HOLDOUT_20261122'/'validation_36_exclude_source_neighbor.csv')
assert len(train)==296 and len(val)==36
enc=Encoder('transformer_text',dev,TRANSFORMER_NAME)
et=enc.encode(train.prompt.tolist(),train.label.tolist());ev=enc.encode(val.prompt.tolist(),val.label.tolist()).to(dev)
del enc;torch.cuda.empty_cache()
tf=transforms.Compose([transforms.Resize((256,256)),transforms.RandomHorizontalFlip(.5),transforms.RandomApply([transforms.ColorJitter(brightness=.08,contrast=.08,saturation=.08,hue=.02)],p=.3),transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)])
vf=transforms.Compose([transforms.Resize((256,256)),transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)])
def im(p,t):
 with Image.open(p) as x:return t(x.convert('RGB'))
yval=torch.tensor(val.class_idx.values,device=dev,dtype=torch.long)
zval=torch.randn(36,128,generator=torch.Generator().manual_seed(90731)).to(dev)
net=FrechetInceptionDistance(feature=2048,normalize=False).inception.eval().to(dev)
def features(t):
 with torch.inference_mode():return np.concatenate([net(t[i:i+8].to(dev)).cpu().numpy().reshape(len(t[i:i+8]),2048).astype(np.float64) for i in range(0,len(t),8)])
real=features(torch.stack([((im(p,vf)+1)*127.5).clamp(0,255).byte() for p in val.image_path]))
def kid(a,b):
 def k(x,y):return (x@y.T/x.shape[1]+1)**3
 aa=k(a,a);bb=k(b,b);return float((aa.sum()-np.trace(aa))/(len(a)*(len(a)-1))+(bb.sum()-np.trace(bb))/(len(b)*(len(b)-1))-2*k(a,b).mean())
# Matched periodic G: same weights and shapes, periodic input extension before each transposed convolution.
class PeriodicTranspose(nn.ConvTranspose2d):
 def forward(self,x,output_size=None):
  z=F.pad(x,(1,1,1,1),mode='circular')
  return F.conv_transpose2d(z,self.weight,self.bias,self.stride,self.padding,self.output_padding,self.groups,self.dilation)[:,:,2:-2,2:-2]
def periodicize(g):
 for i,m in enumerate(g.net):
  if isinstance(m,nn.ConvTranspose2d):
   p=PeriodicTranspose(m.in_channels,m.out_channels,m.kernel_size,m.stride,m.padding,m.output_padding,m.groups,m.bias is not None,m.dilation)
   p.load_state_dict(m.state_dict());g.net[i]=p
  elif isinstance(m,nn.Conv2d):m.padding_mode='circular'
 return g
# Color-only differentiable augmentation: controlled pilot, not full DiffAugment policy reproduction.
def dcolor(x):
 b=torch.rand(x.size(0),1,1,1,device=x.device)-.5
 s=torch.rand(x.size(0),1,1,1,device=x.device)*2
 c=torch.rand(x.size(0),1,1,1,device=x.device)+.5
 x=x+b;mu=x.mean(dim=1,keepdim=True);x=(x-mu)*s+mu
 mu=x.mean(dim=(1,2,3),keepdim=True);return (x-mu)*c+mu
def identity(x):return x
def init(m):
 name=type(m).__name__
 if 'Conv' in name or 'Linear' in name:
  w=getattr(m,'weight_orig',None)
  if w is None:w=getattr(m,'weight',None)
  if w is not None:nn.init.normal_(w,0.,.02)
 if 'BatchNorm' in name:
  if m.weight is not None:nn.init.normal_(m.weight,1.,.02)
  if m.bias is not None:nn.init.zeros_(m.bias)
STEPS=50;seed=42
freq=train.label.value_counts()
w=torch.DoubleTensor([1/freq[x] for x in train.label])
ids=torch.multinomial(w,STEPS*4,replacement=True,generator=torch.Generator().manual_seed(seed)).reshape(STEPS,4)
# Matched batch augmentation and noise seeds independent of the differentiable augmentation RNG.
rows=[];summary=[]
for mode in ['control','diffaugment_color','periodic_generator']:
 seed_all(seed)
 g=Generator(disable_class=True);d=Discriminator(disable_class=True)
 g.apply(init);d.apply(init)
 if mode=='periodic_generator':g=periodicize(g)
 g=g.to(dev);d=d.to(dev);ema=copy.deepcopy(g).eval();ema.requires_grad_(False)
 og=torch.optim.Adam(g.parameters(),lr=2e-4,betas=(0,.999));od=torch.optim.Adam(d.parameters(),lr=1e-4,betas=(0,.999))
 aug=dcolor if mode=='diffaugment_color' else identity
 nparams=sum(p.numel() for p in g.parameters())
 start=time.time()
 for step,ii in enumerate(ids):
  torch.manual_seed(420000+step);random.seed(420000+step)
  realx=torch.stack([im(train.iloc[int(i)].image_path,tf) for i in ii]).to(dev);e=et[ii].to(dev);y=torch.tensor(train.iloc[ii.tolist()].class_idx.values,device=dev,dtype=torch.long)
  nz=torch.Generator().manual_seed(490000+step)
  zd=torch.randn(4,128,generator=nz).to(dev);zg=torch.randn(4,128,generator=nz).to(dev)
  d.requires_grad_(True);od.zero_grad(set_to_none=True)
  fake=g(zd,e,y).detach()
  ld=F.relu(1-d(aug(realx),e,y)).mean()+F.relu(1+d(aug(fake),e,y)).mean()
  ld.backward();od.step()
  if step%16==0:
   od.zero_grad(set_to_none=True);x=realx.detach().requires_grad_(True)
   grad=torch.autograd.grad(d(aug(x),e,y).sum(),x,create_graph=True)[0]
   (40*grad.square().reshape(4,-1).sum(1).mean()).backward();od.step()
  d.requires_grad_(False);og.zero_grad(set_to_none=True)
  fg=g(zg,e,y);score,ff=d(aug(fg),e,y,True)
  with torch.no_grad():_,fr=d(aug(realx),e,y,True)
  lg=-score.mean()+5*F.l1_loss(ff.mean(0),fr.mean(0))
  lg.backward();og.step()
  with torch.no_grad():
   for a,b in zip(ema.parameters(),g.parameters()):a.lerp_(b,.001)
   for a,b in zip(ema.buffers(),g.buffers()):
    if a.is_floating_point():a.lerp_(b,.001)
    else:a.copy_(b)
  assert torch.isfinite(lg) and torch.isfinite(ld)
  rows.append(dict(mode=mode,step=step+1,loss_G=float(lg.detach()),loss_D=float(ld.detach())))
 with torch.inference_mode():
  x=torch.cat([ema(zval[i:i+8],ev[i:i+8],yval[i:i+8]) for i in range(0,36,8)])
  score=kid(real,features(((x+1)*127.5).clamp(0,255).byte()))
  x=(x+1)/2;gap=float(((x[:,:,:,0]-x[:,:,:,-1]).abs().mean()+(x[:,:,0,:]-x[:,:,-1,:]).abs().mean())/2)
 summary.append(dict(mode=mode,seed=seed,steps=STEPS,validation_n=36,validation_KID_full_U=score,validation_raw_gap=gap,G_params=nparams,seconds=time.time()-start))
 pd.DataFrame(rows).to_csv(out/'pilot_trace.csv',index=False);pd.DataFrame(summary).to_csv(out/'pilot_summary.csv',index=False)
 print('PILOT',summary[-1],flush=True)
 del g,d,ema,og,od;torch.cuda.empty_cache()
assert len(summary)==3
print('PILOT DONE: feasibility only, no test partition used',flush=True)
