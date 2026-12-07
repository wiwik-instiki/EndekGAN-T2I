# JOIG R4 matched-budget training and validation. No test partition is mounted.
import os,sys,math,json,hashlib,random,copy,time,zipfile,shutil,subprocess
from pathlib import Path
from collections import defaultdict
import numpy as np,pandas as pd
from PIL import Image
import torch,torch.nn as nn,torch.nn.functional as F
from torchvision import transforms
from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler
TRANSFORMER_NAME='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
def torch_import():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import transforms
    return torch,nn,F,transforms

def seed_all(seed):
    torch,_,_,_=torch_import()
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False

def device_auto(request='auto'):
    torch,_,_,_=torch_import()
    return torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if request=='auto' else request)

class Encoder:
    def __init__(self, mode, device, model_name=TRANSFORMER_NAME, out_dim=384):
        self.mode=mode;self.device=device;self.out_dim=out_dim;self.model_name=model_name
        if mode=='transformer_text':
            try:
                from transformers import AutoModel, AutoTokenizer
                self.tokenizer=AutoTokenizer.from_pretrained(model_name)
                self.model=AutoModel.from_pretrained(model_name).to(device).eval()
                self.out_dim=int(self.model.config.hidden_size)
                if self.out_dim != out_dim:raise ValueError(f'Transformer size {self.out_dim} != expected {out_dim}')
            except Exception as exc:
                raise RuntimeError('Transformer encoder unavailable. STOPPING; never silently replace with hash_text.') from exc
        elif mode not in ['cat','hash_text']:
            raise ValueError(f'Invalid encoder: {mode}')

    def encode(self,prompts,labels,batch_size=24):
        torch,_,F,_=torch_import()
        if len(prompts)!=len(labels):raise ValueError('prompts and labels length mismatch')
        if self.mode=='cat':
            arr=np.zeros((len(labels),self.out_dim),dtype='float32')
            for i,label in enumerate(labels):
                j=int(hashlib.md5(str(label).encode()).hexdigest(),16)%self.out_dim
                arr[i,j]=1.
            return torch.from_numpy(arr)
        if self.mode=='hash_text':
            arr=np.zeros((len(prompts),self.out_dim),dtype='float32')
            for i,text in enumerate(prompts):
                tokens=str(text).lower().replace(',',' ').replace('.',' ').replace(';',' ').split() or ['endek']
                for word in tokens:
                    j=int(hashlib.md5(word.encode('utf-8')).hexdigest(),16)%self.out_dim
                    arr[i,j]+=1.
                arr[i]/=max(np.linalg.norm(arr[i]),1e-8)
            return torch.from_numpy(arr)
        out=[]
        with torch.inference_mode():
            for start in range(0,len(prompts),batch_size):
                batch=prompts[start:start+batch_size]
                toks=self.tokenizer(batch,padding=True,truncation=True,max_length=160,return_tensors='pt')
                toks={k:v.to(self.device) for k,v in toks.items()}
                last=self.model(**toks).last_hidden_state
                mask=toks['attention_mask'].unsqueeze(-1)
                vec=(last*mask).sum(dim=1)/mask.sum(dim=1).clamp(min=1)
                out.append(F.normalize(vec,dim=1).cpu())
        return torch.cat(out) if out else torch.empty((0,self.out_dim))

# Model architecture: reproduces naming/state_dict structure of original notebook.
def model_classes():
    torch,nn,F,_=torch_import()
    from torch.nn.utils import spectral_norm
    class ConditionProjector(nn.Module):
        def __init__(self,text_dim,num_classes,class_dim=64,cond_dim=256):
            super().__init__();self.class_embed=nn.Embedding(num_classes,class_dim)
            self.net=nn.Sequential(nn.Linear(text_dim+class_dim,cond_dim),nn.LeakyReLU(.2,inplace=True),
                nn.Linear(cond_dim,cond_dim),nn.LeakyReLU(.2,inplace=True))
        def forward(self,text_embed,labels,disable_class=False):
            class_e=self.class_embed(labels)
            if disable_class:class_e=torch.zeros_like(class_e)
            return self.net(torch.cat([text_embed,class_e],dim=1))
    class Generator(nn.Module):
        def __init__(self,latent_dim=128,text_dim=384,num_classes=4,image_size=256,base_ch=32,cond_dim=256,disable_class=False):
            super().__init__();assert image_size in [64,128,256,512]
            self.image_size=image_size;self.latent_dim=latent_dim;self.disable_class=disable_class
            self.cond=ConditionProjector(text_dim,num_classes,64,cond_dim)
            num_ups=int(math.log2(image_size//4));self.start_ch=min(base_ch*2**num_ups,base_ch*16)
            self.fc=nn.Sequential(nn.Linear(latent_dim+cond_dim,self.start_ch*4*4),
                nn.BatchNorm1d(self.start_ch*4*4),nn.ReLU(True))
            blocks=[];in_ch=self.start_ch
            for i in range(num_ups):
                out_ch=max(base_ch,in_ch//2)
                if i==num_ups-1:out_ch=base_ch
                blocks.extend([nn.ConvTranspose2d(in_ch,out_ch,4,2,1,bias=False),nn.BatchNorm2d(out_ch),nn.ReLU(True)])
                in_ch=out_ch
            blocks.extend([nn.Conv2d(in_ch,3,3,1,1),nn.Tanh()])
            self.net=nn.Sequential(*blocks)
        def forward(self,z,text_embed,labels):
            cond=self.cond(text_embed,labels,self.disable_class)
            x=self.fc(torch.cat([z,cond],dim=1))
            return self.net(x.view(x.size(0),self.start_ch,4,4))
    class Discriminator(nn.Module):
        def __init__(self,text_dim=384,num_classes=4,image_size=256,base_ch=32,cond_dim=256,disable_class=False):
            super().__init__();assert image_size in [64,128,256,512]
            self.disable_class=disable_class
            self.cond=ConditionProjector(text_dim,num_classes,64,cond_dim)
            num_down=int(math.log2(image_size//4));layers=[];in_ch=3
            for i in range(num_down):
                out_ch=min(base_ch*(2**i),base_ch*16)
                layers.extend([spectral_norm(nn.Conv2d(in_ch,out_ch,4,2,1)),nn.LeakyReLU(.2,inplace=True)])
                in_ch=out_ch
            self.features=nn.Sequential(*layers);self.final_ch=in_ch
            self.adv=spectral_norm(nn.Linear(in_ch,1));self.proj=spectral_norm(nn.Linear(cond_dim,in_ch))
        def forward(self,img,text_embed,labels,return_features=False):
            feat=self.features(img).sum(dim=(2,3));cond=self.cond(text_embed,labels,self.disable_class)
            score=self.adv(feat).squeeze(1)+torch.sum(feat*self.proj(cond),dim=1)
            return (score,feat) if return_features else score
    return Generator,Discriminator



assert torch.cuda.is_available(),'CUDA required; no CPU fallback'
device=torch.device('cuda:0')
print('GPU',torch.cuda.get_device_name(0),flush=True)
p=Path('/kaggle/input')
# Kaggle unpacks uploaded ZIP datasets into files. Also accept a mounted raw ZIP.
manifests=[x for x in p.rglob('train.csv') if (x.parent/'val.csv').exists() and (x.parent/'train.npy').exists() and (x.parent/'val.npy').exists()]
if len(manifests)==1:
 data=manifests[0].parent
else:
 archives=list(p.rglob('joig_trainval.zip'))
 assert len(archives)==1,(manifests,archives)
 data=Path('/kaggle/working/data_r4');data.mkdir(exist_ok=True)
 with zipfile.ZipFile(archives[0]) as z:
  assert not any(x.startswith('test') for x in z.namelist())
  z.extractall(data)
assert not (data/'test').exists() and not (data/'test.csv').exists()
print('DATA',str(data),flush=True)
weights=data/'weights-inception-2015-12-05-6726825d.pth'
cache=Path('/kaggle/working/torch_cache/hub/checkpoints');cache.mkdir(parents=True,exist_ok=True)
if weights.exists():shutil.copy2(weights,cache/weights.name)
else:
 torch.hub.download_url_to_file('https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/weights-inception-2015-12-05-6726825d.pth',str(cache/weights.name),hash_prefix='6726825d0af5f729')
assert hashlib.sha256((cache/weights.name).read_bytes()).hexdigest()=='6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2'
torch.hub.set_dir(str(cache.parent));os.environ['TORCH_HOME']=str(cache.parent.parent)
try:
 import torch_fidelity
except ImportError:
 subprocess.check_call([sys.executable,'-m','pip','install','-q','torch-fidelity==0.3.0'])
from torchmetrics.image.fid import FrechetInceptionDistance
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
train=pd.read_csv(data/'train.csv');val=pd.read_csv(data/'val.csv')
assert len(train)==296 and len(val)==36 and set(train.md5).isdisjoint(val.md5)
for df in [train,val]:
 assert all(hashlib.md5((data/x.image).read_bytes()).hexdigest()==x.md5 for x in df.itertuples())
et=torch.from_numpy(np.load(data/'train.npy'));ev=torch.from_numpy(np.load(data/'val.npy')).to(device)
assert et.shape==(296,384) and ev.shape==(36,384)
tf=transforms.Compose([transforms.Resize((256,256)),transforms.RandomHorizontalFlip(.5),transforms.RandomApply([transforms.ColorJitter(brightness=.08,contrast=.08,saturation=.08,hue=.02)],p=.3),transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)])
vf=transforms.Compose([transforms.Resize((256,256)),transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)])
class Endek(Dataset):
 def __len__(self):return len(train)
 def __getitem__(self,i):
  r=train.iloc[i]
  with Image.open(data/r.image) as im:x=tf(im.convert('RGB'))
  return x,et[i],int(r.class_idx)
class PeriodicTranspose(nn.ConvTranspose2d):
 def forward(self,x,output_size=None):
  z=F.pad(x,(1,1,1,1),mode='circular')
  return F.conv_transpose2d(z,self.weight,self.bias,self.stride,self.padding,self.output_padding,self.groups,self.dilation)[:,:,2:-2,2:-2]
def periodicize(g):
 for i,m in enumerate(g.net):
  if isinstance(m,nn.ConvTranspose2d):
   a=PeriodicTranspose(m.in_channels,m.out_channels,m.kernel_size,m.stride,m.padding,m.output_padding,m.groups,m.bias is not None,m.dilation)
   a.load_state_dict(m.state_dict());g.net[i]=a
  elif isinstance(m,nn.Conv2d):m.padding_mode='circular'
 return g
def dcolor(x):
 b=torch.rand(x.size(0),1,1,1,device=x.device)-.5
 s=torch.rand(x.size(0),1,1,1,device=x.device)*2
 c=torch.rand(x.size(0),1,1,1,device=x.device)+.5
 x=x+b;mu=x.mean(dim=1,keepdim=True);x=(x-mu)*s+mu
 mu=x.mean(dim=(1,2,3),keepdim=True);return (x-mu)*c+mu
def identity(x):return x
def strip_loss(x,b):return F.l1_loss(x[:,:,:,:b],x[:,:,:,-b:])+F.l1_loss(x[:,:,:b,:],x[:,:,-b:,:])
def gradient_loss(x):
 # Penalize cross-boundary first derivative inconsistent with neighboring interior derivatives.
 dx=x[:,:,:,0]-x[:,:,:,-1];dy=x[:,:,0,:]-x[:,:,-1,:]
 return (dx-(x[:,:,:,1]-x[:,:,:,0])).abs().mean()+(dx-(x[:,:,:,-1]-x[:,:,:,-2])).abs().mean()+(dy-(x[:,:,1,:]-x[:,:,0,:])).abs().mean()+(dy-(x[:,:,-1,:]-x[:,:,-2,:])).abs().mean()
def init(m):
 name=type(m).__name__
 if 'Conv' in name or 'Linear' in name:
  w=getattr(m,'weight_orig',None)
  if w is None:w=getattr(m,'weight',None)
  if w is not None:nn.init.normal_(w,0.,.02)
 if 'BatchNorm' in name:
  if m.weight is not None:nn.init.normal_(m.weight,1.,.02)
  if m.bias is not None:nn.init.zeros_(m.bias)
Generator,Discriminator=model_classes()
CFG={'stage': 'A', 'name': 'control', 'mode': 'control', 'seed': 42, 'disable_class': True, 'lambda': 0, 'band': 4, 'max_epochs': 400, 'min_epochs': 200, 'patience_epochs': 80, 'validation_every': 10, 'min_delta': 0.002, 'batch_size': 4, 'training_n': 296, 'validation_n': 36, 'seed_selection': 'pooled full-feature KID, min delta 0.002', 'test_used': False}
out=Path('/kaggle/working/results');out.mkdir(exist_ok=True)
(out/'protocol.json').write_text(json.dumps(CFG,indent=2))
seed=CFG['seed'];seed_all(seed)
noise_gen=torch.Generator(device=device).manual_seed(seed+97001)
freq=train.label.value_counts()
sampler=WeightedRandomSampler(torch.DoubleTensor([1/freq[x] for x in train.label]),296,replacement=True,generator=torch.Generator().manual_seed(seed))
loader=DataLoader(Endek(),batch_size=4,sampler=sampler,drop_last=True,num_workers=0,pin_memory=True)
g=Generator(disable_class=CFG['disable_class']);d=Discriminator(disable_class=CFG['disable_class'])
g.apply(init);d.apply(init)
if CFG['mode']=='periodic':g=periodicize(g)
g=g.to(device);d=d.to(device);ema=copy.deepcopy(g).eval();ema.requires_grad_(False)
optg=torch.optim.Adam(g.parameters(),lr=2e-4,betas=(0.0,.999));optd=torch.optim.Adam(d.parameters(),lr=1e-4,betas=(0.0,.999))
aug=dcolor if CFG['mode']=='diffaugment_color' else identity
net=FrechetInceptionDistance(feature=2048,normalize=False).inception.eval().to(device)
def feats(t):
 with torch.inference_mode():return np.concatenate([net(t[i:i+8].to(device)).cpu().numpy().reshape(len(t[i:i+8]),2048).astype(np.float64) for i in range(0,len(t),8)])
real=[]
for r in val.itertuples():
 with Image.open(data/r.image) as im:real.append(((vf(im.convert('RGB'))+1)*127.5).clamp(0,255).byte())
ref=feats(torch.stack(real))
def kid(a,b):
 def k(x,y):return (x@y.T/x.shape[1]+1)**3
 aa=k(a,a);bb=k(b,b);return float((aa.sum()-np.trace(aa))/(len(a)*(len(a)-1))+(bb.sum()-np.trace(bb))/(len(b)*(len(b)-1))-2*k(a,b).mean())
# Fixed 36-row common validation noise; identical across every new arm.
zval=torch.randn(36,128,generator=torch.Generator().manual_seed(90731)).to(device)
yval=torch.tensor(val.class_idx.values,device=device,dtype=torch.long)
def validation():
 with torch.inference_mode():
  x=torch.cat([ema(zval[i:i+8],ev[i:i+8],yval[i:i+8]) for i in range(0,36,8)])
  score=kid(ref,feats(((x+1)*127.5).clamp(0,255).byte()))
  x=(x+1)/2
  gx=(x[:,:,:,0]-x[:,:,:,-1]).abs().mean((1,2));gy=(x[:,:,0,:]-x[:,:,-1,:]).abs().mean((1,2))
  ix=(x[:,:,:,1:]-x[:,:,:,:-1]).abs().mean((1,2,3));iy=(x[:,:,1:,:]-x[:,:,:-1,:]).abs().mean((1,2,3))
  return dict(KID_full_U=score,raw_gap=float(((gx+gy)/2).mean()),normalized_gap=float(((gx+gy)/(ix+iy+1e-8)).mean()),channel_variance=float(x.var(dim=(2,3),unbiased=False).mean()))
best=float('inf');best_epoch=0;step=0;logs=[];vals=[];started=time.time()
for epoch in range(1,401):
 g.train();d.train();losses=[]
 for realx,e,y in loader:
  realx=realx.to(device,non_blocking=True);e=e.to(device);y=y.to(device)
  d.requires_grad_(True);optd.zero_grad(set_to_none=True)
  fake=g(torch.randn(4,128,device=device,generator=noise_gen),e,y).detach()
  ld=F.relu(1-d(aug(realx),e,y)).mean()+F.relu(1+d(aug(fake),e,y)).mean()
  ld.backward();optd.step()
  if step%16==0:
   optd.zero_grad(set_to_none=True);xr=realx.detach().requires_grad_(True)
   grad=torch.autograd.grad(d(aug(xr),e,y).sum(),xr,create_graph=True)[0]
   (40*grad.square().reshape(4,-1).sum(1).mean()).backward();optd.step()
  d.requires_grad_(False);optg.zero_grad(set_to_none=True)
  fg=g(torch.randn(4,128,device=device,generator=noise_gen),e,y);score,ff=d(aug(fg),e,y,True)
  with torch.no_grad():_,fr=d(aug(realx),e,y,True)
  seam=gradient_loss(fg) if CFG['mode']=='wrapped_gradient' else strip_loss(fg,CFG['band'])
  lg=-score.mean()+5*F.l1_loss(ff.mean(0),fr.mean(0))+CFG['lambda']*seam
  lg.backward();optg.step()
  with torch.no_grad():
   for a,b in zip(ema.parameters(),g.parameters()):a.lerp_(b,.001)
   for a,b in zip(ema.buffers(),g.buffers()):
    if a.is_floating_point():a.lerp_(b,.001)
    else:a.copy_(b)
  assert torch.isfinite(lg) and torch.isfinite(ld)
  losses.append((float(lg.detach()),float(ld.detach()),float(seam.detach())));step+=1
 m=np.mean(losses,axis=0)
 logs.append(dict(epoch=epoch,step=step,loss_G=m[0],loss_D=m[1],seam=m[2],seconds=time.time()-started))
 pd.DataFrame(logs).to_csv(out/'training_log.csv',index=False)
 if epoch==1 or epoch%10==0:print('EPOCH',epoch,'step',step,'loss',m.tolist(),flush=True)
 if epoch>=200 and epoch%10==0:
  v=validation();assert np.isfinite(v['KID_full_U'])
  vals.append(dict(epoch=epoch,**v));pd.DataFrame(vals).to_csv(out/'validation_log.csv',index=False)
  if v['KID_full_U']<best-.002:
   best=v['KID_full_U'];best_epoch=epoch
   torch.save(dict(G_ema=ema.state_dict(),epoch=epoch,config=CFG,metrics=v),out/'best_validation.pth')
  print('VALIDATION',epoch,v,'best',best_epoch,flush=True)
  if epoch-best_epoch>=80:break
assert best_epoch>=200
selected=torch.load(out/'best_validation.pth',map_location=device,weights_only=False)
result=dict(status='COMPLETE_VALIDATION_ONLY',config=CFG,best_epoch=best_epoch,last_epoch=epoch,steps=step,metrics=selected['metrics'],G_params=sum(p.numel() for p in g.parameters()),seconds=time.time()-started,gpu=torch.cuda.get_device_name(0),test_used=False)
(out/'TRAINING_COMPLETE.json').write_text(json.dumps(result,indent=2))
print('COMPLETE',result,flush=True)
