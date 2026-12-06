from pathlib import Path
import os
import numpy as np,pandas as pd
from PIL import Image
root=Path(os.environ['ENDEKGAN_ROOT'])
out=Path(os.environ['JOIG_OUTPUT'])
cache=root/'JOIG_CLEAN_HOLDOUT_20261122'
os.environ['TORCH_HOME']=str(cache/'model_cache')
import torch
from torchmetrics.image.fid import FrechetInceptionDistance
torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
assert torch.cuda.is_available()
net=FrechetInceptionDistance(feature=2048,normalize=False).inception.eval().cuda()
print('CUDA feature evaluation ready',flush=True)
v=root/'EndekGAN_IEEE_V5_OUTPUT'
test=pd.read_csv(v/'fixed_split'/'test_split.csv')
real=np.load(cache/'features_v5'/'V5_test37.npy')
classes=['flora','fauna','dekoratif','geometris']
def read(path):
 with Image.open(path) as im: return np.array(im.convert('RGB').resize((256,256)))
def blend(x):
 z=x.astype(np.float32)
 # Fixed, predeclared four-pixel taper: both outermost pixels become their mean.
 for j in range(4):
  w=(4-j)/8
  a=z[:,j,:].copy();b=z[:,-1-j,:].copy()
  z[:,j,:]=(1-w)*a+w*b;z[:,-1-j,:]=(1-w)*b+w*a
 for j in range(4):
  w=(4-j)/8
  a=z[j,:,:].copy();b=z[-1-j,:,:].copy()
  z[j,:,:]=(1-w)*a+w*b;z[-1-j,:,:]=(1-w)*b+w*a
 return np.clip(np.rint(z),0,255).astype(np.uint8)
def metric(x):
 x=x.astype(np.float64)/255
 e=(np.abs(x[:,0]-x[:,-1]).mean()+np.abs(x[0]-x[-1]).mean())/2
 i=(np.abs(np.diff(x,axis=0)).mean()+np.abs(np.diff(x,axis=1)).mean())/2
 return e,e/i if i>1e-8 else np.nan,x.std(axis=(0,1)).mean(),x.var(axis=(0,1)).mean()
def feature(arr):
 t=torch.from_numpy(np.stack(arr)).permute(0,3,1,2).contiguous().cuda()
 with torch.inference_mode(): f=net(t).cpu().numpy().reshape(len(arr),2048)
 return f.astype(np.float64)
def kid(a,b):
 k=lambda x,y:(x@y.T/x.shape[1]+1)**3
 aa=k(a,a);bb=k(b,b)
 return (aa.sum()-np.trace(aa))/(len(a)*(len(a)-1))+(bb.sum()-np.trace(bb))/(len(b)*(len(b)-1))-2*k(a,b).mean()
def fid(a,b):
 x=a-a.mean(0);y=b-b.mean(0)
 v=np.square(a.mean(0)-b.mean(0)).sum()+np.square(x).sum()/(len(a)-1)+np.square(y).sum()/(len(b)-1)
 return max(0.,float(v-2*np.linalg.svd(x@y.T,compute_uv=False).sum()/np.sqrt((len(a)-1)*(len(b)-1))))
rows=[]
for tag in ['transformer_text','transformer_text_noclass']:
 for seed in [42,123,2025]:
  idx=pd.read_csv(v/'FULL_runs_CPU_bs4'/f'{tag}_{seed}'/'generated'/'generated_eval_index.csv')
  raw=np.load(cache/'features_v5'/f'{tag}_{seed}.npy')
  assert len(idx)==512 and raw.shape==(512,2048)
  # Cross-device sanity test against archived raw features. Relative RMS error must be < 0.002.
  raw8=feature([read(p) for p in idx.generated_path.iloc[:8]])
  err=float(np.sqrt(np.mean((raw8-raw[:8])**2))/max(np.sqrt(np.mean(raw[:8]**2)),1e-12))
  assert err<.002,('feature mismatch',tag,seed,err)
  fs=[];mm=[]
  for n in range(0,512,16):
   x=[read(p) for p in idx.generated_path.iloc[n:n+16]]
   y=[blend(a) for a in x]
   mm.extend([(*metric(b),np.abs(a.astype(np.float32)-b.astype(np.float32)).mean()/255) for a,b in zip(x,y)])
   fs.append(feature(y))
  f=np.concatenate(fs)
  scores=[]
  for c in classes:
   a=real[np.flatnonzero(test.label==c)]
   b=f[np.flatnonzero(idx.label==c)]
   assert len(b)==128
   scores.append((fid(a,b),kid(a,b)))
  e,norm,contrast,var,dist=np.nanmean(mm,axis=0)
  F,K=np.mean(scores,axis=0)
  rows.append(dict(model=tag,seed=seed,n=512,FID=F,KID_full_U=K,raw_gap=e,normalized_gap=norm,contrast=contrast,variance=var,pixel_MAE_from_input=dist,feature_check_relative_RMS=err))
  pd.DataFrame(rows).to_csv(out/'blend_runs.csv',index=False)
  print(rows[-1],flush=True)
s=pd.DataFrame(rows).groupby('model').mean(numeric_only=True)
s.to_csv(out/'blend_summary.csv')
print(s.to_string(),flush=True)
print('DONE',flush=True)
