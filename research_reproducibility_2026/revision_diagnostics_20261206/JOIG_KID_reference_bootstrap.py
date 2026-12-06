import os
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
root=Path(os.environ['ENDEKGAN_ROOT'])
out=Path(os.environ['JOIG_OUTPUT'])
cache=root/'JOIG_CLEAN_HOLDOUT_20261122'/'features_v5'
v=root/'EndekGAN_IEEE_V5_OUTPUT'
test=pd.read_csv(v/'fixed_split'/'test_split.csv')
real=np.load(cache/'V5_test37.npy')
classes=['flora','fauna','dekoratif','geometris']
tags=['cat','hash_text','transformer_text','transformer_text_noclass','transformer_text_seam','transformer_text_seam_noclass','DFGAN_MiniLM']
seeds=[42,123,2025]
B=2000
rng=np.random.default_rng(20261206)
def gram(a,b):return (a@b.T/a.shape[1]+1)**3
def offmean(k):return (k.sum()-np.trace(k))/(len(k)*(len(k)-1))
def mani_radii(a,k=3):
 m=cdist(a,a,'sqeuclidean');np.fill_diagonal(m,np.inf)
 return np.partition(m,k-1,axis=1)[:,k-1]
ar=mani_radii(real)
bootstrap={}
for c in classes:
 ix=np.flatnonzero(test.label==c)
 a=real[ix];n=len(a)
 assert n>=5
 ids=rng.integers(0,n,size=(B,n))
 k=gram(a,a)
 matrices=k[ids[:,:,None],ids[:,None,:]]
 boot_a=(matrices.sum(axis=(1,2))-np.trace(matrices,axis1=1,axis2=2))/(n*(n-1))
 bootstrap[c]=(a,ids,boot_a,offmean(k))
runs=[]; draws={}; points={}
for tag in tags:
 for seed in seeds:
  fake=np.load(cache/f'{tag}_{seed}.npy')
  if tag=='DFGAN_MiniLM':
   labels=np.repeat(classes,128)
  else:
   idx=pd.read_csv(v/'FULL_runs_CPU_bs4'/f'{tag}_{seed}'/'generated'/'generated_eval_index.csv')
   labels=idx.label.to_numpy()
  assert fake.shape==(512,2048)
  per=[];samples=[]
  for c in classes:
   a,ids,boot_a,aa=bootstrap[c]
   b=fake[labels==c]
   assert len(b)==128
   bb=offmean(gram(b,b))
   xy=gram(a,b).mean(axis=1)
   per.append(aa+bb-2*xy.mean())
   samples.append(boot_a+bb-2*xy[ids].mean(axis=1))
  point=float(np.mean(per));draw=np.mean(samples,axis=0)
  draws[(tag,seed)]=draw;points[(tag,seed)]=point
  dist=cdist(real,fake,'sqeuclidean')
  fr=mani_radii(fake)
  prec=float((dist<=ar[:,None]).any(axis=0).mean())
  rec=float((dist<=fr[None,:]).any(axis=1).mean())
  runs.append(dict(model=tag,seed=seed,KID_full_U=point,KID_reference_boot_CI_low=np.quantile(draw-draw.mean()+point,.025),KID_reference_boot_CI_high=np.quantile(draw-draw.mean()+point,.975),precision_k3_pooled=prec,recall_k3_pooled=rec))
  print(tag,seed,round(point,5),round(prec,4),round(rec,4),flush=True)
pd.DataFrame(runs).to_csv(out/'KID_PR_runs.csv',index=False)
summary=[]
for tag in tags:
 dr=np.mean([draws[tag,s] for s in seeds],axis=0); dr=dr-dr.mean()+np.mean([points[tag,s] for s in seeds])
 z=[r for r in runs if r['model']==tag]
 summary.append(dict(model=tag,KID_full_U=np.mean([points[tag,s] for s in seeds]),KID_reference_boot_CI_low=np.quantile(dr,.025),KID_reference_boot_CI_high=np.quantile(dr,.975),precision_k3_pooled=np.mean([r['precision_k3_pooled'] for r in z]),recall_k3_pooled=np.mean([r['recall_k3_pooled'] for r in z])))
pd.DataFrame(summary).to_csv(out/'KID_PR_summary.csv',index=False)
pairs=[]
for ctrl,reg in [('transformer_text','transformer_text_seam'),('transformer_text_noclass','transformer_text_seam_noclass')]:
 delta=np.mean([draws[reg,s]-draws[ctrl,s] for s in seeds],axis=0)
 ds=[points[reg,s]-points[ctrl,s] for s in seeds]
 pairs.append(dict(control=ctrl,regularized=reg,delta_KID=np.mean(ds),reference_boot_CI_low=np.quantile(delta,.025),reference_boot_CI_high=np.quantile(delta,.975),delta_seed42=ds[0],delta_seed123=ds[1],delta_seed2025=ds[2]))
pd.DataFrame(pairs).to_csv(out/'KID_paired.csv',index=False)
print(pd.DataFrame(summary).to_string(index=False),flush=True)
print(pd.DataFrame(pairs).to_string(index=False),flush=True)
print('DONE',flush=True)
