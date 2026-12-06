from pathlib import Path
import os
import pandas as pd,numpy as np
from PIL import Image
root=Path(os.environ['ENDEKGAN_ROOT'])
out=Path(os.environ['JOIG_OUTPUT']);out.mkdir(exist_ok=True)
os.environ['TORCH_HOME']=str(root/'JOIG_CLEAN_HOLDOUT_20261122'/'model_cache')
import torch,lpips
dev='cuda' if torch.cuda.is_available() else 'cpu'
print('DEVICE',dev,flush=True)
net=lpips.LPIPS(net='alex').to(dev).eval()
v=root/'EndekGAN_IEEE_V5_OUTPUT'/'FULL_runs_CPU_bs4'
ext=root/'EndekGAN_V6_EXTERNAL_BASELINES'
test=pd.read_csv(ext/'private_v5_fixed_data'/'test_aligned.csv')
def load(p):
 with Image.open(p) as im: a=np.array(im.convert('RGB').resize((256,256)),dtype=np.uint8).copy()
 return torch.from_numpy(a).permute(2,0,1).float()/127.5-1
rows=[]
for seed in [42,123,2025]:
 rr=[]
 for cls,g in test.groupby('class_idx',sort=True):
  g=g.reset_index(drop=True)
  for j in range(128):
   p=ext/'external_generated_test'/f'DFGAN_MiniLM_seed_{seed}'/str(cls)/f'{j:04d}.png'
   assert p.exists(),p
   rr.append(dict(label=g.iloc[j%len(g)].label,prompt=g.iloc[j%len(g)].prompt,generated_path=str(p)))
 df=pd.DataFrame(rr)
 rng=np.random.default_rng(12456)
 for c,sub in df.groupby('label'):
  groups=[g for _,g in sub.groupby('prompt') if len(g)>=2]
  assert groups
  a=[];b=[]
  for _ in range(30):
   g=groups[int(rng.integers(len(groups)))];i,j=rng.choice(len(g),2,replace=False)
   a.append(load(g.iloc[i].generated_path));b.append(load(g.iloc[j].generated_path))
  vals=[]
  with torch.inference_mode():
   for k in range(0,30,6): vals.extend(net(torch.stack(a[k:k+6]).to(dev),torch.stack(b[k:k+6]).to(dev)).flatten().cpu().tolist())
  rows.append(dict(seed=seed,label=c,lpips_mean=np.mean(vals),lpips_sd=np.std(vals,ddof=1),n_pairs=len(vals)))
 print(seed,rows[-4:],flush=True)
pd.DataFrame(rows).to_csv(out/'external_lpips.csv',index=False)
s=pd.DataFrame(rows).groupby('seed').lpips_mean.mean()
print('MACRO',s.to_dict(),s.mean(),s.std(ddof=1),flush=True)
