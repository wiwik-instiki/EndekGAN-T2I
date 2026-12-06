from pathlib import Path
import os,sys,json,math,hashlib,random
import numpy as np,pandas as pd
from PIL import Image
from dataclasses import dataclass,asdict
root=Path(os.environ['ENDEKGAN_ROOT'])
out=Path(os.environ['JOIG_OUTPUT']);out.mkdir(exist_ok=True)
os.environ['HF_HOME']=os.environ.get('HF_HOME', str(root/'model_cache'/'huggingface'))
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['TORCH_HOME']=str(root/'JOIG_CLEAN_HOLDOUT_20261122'/'model_cache')
import torch
from torchvision import transforms
from torchmetrics.image.fid import FrechetInceptionDistance
torch.set_num_threads(4)
dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
TRANSFORMER_NAME='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
n=json.load(open(root/'EndekGAN_T2I_IEEE_FULL_CPU_EarlyStopping_V5.ipynb',encoding='utf-8'))
s='\n'.join(''.join(c.get('source',[])) for c in n['cells'] if c['cell_type']=='code')
exec(s[s.index('def torch_import():'):s.index('def seam_loss(')])
Generator,Discriminator=model_classes()
v=root/'EndekGAN_IEEE_V5_OUTPUT'
val=pd.read_csv(v/'fixed_split'/'val_split.csv')
clean=pd.read_csv(root/'JOIG_CLEAN_HOLDOUT_20261122'/'validation_36_exclude_source_neighbor.csv')
keep=np.flatnonzero(val.md5.isin(clean.md5))
assert len(val)==37 and len(keep)==36 and set(val.iloc[keep].md5)==set(clean.md5)
val=val.iloc[keep].reset_index(drop=True)
print('VALIDATION ONLY',len(val),'device',dev,flush=True)
net=FrechetInceptionDistance(feature=2048,normalize=False).inception.eval().to(dev)
def feat(t):
 with torch.inference_mode():return net(t.to(dev)).cpu().numpy().reshape(len(t),2048).astype(np.float64)
def u8(path):
 with Image.open(path) as im:return torch.from_numpy(np.array(im.convert('RGB').resize((256,256),Image.Resampling.BILINEAR),dtype=np.uint8).copy()).permute(2,0,1)
def features(a):return np.concatenate([feat(a[i:i+8]) for i in range(0,len(a),8)])
def kid(a,b):
 def k(x,y):return (x@y.T/x.shape[1]+1)**3
 aa=k(a,a);bb=k(b,b);return float((aa.sum()-np.trace(aa))/(len(a)*(len(a)-1))+(bb.sum()-np.trace(bb))/(len(b)*(len(b)-1))-2*k(a,b).mean())
# replicate internal validation preprocessing, including original float->uint8 conversion.
tf=transforms.Compose([transforms.Resize((256,256)),transforms.ToTensor(),transforms.Normalize([.5]*3,[.5]*3)])
real=[]
for p in val.image_path:
 with Image.open(p) as im:real.append(((tf(im.convert('RGB'))+1)*127.5).clamp(0,255).to(torch.uint8))
real=features(torch.stack(real))
y=torch.as_tensor(val.class_idx.values,dtype=torch.long,device=dev)
z=torch.randn((37,128),generator=torch.Generator(device='cpu').manual_seed(90731))[keep].to(dev)
allrows=[]; selections=[]
def flush():
 pd.DataFrame(allrows).to_csv(out/'clean_val_candidates.csv',index=False)
 pd.DataFrame(selections).to_csv(out/'clean_val_selected.csv',index=False)
for mode in ['cat','hash_text','transformer_text']:
 enc=Encoder(mode,dev,TRANSFORMER_NAME)
 e=enc.encode(val.prompt.astype(str).tolist(),val.label.astype(str).tolist()).to(dev)
 del enc
 torch.cuda.empty_cache()
 for rd in sorted((v/'FULL_runs_CPU_bs4').iterdir()):
  if not rd.is_dir():continue
  cfg=json.load(open(rd/'run_config.json'))
  if cfg['encoder']!=mode:continue
  model=Generator(latent_dim=cfg['latent_dim'],image_size=cfg['image_size'],base_ch=cfg['base_ch'],disable_class=cfg['disable_class']).eval().to(dev)
  rr=[]
  for p in sorted((rd/'checkpoints').glob('*.pth')):
   # trusted local author-owned checkpoints only; retain candidate scope after original min epoch.
   if 'epoch_' in p.name and int(p.name.split('epoch_')[1].split('_')[0])<cfg['early_stop_min_epoch']:continue
   ck=torch.load(p,map_location='cpu',weights_only=False)
   epoch=int(ck['epoch'])
   assert epoch>=cfg['early_stop_min_epoch']
   model.load_state_dict(ck['G_ema'],strict=True);del ck
   fs=[]
   with torch.inference_mode():
    for st in range(0,36,8):
     t=((model(z[st:st+8],e[st:st+8],y[st:st+8])+1)*127.5).clamp(0,255).to(torch.uint8)
     fs.append(feat(t))
   score=kid(real,np.concatenate(fs))
   row=dict(run=rd.name,checkpoint=p.name,epoch=epoch,KID_full_U=score,historical_best='best_val_KID' in p.name,n=36)
   rr.append(row);allrows.append(row)
  assert len(rr)>=2 and sum(r['historical_best'] for r in rr)==1
  old=next(r for r in rr if r['historical_best'])
  best=min(rr,key=lambda r:(r['KID_full_U'],r['epoch'],not r['historical_best']))
  selections.append(dict(run=rd.name,historical_epoch=old['epoch'],historical_clean_KID=old['KID_full_U'],selected_epoch=best['epoch'],selected_clean_KID=best['KID_full_U'],selected_checkpoint=best['checkpoint'],candidate_count=len(rr),changed=old['epoch']!=best['epoch']))
  flush();print('SELECT',selections[-1],flush=True)
  del model
assert len(selections)==18
# External independently adapted DF-GAN: original selected and final resume candidates only.
ext=root/'EndekGAN_V6_EXTERNAL_BASELINES'
sys.path.insert(0,str(ext/'external_sources'/'DF-GAN'/'code'))
from models.GAN import NetG
av=pd.read_csv(ext/'private_v5_fixed_data'/'val_aligned.csv')
idx=np.flatnonzero(av.md5.isin(clean.md5));assert len(idx)==36
x=torch.stack([u8(ext/'private_v5_fixed_data'/'val'/str(av.iloc[j].file)) for j in idx])
a=features(x)
em=torch.from_numpy(np.load(ext/'embeddings'/'val_MiniLM384.npy')[idx]).to(dev)
zz=torch.randn((37,100),generator=torch.Generator().manual_seed(987654))[idx].to(dev)
for seed in [42,123,2025]:
 rd=ext/'training_dfgan_minilm_adapted'/('seed_2025_recovery' if seed==2025 else f'seed_{seed}')
 rec=json.load(open(rd/'TRAINING_COMPLETE.json'));rr=[]
 model=NetG(32,100,384,256,3).eval().to(dev)
 for name,epoch in [('best_validation_kid.pth',rec['best_epoch']),('last_resume.pth',rec['last_epoch'])]:
  p=rd/name;ck=torch.load(p,map_location='cpu',weights_only=False)
  model.load_state_dict(ck['G'],strict=True);del ck
  fs=[]
  with torch.inference_mode():
   for st in range(0,36,8):fs.append(feat(((model(zz[st:st+8],em[st:st+8])+1)*127.5).clamp(0,255).to(torch.uint8)))
  row=dict(run=f'DFGAN_MiniLM_seed_{seed}',checkpoint=name,epoch=epoch,KID_full_U=kid(a,np.concatenate(fs)),historical_best=name.startswith('best'),n=36)
  rr.append(row);allrows.append(row)
 old=rr[0];best=min(rr,key=lambda r:r['KID_full_U'])
 selections.append(dict(run=old['run'],historical_epoch=old['epoch'],historical_clean_KID=old['KID_full_U'],selected_epoch=best['epoch'],selected_clean_KID=best['KID_full_U'],selected_checkpoint=best['checkpoint'],candidate_count=len(rr),changed=old['epoch']!=best['epoch']))
 flush();print('SELECT',selections[-1],flush=True)
 del model
assert len(selections)==21
print('DONE',len(allrows),len(selections),flush=True)
