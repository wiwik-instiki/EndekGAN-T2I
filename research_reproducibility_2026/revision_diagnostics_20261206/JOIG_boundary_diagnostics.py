import os
from pathlib import Path
import csv, numpy as np
from PIL import Image
from collections import defaultdict
root=Path(os.environ['ENDEKGAN_ROOT'])
out=Path(os.environ['JOIG_OUTPUT'])
out.mkdir(exist_ok=True)
v=root/'EndekGAN_IEEE_V5_OUTPUT'
groups=[]
for p in sorted((v/'FULL_runs_CPU_bs4').iterdir()):
 if p.is_dir(): groups.append((p.name,sorted((p/'generated').rglob('*.png'))))
for p in sorted((root/'EndekGAN_V6_EXTERNAL_BASELINES'/'external_generated_test').iterdir()):
 if p.is_dir(): groups.append((p.name,sorted(p.rglob('*.png'))))
with (v/'fixed_split'/'test_split.csv').open(encoding='utf-8-sig',newline='') as f: real=[Path(r['image_path']) for r in csv.DictReader(f)]
groups.append(('real_test',real))
fields=['group','path','class','edge_sum','interior_sum','ratio','rgb_channel_std','rgb_channel_variance','mean_rgb']
rows=[]
for name,paths in groups:
 assert len(paths)==(37 if name=='real_test' else 512),(name,len(paths))
 for p in paths:
  with Image.open(p) as im:
   x=np.asarray(im.convert('RGB').resize((256,256),Image.Resampling.BILINEAR),dtype=np.float32)/255
  h=np.abs(x[:,0]-x[:,-1]).mean(); w=np.abs(x[0]-x[-1]).mean()
  ih=np.abs(np.diff(x,axis=1)).mean(); iw=np.abs(np.diff(x,axis=0)).mean()
  interior=float(ih+iw); edge=float(h+w)
  rows.append([name,str(p),p.parent.name,edge,interior,edge/interior if interior>1e-8 else float('nan'),float(x.std(axis=(0,1)).mean()),float(x.var(axis=(0,1)).mean()),float(x.mean())])
 print(name,len(paths),flush=True)
with (out/'JOIG_boundary_diagnostics_per_image.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.writer(f); w.writerow(fields); w.writerows(rows)
summ=[]
for name,_ in groups:
 a=np.array([r[3:] for r in rows if r[0]==name],dtype=float)
 summ.append([name,len(a),*np.nanmean(a,axis=0),int(np.isnan(a[:,2]).sum())])
with (out/'JOIG_boundary_diagnostics_per_run.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.writer(f); w.writerow(['group','n',*fields[3:],'undefined_ratio_count']); w.writerows(summ)
models=defaultdict(list)
for r in summ:
 name=r[0].rsplit('_',1)[0] if r[0]!='real_test' else 'real_test'
 models[name].append(r[2:8])
with (out/'JOIG_boundary_diagnostics_summary.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.writer(f); w.writerow(['model','runs',*fields[3:]]);
 for name,values in models.items():
  a=np.array(values); w.writerow([name,len(a),*a.mean(axis=0)]);print(name,np.round(a.mean(axis=0),5),flush=True)
print('DONE',len(rows),flush=True)
