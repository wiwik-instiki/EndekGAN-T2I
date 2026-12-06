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
