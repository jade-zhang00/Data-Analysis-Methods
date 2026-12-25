"""Experiment 3: long-tail image classification. Run locally in VS Code on Apple Silicon Mac."""
import os, zipfile, random, copy, json, csv
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

SEED = 42
BATCH_SIZE = 32
NUM_WORKERS = 0  # Reliable default for macOS + VS Code; raise after successful first run.
EPOCHS = {'v1_frozen': 12, 'v2_finetune': 15, 'v3_balanced': 18}
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
if torch.cuda.is_available():
    device = torch.device('cuda')
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')
print('Device:', device)
if device.type == 'cpu':
    print('Tip: On Apple Silicon, check the Python environment and PyTorch MPS support.')

# Extract PNGs only, safely ignoring __MACOSX and AppleDouble files.
for folder in ('train', 'test'):
    dst = ROOT / folder
    if not dst.exists() or len(list(dst.glob('*.png'))) != 378:
        dst.mkdir(exist_ok=True)
        with zipfile.ZipFile(ROOT / f'{folder}.zip') as z:
            pngs = [p for p in z.namelist() if p.startswith(folder + '/') and p.lower().endswith('.png') and '/._' not in p]
            for p in pngs:
                with z.open(p) as src, open(dst / Path(p).name, 'wb') as target:
                    target.write(src.read())
    assert len(list(dst.glob('*.png'))) == 378, f'{folder} should have 378 PNGs'

train_df = pd.read_csv(ROOT / 'train.csv', dtype={'image_id': str})
test_df = pd.read_csv(ROOT / 'sample_submission.csv', dtype={'image_id': str})
classes = pd.read_csv(ROOT / 'classes.csv')
assert len(train_df) == len(test_df) == 378
assert set(train_df.label) == set(range(10))
for folder, df in [('train', train_df), ('test', test_df)]:
    missing = [i for i in df.image_id if not (ROOT / folder / f'{i}.png').is_file()]
    if missing: raise FileNotFoundError(f'{folder} missing {len(missing)} images, examples: {missing[:3]}')
print('Class counts:', train_df.label.value_counts().sort_index().to_dict())

idx_train, idx_val = train_test_split(np.arange(len(train_df)), test_size=0.2,
                                       stratify=train_df.label.values, random_state=SEED)
pd.DataFrame({'image_id':train_df.iloc[idx_val].image_id.values,
              'label':train_df.iloc[idx_val].label.values}).to_csv(OUT / 'validation_split.csv', index=False)

mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]
# 32px images are resized to 96px to save GPU time and memory.
base_tf = transforms.Compose([transforms.Resize((96, 96)), transforms.ToTensor(), transforms.Normalize(mean, std)])
aug_tf = transforms.Compose([
    transforms.Resize((104, 104)), transforms.RandomCrop(96, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12),
    transforms.ToTensor(), transforms.Normalize(mean, std)
])

class Images(Dataset):
    def __init__(self, frame, folder, tf): self.frame=frame.reset_index(drop=True); self.folder=folder; self.tf=tf
    def __len__(self): return len(self.frame)
    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(ROOT / self.folder / (row.image_id + '.png')) as img:
            x=self.tf(img.convert('RGB'))
        y = int(row.label) if 'label' in self.frame else -1
        return x,y

val_loader = DataLoader(Images(train_df.iloc[idx_val], 'train', base_tf),batch_size=BATCH_SIZE,num_workers=NUM_WORKERS)
test_loader = DataLoader(Images(test_df, 'test', base_tf),batch_size=BATCH_SIZE,num_workers=NUM_WORKERS)
counts = np.bincount(train_df.iloc[idx_train].label.values, minlength=10)

def make_loader(balanced):
    ds = Images(train_df.iloc[idx_train], 'train', aug_tf if balanced else base_tf)
    if balanced:
        # Mild inverse-square-root weighting avoids excessively repeating the rarest examples.
        sample_w = 1.0/np.sqrt(counts[train_df.iloc[idx_train].label.values])
        sampler = WeightedRandomSampler(torch.as_tensor(sample_w,dtype=torch.double),len(ds),replacement=True)
        return DataLoader(ds,batch_size=BATCH_SIZE,sampler=sampler,num_workers=NUM_WORKERS)
    return DataLoader(ds,batch_size=BATCH_SIZE,shuffle=True,num_workers=NUM_WORKERS)

def new_model():
    # Initial run downloads ImageNet pretrained weights; internet required.
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model.to(device)

@torch.no_grad()
def predict(model,loader):
    model.eval(); true=[]; pred=[]
    for x,y in loader:
        logits=model(x.to(device))
        true.extend(y.numpy().tolist()); pred.extend(logits.argmax(1).cpu().tolist())
    return np.array(true),np.array(pred)

records=[]; best_global_score=-1; best_version=None
configs = [
    ('v1_frozen', False, False, 1e-3),
    ('v2_finetune', True, False, 1e-4),
    ('v3_balanced', True, True, 1e-4),
]
for name,unfreeze,balanced,lr in configs:
    print('\nStarting',name, 'epochs', EPOCHS[name])
    # Each version starts from the SAME pretrained network, so comparisons are fair.
    torch.manual_seed(SEED)
    model=new_model()
    for p in model.parameters(): p.requires_grad=unfreeze
    for p in model.fc.parameters(): p.requires_grad=True
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=1e-3)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=EPOCHS[name])
    loss_fn=nn.CrossEntropyLoss()
    loader=make_loader(balanced)
    best_score=-1; best_state=None; best_epoch=0
    for ep in range(1,EPOCHS[name]+1):
        model.train(); total=0; n=0
        for x,y in loader:
            x=x.to(device); y=y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss=loss_fn(model(x),y); loss.backward(); optimizer.step()
            total+=loss.item()*len(y); n+=len(y)
        scheduler.step()
        yt,yp=predict(model,val_loader)
        f1=f1_score(yt,yp,average='macro',labels=list(range(10)),zero_division=0)
        acc=accuracy_score(yt,yp)
        print(f'{name} epoch={ep:02d} loss={total/n:.4f} val_macro_f1={f1:.4f} val_acc={acc:.4f}')
        records.append({'version':name,'epoch':ep,'train_loss':round(total/n,5),'val_macro_f1':round(f1,5),'val_acc':round(acc,5)})
        if f1>best_score:
            best_score=f1;best_epoch=ep;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    torch.save({'state_dict':best_state,'version':name,'best_epoch':best_epoch,'val_macro_f1':best_score},OUT/f'{name}.pth')
    yt,yp=predict(model,val_loader)
    report=classification_report(yt,yp,labels=list(range(10)),target_names=classes.sort_values('label')['class'].tolist(),zero_division=0)
    (OUT/f'{name}_classification_report.txt').write_text(report,encoding='utf8')
    pd.DataFrame(confusion_matrix(yt,yp,labels=list(range(10)))).to_csv(OUT/f'{name}_confusion_matrix.csv',index=False)
    if best_score>best_global_score:
        best_global_score=best_score;best_version=name
    print(f'BEST {name} epoch={best_epoch} macroF1={best_score:.4f}')

pd.DataFrame(records).to_csv(OUT/'training_history.csv',index=False)
summary=[]
for name in EPOCHS:
    sub=pd.DataFrame(records).query('version == @name')
    r=sub.loc[sub.val_macro_f1.idxmax()]
    summary.append({'version':name,'best_epoch':int(r.epoch),'val_macro_f1':float(r.val_macro_f1),'val_acc':float(r.val_acc)})
pd.DataFrame(summary).to_csv(OUT/'version_comparison.csv',index=False)

# Use only validation data for selection. Test labels are not known.
chosen=new_model()
checkpoint=torch.load(OUT/f'{best_version}.pth',map_location=device,weights_only=False)
chosen.load_state_dict(checkpoint['state_dict'])
_, predictions=predict(chosen,test_loader)
submission=test_df[['image_id']].copy();submission['label']=predictions.astype(int)
assert len(submission)==378 and submission.image_id.equals(test_df.image_id) and submission.label.between(0,9).all()
submission.to_csv(ROOT/'submission.csv',index=False)

hist=pd.DataFrame(records)
plt.figure(figsize=(8,5))
for name in EPOCHS:
    subset=hist[hist.version==name]
    plt.plot(subset.epoch,subset.val_macro_f1,marker='o',label=name)
plt.xlabel('Epoch');plt.ylabel('Validation Macro-F1');plt.title('Long-tail classification: model comparison')
plt.legend();plt.grid(alpha=.3);plt.tight_layout();plt.savefig(OUT/'comparison.png',dpi=180);plt.close()
(OUT/'selected_model.txt').write_text(f'Chosen version: {best_version}\nValidation Macro-F1: {best_global_score:.5f}\nThis is NOT the hidden test score.\n',encoding='utf8')
print('\nDONE. Selected:',best_version,'validation macro F1=',round(best_global_score,4))
print('Submission:',ROOT/'submission.csv')
print('Comparison:',OUT/'version_comparison.csv')
