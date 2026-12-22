import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

CLASSES = ["soil", "bedrock", "sand", "big rock"]
IGNORE = 255

def prepare_row(row):
    image = np.asarray(row["image"].convert("RGB"))
    label = np.asarray(row["label_mask"])
    if label.ndim == 3: label = label[..., 0]
    label = label.astype(np.int64)
    for key in ("rover_mask", "range_mask"):
        if row.get(key) is not None:
            mask = np.asarray(row[key])
            if mask.ndim == 3: mask = mask[..., 0]
            label[mask > 0] = IGNORE
    return image, label

class MarsDataset(Dataset):
    def __init__(self, hf_dataset, indices, size=256, augment=False):
        self.ds, self.indices, self.size, self.augment = hf_dataset, list(indices), size, augment
    def __len__(self): return len(self.indices)
    def __getitem__(self, i):
        image, mask = prepare_row(self.ds[self.indices[i]])
        im = Image.fromarray(image).resize((self.size,self.size), Image.Resampling.BILINEAR)
        ma = Image.fromarray(mask.astype("uint8")).resize((self.size,self.size), Image.Resampling.NEAREST)
        x = np.asarray(im).astype("float32") / 255.0
        y = np.asarray(ma).astype("int64")
        if self.augment and np.random.rand() < .5:
            x, y = x[:, ::-1].copy(), y[:, ::-1].copy()
        if self.augment and np.random.rand() < .3:
            x = np.clip(x * np.random.uniform(.8,1.2),0,1)
        x = (x - np.array([.485,.456,.406])) / np.array([.229,.224,.225])
        return torch.tensor(x.transpose(2,0,1),dtype=torch.float32), torch.tensor(y,dtype=torch.long)
