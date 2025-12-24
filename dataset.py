import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

class LowLightDataset(Dataset):
    def __init__(self, root):
        self.images = [os.path.join(root, f) for f in os.listdir(root)]
        self.transform = T.Compose([
            T.Resize((256, 256)),
            T.ToTensor()
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert("RGB")
        return self.transform(img)
