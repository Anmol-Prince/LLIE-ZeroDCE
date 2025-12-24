import torch
import cv2
import numpy as np
from models.zerodce import ZeroDCE

model = ZeroDCE()
model.load_state_dict(torch.load("zerodce.pth", map_location="cpu"))
model.eval()

img = cv2.imread("data/samples/test.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255.0
img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float()

with torch.no_grad():
    out = model(img)

out = out.squeeze().permute(1, 2, 0).numpy()
cv2.imwrite("enhanced.jpg", (out * 255).astype("uint8"))
