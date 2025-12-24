import torch
import numpy as np
from torch.utils.data import DataLoader

from models.zerodce import ZeroDCE
from dataset import LowLightDataset
from utils import (
    illumination_loss,
    color_constancy_loss,
    spatial_consistency_loss,
    compute_psnr,
    compute_ssim
)

# -------------------------
# Setup
# -------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

dataset = LowLightDataset("data/raw")
loader = DataLoader(dataset, batch_size=8, shuffle=True)

model = ZeroDCE().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# Loss weights
W_ILLUM = 1.0
W_COLOR = 0.5
W_SPATIAL = 1.0

epochs = 10

# -------------------------
# Training Loop
# -------------------------
for epoch in range(epochs):
    epoch_loss = 0.0
    psnr_list, ssim_list = [], []

    for img in loader:
        img = img.to(device)

        enhanced = model(img)

        # ----- Losses -----
        loss_illum = illumination_loss(enhanced)
        loss_color = color_constancy_loss(enhanced)
        loss_spatial = spatial_consistency_loss(img, enhanced)

        total_loss = (
            W_ILLUM * loss_illum +
            W_COLOR * loss_color +
            W_SPATIAL * loss_spatial
        )

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        epoch_loss += total_loss.item()

        # ----- Metrics (detach from graph) -----
        img_np = img[0].detach().cpu().permute(1, 2, 0).numpy()
        enh_np = enhanced[0].detach().cpu().permute(1, 2, 0).numpy()

        psnr_list.append(compute_psnr(img_np, enh_np))
        ssim_list.append(compute_ssim(img_np, enh_np))

    print(
        f"Epoch [{epoch+1}/{epochs}] | "
        f"Loss: {epoch_loss/len(loader):.4f} | "
        f"PSNR: {np.mean(psnr_list):.2f} | "
        f"SSIM: {np.mean(ssim_list):.3f}"
    )

# -------------------------
# Save Model
# -------------------------
torch.save(model.state_dict(), "zerodce.pth")
print("Model saved as zerodce.pth")
