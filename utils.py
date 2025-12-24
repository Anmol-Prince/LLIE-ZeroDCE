import torch
import torch.nn.functional as F
import numpy as np
from math import log10
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

# -------------------------
# Loss Functions (Zero-DCE style)
# -------------------------

def illumination_loss(img):
    """
    Encourages proper illumination (mean intensity close to 0.5)
    img: [B, C, H, W]
    """
    mean_intensity = torch.mean(img, dim=1)
    return torch.mean(torch.abs(mean_intensity - 0.5))


def color_constancy_loss(img):
    """
    Enforces color balance across RGB channels
    """
    r, g, b = torch.mean(img[:, 0, :, :]), torch.mean(img[:, 1, :, :]), torch.mean(img[:, 2, :, :])
    return torch.sqrt((r - g) ** 2 + (r - b) ** 2 + (g - b) ** 2)


def spatial_consistency_loss(original, enhanced):
    """
    Preserves local structure between input and enhanced image
    """
    return F.l1_loss(original, enhanced)


# -------------------------
# Evaluation Metrics
# -------------------------

def compute_psnr(img1, img2):
    """
    img1, img2: numpy arrays [H, W, C] in range [0,1]
    """
    return psnr(img1, img2, data_range=1.0)


def compute_ssim(img1, img2):
    """
    img1, img2: numpy arrays [H, W, C] in range [0,1]
    """
    return ssim(img1, img2, channel_axis=2, data_range=1.0)


# -------------------------
# Placeholder for NIQE
# -------------------------
def compute_niqe(img):
    """
    NIQE requires a separate implementation or library.
    Placeholder for future integration.
    """
    raise NotImplementedError("NIQE metric to be integrated")
