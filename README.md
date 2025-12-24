# Low-Light Image Enhancement using Deep Learning

🚧 **Status: Ongoing Research Project**

This project focuses on enhancing low-light images using deep learning–based illumination correction techniques without paired ground-truth supervision.

## Objectives
- Improve visibility, contrast, and color fidelity in low-light images
- Explore unpaired learning approaches for image enhancement
- Evaluate perceptual quality using standard image metrics

## Methodology
- CNN-based Zero-DCE style architecture
- Unsupervised illumination curve estimation
- Training on real-world low-light datasets

## Dataset

This project uses **real-world low-light image datasets** for training and evaluation.

### Datasets Used / Planned
- **LOL Dataset (Low-Light Dataset)**  
  - Real and synthetic low-light images  
  - Used for qualitative and quantitative evaluation  
- **Custom low-light images**
  - Captured under indoor and outdoor low-illumination conditions

⚠️ Due to dataset licensing and repository size constraints, the datasets are **not included** in this repository.  
Users are expected to download the datasets separately and place them in the `data/` directory.

### Download Dataset

1. **LOL Dataset (Low-Light)**  
   Download from Kaggle:  
   https://www.kaggle.com/datasets/soumikrakshit/lol-dataset  

   After download, extract and organize as:
    ```data/raw/LOL/train/```,
    ```data/raw/LOL/test/```

    
2. **Optional datasets**
- ExDARK (low-light object detection)
- LLVIP, VE-LOL (benchmark datasets)

## Metrics (Planned & Ongoing)
- PSNR
- SSIM
- NIQE

## Tools
- PyTorch
- OpenCV
- NumPy

## Future Work
- Add perceptual and color constancy losses
- Quantitative evaluation on paired LOL dataset
- Comparison with GAN-based and Retinex-based methods
