# Skin Cancer Lesion Segmentation using DE-BA-ABC Preprocessing

## Overview
This repository implements a hybrid metaheuristic preprocessing framework (DE-BA-ABC) for enhancing dermoscopic images and improving skin lesion segmentation performance. The approach focuses on contrast optimization to improve lesion boundary delineation prior to segmentation using deep learning.

## Problem Statement
Accurate segmentation of skin lesions is challenging due to:
- Low contrast between lesion and surrounding skin
- Hair occlusion and noise
- Irregular lesion boundaries

This work proposes an adaptive contrast enhancement technique to address these challenges and improve segmentation reliability.

## Datasets
The experiments are conducted on three publicly available skin lesion datasets:
- PH2 Dataset
- ISIC-2016
- ISIC-2017

Dataset split:
- 80% training
- 20% testing

## Proposed Method
The pipeline consists of:

1. Image Preprocessing
   - Color space transformation (RGB → HIS)
   - Channel selection
   - Downsampling

2. Contrast Enhancement (DE-BA-ABC)
   - Differential Evolution (global exploration)
   - Bat Algorithm (solution refinement)
   - Artificial Bee Colony (local optimization)

3. Segmentation
   - UNet model used for lesion segmentation

## Key Contributions
- Novel multi-stage hybrid metaheuristic (DE-BA-ABC)
- Adaptive contrast enhancement per image
- Improved lesion boundary delineation
- Robust performance across multiple datasets

## Results Summary
Performance is evaluated using:
- Jaccard Index (IoU)
- Dice Coefficient (F1 Score)

### Key Findings
- Significant improvement after preprocessing:
  - Jaccard Index improved by ~8–10%
  - Dice Coefficient improved by ~2–4%
- Best performance observed on ISIC-2017 dataset
- Enhanced images provide better lesion visibility and segmentation accuracy

## Experimental Setup
- Model: UNet
- Optimizer: Adam
- Learning Rate: 0.001
- Batch Size: 8
- Epochs: 50
- No data augmentation used

## Implementation Details
- Framework: MATLAB R2022a
- Hardware: Intel Core i5 (8th Gen), 8GB RAM, 2GB GPU
- Training time: ~2–3 hours per dataset
- Preprocessing time: ~50–90 minutes (offline)

## Usage

### Training
```bash
run train_model.m
```

### Testing
```bash
run test_model.m
```

## Notes
- Fixed 80:20 split used for consistency
- Preprocessing performed offline
- Designed for research and benchmarking purposes

## Limitations
- No cross-validation (potential sampling bias)
- No clinical validation
- Limited to dermoscopic images

## Future Work
- Incorporate k-fold cross-validation
- Extend to multimodal imaging (histopathology, multispectral)
- Clinical validation with dermatologists
- Ablation study of DE, BA, ABC components

## License
This project is intended for academic and research use only.
