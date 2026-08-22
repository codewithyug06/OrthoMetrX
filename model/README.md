---
tags:
- medical
- knee
- mri
- segmentation
- nnunet
- pytorch
- biomedical
- cartilage
- meniscus
- bone
library_name: nnunetv2
license: mit
datasets:
- oai-zib
---

# nnU-Net Knee MRI Segmentation

**Automated knee MRI segmentation using nnU-Net cascade architecture for clinical and research applications.**

This file documents how OrthoMetrX expects the referenced nnU-Net knee model to be installed. The repository does not currently include the model weights or a local validation report, so this app does not publish segmentation accuracy, DSC, AUC, sensitivity, or runtime claims.

## 🎯 Model Overview

- **Architecture**: nnU-Net cascade (3d_lowres → 3d_cascade_fullres)
- **Input**: Knee MRI volumes (.nii.gz, .nrrd)
- **Output**: 9-class segmentation masks
- **Performance**: not locally validated in this repository.
- **Inference Time**: not benchmarked in this repository.

## 📊 Segmentation Classes

| Label | Structure |
|-------|-----------|
| 0 | Background |
| 1 | Patellar cartilage |
| 2 | Femoral cartilage |
| 3 | Medial tibial cartilage |
| 4 | Lateral tibial cartilage |
| 5 | Medial meniscus |
| 6 | Lateral meniscus |
| 7 | Femur bone |
| 8 | Tibia bone |
| 9 | Patella bone |

## 🚀 Quick Start

### Installation

```bash
# Install dependencies
pip install torch nnunetv2 SimpleITK numpy huggingface_hub

# Download models from HuggingFace
from huggingface_hub import snapshot_download
snapshot_download(repo_id="aagatti/nnunet_knee", local_dir="./nnunet_knee_models")
```

### Python Usage

```python
from scripts.inference import KneeSegmentationInference

# Initialize inference
inference = KneeSegmentationInference(model_path="./nnunet_knee_models/models")

# Run segmentation
result = inference.predict("knee_mri.nii.gz", "segmentation_output.nii.gz")
```

### Command Line Usage

```bash
python scripts/inference.py --input knee_mri.nii.gz --output segmentation.nii.gz
```

## 💻 Complete Setup Instructions

For complete setup with testing and validation:

1. **Clone the inference package**: [nnunet_knee inference code](https://github.com/your-repo/nnunet_knee)
2. **Download models**: Use the code above or HuggingFace CLI
3. **Run tests**: validate locally before making any performance or clinical claim from this app.

## 🔬 Technical Details

### Architecture
- **Stage 1**: 3d_lowres model generates coarse segmentation
- **Stage 2**: 3d_cascade_fullres refines using lowres predictions
- **Framework**: nnU-Net v2 with PyTorch backend
- **Preprocessing**: Automatic intensity normalization and resampling

### Local Validation Status
No local segmentation validation report is included in this checkout. Do not present performance numbers from this repository until they are computed against a documented validation set.

### Input Requirements
- **Format**: NIfTI (.nii.gz) or NRRD (.nrrd)
- **Modality**: T2-weighted knee MRI
- **Orientation**: Any (automatically handled)
- **Resolution**: Any (automatically resampled)

## 📄 Citation

If you use this model in your research, please cite:

```bibtex
@article{nnunet_knee_2024,
  title={Automating Imaging Biomarker Analysis for Knee Osteoarthritis Using an Open-Source MRI-Based Deep Learning Pipeline},
  author = {Goyal, Ananya and Belibi, Francesca and Sahani, Vyoma and Pedersen, Rune and Vainberg, Yael and Williams, Ashley and Chu, Constance and Haddock, Bryan and Gold, Garry and Chaudhari, Akshay and Kogan, Feliks and Gatti, Anthony},
  year={2025},
  doi = {10.1101/2025.02.21.25322094},
	publisher = {Cold Spring Harbor Laboratory Press},
  URL = {https://www.medrxiv.org/content/early/2025/02/23/2025.02.21.25322094},
	eprint = {https://www.medrxiv.org/content/early/2025/02/23/2025.02.21.25322094.full.pdf},
	journal = {medRxiv},
  note={Available at: https://huggingface.co/aagatti/nnunet_knee}
}
```

## 🤝 Contributing

This model is part of an open-source knee MRI analysis pipeline. Contributions and feedback are welcome!

## 📧 Contact

For questions about this model or collaboration opportunities, please reach out through the HuggingFace repository discussions.

---

**Model Version**: 1.0  
**Last Updated**: 2025
**License**: MIT  
**Maintained by**: [@aagatti](https://huggingface.co/aagatti)
