"""
2.5D U-Net with a pretrained encoder for medial-meniscus segmentation.

Why this architecture over a from-scratch 2.5D U-Net (Option A) or an
Attention U-Net (Option B), given the actual constraints here (10 volumes,
512x512 slices, 6.4GB VRAM):

- Data scarcity is the binding constraint, not compute or architecture
  capacity. With only 10 volumes (a handful of thousand 2D slices after
  slice-level sampling), a from-scratch encoder has to learn low-level
  visual features (edges, textures, gradients) from that same tiny sample --
  an ImageNet-pretrained ResNet34 encoder already has those features, so
  training only has to adapt them to MRI intensity statistics and learn the
  meniscus-specific decoder, a much easier problem with 10 volumes.
- Attention U-Net's gating modules add parameters that themselves need data
  to fit well; at this sample size they're more likely to overfit or add
  noise than to help, and nothing about this task (a single, spatially
  localized small structure) obviously benefits from learned attention over
  what a plain skip-connection U-Net already provides.
- 2D (not 3D) convolutions specifically because a full 3D U-Net at
  512x512x160 does not fit in 6.4GB VRAM at any reasonable batch size, and
  would need far more than 10 volumes to train its much larger parameter
  count without severe overfitting. The 2.5D input (dataset.py: 3 stacked
  neighboring slices) recovers some of the through-plane context a 3D model
  would use, at 2D-convolution memory cost.

segmentation_models_pytorch is used rather than a hand-rolled encoder/decoder
specifically to get a *correctly implemented* pretrained-encoder U-Net
(correct skip connections, correct pretrained-weight loading, correct
first-conv adaptation for a non-3-channel-RGB input) without re-deriving
that plumbing -- the actual novel part of this project is the medical
data/task, not the U-Net wiring.
"""
import segmentation_models_pytorch as smp
import torch.nn as nn

import config


def build_model() -> nn.Module:
    """Binary (1-class, logits output) segmentation U-Net. in_channels=3
    matches dataset.py's 2.5D slice stack; smp reinitializes the encoder's
    first conv layer for a non-3-channel input automatically when
    in_channels != 3 (not the case here, since 3 stacked slices already
    matches ImageNet's expected 3 channels -- convenient, not incidental:
    it's part of why 3-slice 2.5D was chosen over e.g. 5-slice)."""
    model = smp.Unet(
        encoder_name=config.ENCODER_NAME,
        encoder_weights=config.ENCODER_WEIGHTS,
        in_channels=config.IN_CHANNELS,
        classes=1,
        activation=None,  # raw logits; sigmoid applied explicitly where needed (loss, inference)
    )
    return model


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
