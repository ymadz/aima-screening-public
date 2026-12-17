"""Validated ROI geometry and frozen backbone copied verbatim from eyelid Exp2.
E3 supplies the separately validated ICC-managed RGB; no color features enter.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
from torchvision.transforms.functional import resize
from torchvision.transforms import InterpolationMode
from .local_eyelid_validation import validate_arrays, sha256
WEIGHTS_SHA256 = '047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f'
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

def manual_roi_tensor(image: np.ndarray, mask: np.ndarray) -> torch.Tensor:
    """Exclude outside pixels before interpolation; never crop annotated tissue."""
    validate_arrays(image, mask)
    selected = mask > 0
    yy, xx = np.where(selected)
    crop = image[yy.min():yy.max()+1, xx.min():xx.max()+1].astype(np.float32) / 255.0
    crop_mask = selected[yy.min():yy.max()+1, xx.min():xx.max()+1]
    crop[~crop_mask] = MEAN
    tensor = torch.from_numpy(crop).permute(2, 0, 1)
    height, width = tensor.shape[1:]
    scale = 224 / max(height, width)
    shape = [max(1, round(height * scale)), max(1, round(width * scale))]
    tissue = resize(tensor, shape, interpolation=InterpolationMode.BILINEAR, antialias=True)
    mean = torch.tensor(MEAN, dtype=torch.float32)[:, None, None]
    canvas = mean.expand(3, 224, 224).clone()
    top, left = (224-shape[0])//2, (224-shape[1])//2
    canvas[:, top:top+shape[0], left:left+shape[1]] = tissue
    return (canvas - mean) / torch.tensor(STD, dtype=torch.float32)[:, None, None]


class FrozenMobileNet:
    """Load exact cached public ImageNet weights; no network or label fitting."""
    def __init__(self, weights_path: Path):
        if not weights_path.is_file() or sha256(weights_path) != WEIGHTS_SHA256:
            raise ValueError('Expected verified cached ImageNet1K_V1 weights')
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        self.model = mobilenet_v3_small(weights=None).cpu().eval()
        self.model.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True))
        self.model.requires_grad_(False)
        self.metadata = {'variant': 'MobileNet_V3_Small_Weights.IMAGENET1K_V1',
                         'url': MobileNet_V3_Small_Weights.IMAGENET1K_V1.url,
                         'file': str(weights_path.resolve()), 'sha256': sha256(weights_path),
                         'dimensions': 576, 'frozen': True, 'device': 'cpu'}

    def extract(self, tensor: torch.Tensor) -> np.ndarray:
        if tensor.shape != (3, 224, 224) or not torch.isfinite(tensor).all():
            raise ValueError('Invalid normalized ROI tensor')
        with torch.inference_mode():
            embedding = self.model.avgpool(self.model.features(tensor.unsqueeze(0))).flatten(1)[0].numpy().copy()
        if embedding.shape != (576,) or not np.isfinite(embedding).all():
            raise ValueError('Invalid frozen embedding')
        return embedding
