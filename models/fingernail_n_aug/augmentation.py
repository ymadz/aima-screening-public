"""Pure RGB/mask geometry. No color jitter, anatomical relabeling or disk exports."""
from __future__ import annotations
import cv2
import numpy as np

MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)


def resample(rgb: np.ndarray, mask: np.ndarray, operation) -> tuple[np.ndarray, np.ndarray]:
    """Normalize interpolation by tissue support: no outside RGB enters tissue."""
    alpha = (mask > 0).astype(np.float32)
    support = operation(alpha, cv2.INTER_LINEAR)
    selected = operation(alpha, cv2.INTER_NEAREST) > .5
    numerator = operation(rgb.astype(np.float32) * alpha[:, :, None], cv2.INTER_LINEAR)
    if np.any(selected & (support <= 0)):
        raise ValueError('Nearest anatomical pixel has no bilinear tissue support')
    result = np.broadcast_to(MEAN, numerator.shape).copy()
    result[selected] = numerator[selected] / support[selected, None]
    if not np.isfinite(result).all() or np.any(result < -1e-6) or np.any(result > 1.000001):
        raise ValueError('Invalid RGB after tissue-only interpolation')
    return np.clip(result, 0, 1), selected.astype(np.uint8) * 255


def canvas(rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if rgb.dtype != np.uint8 or rgb.shape[:2] != mask.shape or not np.isin(mask, [0, 255]).all() or not mask.any():
        raise ValueError('Invalid native RGB/anatomy')
    yy, xx = np.nonzero(mask)
    cut = np.s_[yy.min():yy.max()+1, xx.min():xx.max()+1]
    tissue, selected = rgb[cut].astype(np.float32) / 255, mask[cut]
    h, w = selected.shape; scale = 176 / max(h, w)
    shape = (max(1, round(w * scale)), max(1, round(h * scale)))
    # EXACT nearest uses the same half-pixel centers as bilinear resize.
    resized, binary = resample(tissue, selected, lambda value, mode: cv2.resize(
        value, shape, interpolation=cv2.INTER_NEAREST_EXACT if mode == cv2.INTER_NEAREST else mode))
    output = np.broadcast_to(MEAN, (224, 224, 3)).copy(); output_mask = np.zeros((224, 224), np.uint8)
    top, left = (224-shape[1])//2, (224-shape[0])//2
    output[top:top+shape[1], left:left+shape[0]] = resized
    output_mask[top:top+shape[1], left:left+shape[0]] = binary
    return output, output_mask


def transform(rgb: np.ndarray, mask: np.ndarray, settings: dict, rng: np.random.Generator,
              force_extreme: bool = False) -> tuple[np.ndarray, np.ndarray, dict]:
    flip = bool(settings['flip_probability'] and (force_extreme or rng.random() < settings['flip_probability']))
    angle = float(settings['rotation_degrees'] if force_extreme else rng.uniform(-settings['rotation_degrees'], settings['rotation_degrees']))
    shift = np.array([1., -1.]) * settings['translation_fraction'] * 224 if force_extreme else rng.uniform(-1, 1, 2) * settings['translation_fraction'] * 224
    image, anatomy = (rgb[:, ::-1].copy(), mask[:, ::-1].copy()) if flip else (rgb, mask)
    matrix = cv2.getRotationMatrix2D((111.5, 111.5), angle, 1.)
    matrix[:, 2] += shift
    if angle == 0 and np.all(shift == 0):
        result, binary = image.copy(), anatomy.copy()
    else:
        result, binary = resample(image, anatomy, lambda value, mode: cv2.warpAffine(value, matrix, (224, 224), flags=mode, borderMode=cv2.BORDER_CONSTANT, borderValue=0))
    ratio = float(np.count_nonzero(binary) / np.count_nonzero(mask))
    if not binary.any() or binary[0].any() or binary[-1].any() or binary[:, 0].any() or binary[:, -1].any() or not .95 <= ratio <= 1.05:
        raise ValueError('Transformed anatomy clipped or rasterized area changed >5%')
    return result, binary, {'flipped': flip, 'angle_degrees': angle, 'translation_pixels': shift.tolist(),
                            'area_ratio': ratio, 'mean_rgb_shift': (result[binary > 0].mean(0) - rgb[mask > 0].mean(0)).tolist()}


def normalized(rgb: np.ndarray) -> np.ndarray:
    return ((rgb - MEAN) / STD).transpose(2, 0, 1).copy()
