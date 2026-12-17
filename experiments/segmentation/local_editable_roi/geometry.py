"""Full-frame segmentation geometry and native editor coordinates."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Letterbox:
    native_height: int
    native_width: int
    size: int
    height: int
    width: int
    top: int
    left: int

    @classmethod
    def from_shape(cls, height, width, size):
        if min(height, width, size) <= 0:
            raise ValueError("Letterbox dimensions must be positive")
        scale = size / max(height, width)
        h, w = max(1, round(height * scale)), max(1, round(width * scale))
        return cls(height, width, size, h, w, (size - h) // 2, (size - w) // 2)

    @property
    def content(self):
        return np.s_[self.top:self.top + self.height, self.left:self.left + self.width]

    def encode(self, array, mask=False):
        if array.shape[:2] != (self.native_height, self.native_width):
            raise ValueError("Input does not match native dimensions")
        interpolation = cv2.INTER_NEAREST_EXACT if mask else cv2.INTER_AREA
        result = np.zeros((self.size, self.size, *array.shape[2:]), dtype=array.dtype)
        result[self.content] = cv2.resize(array, (self.width, self.height), interpolation=interpolation)
        return result

    def restore(self, probability):
        if (probability.shape != (self.size, self.size)
                or not np.isfinite(probability).all()
                or probability.min() < 0 or probability.max() > 1):
            raise ValueError("Expected a finite square probability map in [0, 1]")
        return cv2.resize(probability[self.content].astype(np.float32),
                          (self.native_width, self.native_height), interpolation=cv2.INTER_LINEAR)

    def to_canvas(self, points):
        scale = np.array([self.width / self.native_width, self.height / self.native_height])
        return (np.asarray(points, dtype=np.float64) + .5) * scale - .5 + [self.left, self.top]

    def to_native(self, points):
        scale = np.array([self.width / self.native_width, self.height / self.native_height])
        return (np.asarray(points, dtype=np.float64) - [self.left, self.top] + .5) / scale - .5


def preprocess(rgb, mask, size):
    box = Letterbox.from_shape(*mask.shape, size)
    rgb_square = box.encode(rgb)
    target = box.encode(mask, mask=True) == 255
    valid = np.zeros(target.shape, dtype=bool)
    valid[box.content] = True
    return rgb_square, target, valid, box


def augment(rgb, target, valid, rng, settings):
    """Apply the proposed training-only geometry to image, target and loss support."""
    size = target.shape[0]
    if rgb.shape != (size, size, 3) or target.shape != (size, size) or valid.shape != target.shape:
        raise ValueError("Expected an aligned square image, target and validity mask")
    angle = rng.uniform(*settings["rotation_degrees_uniform"])
    scale = rng.uniform(*settings["scale_uniform"])
    center = (size - 1) / 2
    matrix = cv2.getRotationMatrix2D((center, center), angle, scale)
    if rng.random() < settings["horizontal_flip_probability"]:
        matrix = matrix @ np.array([[-1, 0, size - 1], [0, 1, 0], [0, 0, 1]])
    warped = cv2.warpAffine(rgb, matrix, (size, size), flags=cv2.INTER_LINEAR)
    targets = [cv2.warpAffine(mask.astype(np.uint8), matrix, (size, size),
                              flags=cv2.INTER_NEAREST) > 0 for mask in (target, valid)]
    gain = rng.uniform(*settings["brightness_multiplier_uniform"])
    if not targets[0].any():
        return rgb, target, valid
    enhanced = np.clip(np.rint(warped.astype(np.float32) * gain), 0, 255).astype(np.uint8)
    return enhanced, targets[0], targets[1]
