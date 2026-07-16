from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ExifTags
from pathlib import Path
from typing import Union

import config

def _fix_orientation(pil_img: Image.Image) -> Image.Image:
    try:
        exif = pil_img._getexif()
        if exif is None:
            return pil_img

        orientation_key = None
        for k, v in ExifTags.TAGS.items():
            if v == "Orientation":
                orientation_key = k
                break

        if orientation_key is None or orientation_key not in exif:
            return pil_img

        orientation = exif[orientation_key]
        rotate_map = {
            3: 180,
            6: 270,
            8: 90,
        }
        if orientation in rotate_map:
            pil_img = pil_img.rotate(rotate_map[orientation], expand=True)
    except (AttributeError, KeyError, IndexError):
        pass
    return pil_img

def _resize_if_needed(img: np.ndarray,
                      max_edge: int = config.MAX_EDGE_LENGTH,
                      min_edge: int = config.MIN_EDGE_LENGTH) -> np.ndarray:
    h, w = img.shape[:2]
    longest = max(h, w)

    if longest > max_edge:
        scale = max_edge / longest
        new_w, new_h = int(w * scale), int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    elif longest < min_edge:
        scale = min_edge / longest
        new_w, new_h = int(w * scale), int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    return img

def _enhance_contrast(img: np.ndarray,
                      clip_limit: float = config.CLAHE_CLIP_LIMIT,
                      tile_size: tuple = config.CLAHE_TILE_SIZE) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    l_enhanced = clahe.apply(l_channel)

    lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

def _denoise_light(img: np.ndarray) -> np.ndarray:
    return cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)

def load_and_preprocess(
    source: Union[str, Path, np.ndarray],
    enhance_contrast: bool = False,
    denoise: bool = False,
) -> np.ndarray:
    if isinstance(source, np.ndarray):
        img = source.copy()
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Cannot read image with OpenCV: {path}")

    img = _resize_if_needed(img)

    if denoise:
        img = _denoise_light(img)
    if enhance_contrast:
        img = _enhance_contrast(img)

    return img
