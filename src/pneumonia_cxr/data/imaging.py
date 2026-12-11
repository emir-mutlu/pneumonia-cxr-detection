"""Image normalisation shared by data preparation and inference (no torch dependency).

Every image, whatever its source format (8-bit JPEG, 16-bit PNG, DICOM), goes through
the same two steps so that training and serving see identical pixels:

1. :func:`to_uint8_gray` - single channel, 0-255, MONOCHROME2 (bone is bright).
2. :func:`resize_square` - bilinear (anti-aliased) resize to ``cache_size`` x ``cache_size``.

The model input is then a further resize to ``img_size`` and scaling to [0, 1].
"""

from __future__ import annotations

import numpy as np
from PIL import Image

CACHE_SIZE = 256


def to_uint8_gray(img: Image.Image | np.ndarray, invert: bool = False) -> Image.Image:
    """Convert a PIL image or array of any bit depth to an 8-bit grayscale PIL image."""
    if isinstance(img, Image.Image):
        if img.mode in ("L", "RGB", "RGBA", "P", "LA", "CMYK", "YCbCr"):
            out = img.convert("L")
            arr = np.asarray(out)
        else:  # 16-bit / 32-bit / float modes
            arr = np.asarray(img)
    else:
        arr = np.asarray(img)

    if arr.ndim == 3:  # H x W x C array
        arr = arr[..., :3].mean(axis=-1)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        lo, hi = float(arr.min()), float(arr.max())
        arr = (arr - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(arr)
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    if invert:
        arr = 255 - arr
    return Image.fromarray(arr, mode="L")


def dicom_to_gray(ds) -> Image.Image:
    """pydicom Dataset -> 8-bit grayscale image with bone bright, as a DICOM viewer shows it.

    The modality LUT (rescale) and the stored display window (VOI LUT / WindowCenter-Width)
    are applied when present, then MONOCHROME1 images are inverted. 8-bit images without a
    stored window pass through unchanged. Compressed transfer syntaxes such as JPEG Lossless
    need the ``pylibjpeg`` plugins (``pip install '.[data]'``).
    """
    from pydicom.pixels import apply_modality_lut, apply_voi_lut

    pixels = ds.pixel_array
    if pixels.ndim == 3 and pixels.shape[-1] not in (3, 4):  # multi-frame: keep the first frame
        pixels = pixels[0]
    if pixels.ndim == 2 and ("WindowCenter" in ds or "VOILUTSequence" in ds):
        pixels = apply_voi_lut(apply_modality_lut(pixels, ds), ds)
    invert = ds.get("PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1"
    return to_uint8_gray(pixels, invert=invert)


def resize_square(img: Image.Image, size: int = CACHE_SIZE) -> np.ndarray:
    """Anti-aliased bilinear resize to ``size`` x ``size``; returns a uint8 array."""
    if img.mode != "L":
        img = img.convert("L")
    return np.asarray(img.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)


def contact_sheet(images: np.ndarray, path, n: int = 24, cols: int = 6, side: int = 128, seed: int = 0) -> None:
    """A sheet of ``n`` random cached images, without labels, for the data's owner to check
    orientation and polarity locally (hold-out sets: it stays in data/processed, never committed)."""
    pick = np.random.default_rng(seed).choice(len(images), min(n, len(images)), replace=False)
    rows = -(-len(pick) // cols)
    sheet = Image.new("L", (cols * side, rows * side))
    for k, i in enumerate(pick):
        tile = Image.fromarray(images[i]).resize((side, side), Image.Resampling.BILINEAR)
        sheet.paste(tile, ((k % cols) * side, (k // cols) * side))
    sheet.save(path)


def preprocess_for_model(
    img: Image.Image | np.ndarray, img_size: int = 224, cache_size: int = CACHE_SIZE
) -> np.ndarray:
    """Full serving pipeline: any image -> float32 array of shape (1, 1, img_size, img_size)."""
    gray = to_uint8_gray(img)
    cached = Image.fromarray(resize_square(gray, cache_size), mode="L")
    arr = np.asarray(cached.resize((img_size, img_size), Image.Resampling.BILINEAR))
    return (arr.astype(np.float32) / 255.0)[None, None]
