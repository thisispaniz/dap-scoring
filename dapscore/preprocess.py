"""Light preprocessing (Section 3.4.1): greyscale, contrast normalisation,
aspect-preserving resize, square padding, optional deskew. No binarisation
of the network input."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def load_grey(path) -> np.ndarray:
    img = Image.open(path)
    img = img.convert("L")              # greyscale, drops alpha / colour
    return np.asarray(img)


def normalise_contrast(g: np.ndarray) -> np.ndarray:
    """Percentile stretch: paper -> ~255, darkest strokes -> ~0.
    Faint strokes stay faint (no thresholding)."""
    lo, hi = np.percentile(g, [1, 99.5])
    if hi - lo < 10:                    # blank or near-blank page
        return g.copy()
    out = (g.astype(np.float32) - lo) * 255.0 / (hi - lo)
    return np.clip(out, 0, 255).astype(np.uint8)


def estimate_page_skew(g: np.ndarray) -> float:
    """Angle (degrees) of the paper sheet if a darker scanner background is
    visible around it; 0.0 when the sheet fills the scan."""
    _, mask = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    if border.mean() > 200:             # border already white: no visible page edge
        return 0.0
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0
    big = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(big) < 0.3 * g.size:
        return 0.0
    angle = cv2.minAreaRect(big)[-1]
    if angle > 45:
        angle -= 90
    return float(angle)


def rotate(g: np.ndarray, angle: float, fill: int = 255) -> np.ndarray:
    h, w = g.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(g, m, (w, h), flags=cv2.INTER_LINEAR,
                          borderValue=fill)


def resize_pad(g: np.ndarray, long_edge: int = 1024, pad_value: int = 255):
    """Uniform scale so the longer edge == long_edge, then pad to a square.
    Returns the image and (scale, pad_x, pad_y) so boxes can be mapped back."""
    h, w = g.shape
    s = long_edge / max(h, w)
    nh, nw = round(h * s), round(w * s)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    r = cv2.resize(g, (nw, nh), interpolation=interp)
    out = np.full((long_edge, long_edge), pad_value, np.uint8)
    py, px = (long_edge - nh) // 2, (long_edge - nw) // 2
    out[py:py + nh, px:px + nw] = r
    return out, (s, px, py)


def preprocess(path, long_edge=1024, pad_value=255, deskew_tolerance=3.0):
    g = load_grey(path)
    angle = estimate_page_skew(g)
    if abs(angle) > deskew_tolerance:
        g = rotate(g, angle, pad_value)
    g = normalise_contrast(g)
    out, meta = resize_pad(g, long_edge, pad_value)
    return out, {"scale": meta[0], "pad_x": meta[1], "pad_y": meta[2],
                 "deskew_deg": angle if abs(angle) > deskew_tolerance else 0.0}


def median_stroke_width(g: np.ndarray) -> float:
    """Median stroke thickness in pixels (used ONLY by the 2-D limb rule).
    A binary mask is made for measuring; the network never sees it."""
    _, ink = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if ink.sum() == 0:
        return 1.0
    from skimage.morphology import skeletonize
    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    skel = skeletonize(ink > 0)
    vals = 2.0 * dist[skel]
    vals = vals[vals > 0]
    return float(np.median(vals)) if vals.size else 1.0
