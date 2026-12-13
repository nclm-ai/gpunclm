"""Versioned handcrafted visual feature extraction for NCLM Stage A."""
from __future__ import annotations

import numpy as np
from PIL import Image

FEATURE_VERSION_V1 = "nclm-hog-projection-v1"
FEATURE_VERSION_V2 = "nclm-hog-projection-geometry-v2"

# Keep the original public constant as the backward-compatible default.
FEATURE_VERSION = FEATURE_VERSION_V1

FEATURE_DIMENSIONS = {
    FEATURE_VERSION_V1: 504,
    FEATURE_VERSION_V2: 511,
}
SUPPORTED_FEATURE_VERSIONS = tuple(FEATURE_DIMENSIONS)


def _center_ink(pixels: np.ndarray, side: int = 20) -> np.ndarray:
    image = np.asarray(pixels, dtype=np.float32)
    if image.ndim != 2:
        raise ValueError("Expected a 2D grayscale image")
    ink = np.clip(1.0 - image, 0.0, 1.0)
    mask = ink > 0.12
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.zeros((side, side), dtype=np.float32)
    crop = ink[ys.min():ys.max()+1, xs.min():xs.max()+1]
    h, w = crop.shape
    scale = min((side - 2) / max(w, 1), (side - 2) / max(h, 1))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    quantized = np.uint8(np.clip(crop * 255, 0, 255))
    resized = Image.fromarray(quantized).resize((nw, nh), Image.Resampling.BILINEAR)
    out = np.zeros((side, side), dtype=np.float32)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    x0, y0 = (side - nw) // 2, (side - nh) // 2
    out[y0:y0+nh, x0:x0+nw] = arr
    return out


def extract_features_v1(pixels: np.ndarray) -> np.ndarray:
    """Original v1 representation: 400 pixels + 40 projections + 64 HOG values."""
    # Do not alter this algorithm: v0.1 checkpoints depend on these exact features.
    ink = _center_ink(pixels, 20)
    row_projection = ink.mean(axis=1)
    col_projection = ink.mean(axis=0)
    gy, gx = np.gradient(ink)
    magnitude = np.sqrt(gx*gx + gy*gy)
    angle = (np.arctan2(gy, gx) + np.pi) % np.pi
    bins = 4
    hist = []
    for y in range(0, 20, 5):
        for x in range(0, 20, 5):
            cell_mag = magnitude[y:y+5, x:x+5].ravel()
            cell_ang = angle[y:y+5, x:x+5].ravel()
            bin_ids = np.floor(cell_ang / np.pi * bins).astype(int) % bins
            h = np.bincount(bin_ids, weights=cell_mag, minlength=bins).astype(np.float32)
            norm = float(np.linalg.norm(h))
            if norm > 0:
                h /= norm
            hist.extend(h.tolist())
    features = np.concatenate([ink.ravel(), row_projection, col_projection, np.asarray(hist, dtype=np.float32)])
    return features.astype(np.float32)


def _reflection_similarity(ink: np.ndarray, reflected: np.ndarray) -> float:
    """Return a bounded 0–1 similarity score for a reflected image."""
    total_ink = float(ink.sum())
    if total_ink <= 1e-8:
        return 1.0
    difference = float(np.abs(ink - reflected).sum())
    return float(np.clip(1.0 - difference / total_ink, 0.0, 1.0))


def extract_geometry_features(pixels: np.ndarray) -> np.ndarray:
    """Extract seven descriptors from the normalized grayscale input.

    Descriptor order:
      1. Bounding-box aspect ratio (width / height)
      2. Bounding-box occupancy (bounding-box area / image area)
      3. Overall ink density
      4. Left/right reflection similarity
      5. Top/bottom reflection similarity
      6. Ink center-of-mass X (normalized to 0–1)
      7. Ink center-of-mass Y (normalized to 0–1)

    Foreground is defined consistently with v1 as ink intensity > 0.12.
    The geometry is computed before v1's crop-and-resize normalization, so
    information about the object's position and relative size is retained.
    """
    image = np.asarray(pixels, dtype=np.float32)
    if image.ndim != 2:
        raise ValueError("Expected a 2D grayscale image")
    if image.shape[0] < 1 or image.shape[1] < 1:
        raise ValueError("Image dimensions must be non-zero")
    if not np.isfinite(image).all():
        raise ValueError("Image contains non-finite pixel values")

    image = np.clip(image, 0.0, 1.0)
    ink = np.clip(1.0 - image, 0.0, 1.0)
    height, width = ink.shape
    total_ink = float(ink.sum())
    ink_density = float(ink.mean())
    mask = ink > 0.12
    ys, xs = np.where(mask)

    if len(xs) == 0 or total_ink <= 1e-8:
        # Fixed, finite values make blank-image extraction deterministic.
        return np.asarray([1.0, 0.0, 0.0, 1.0, 1.0, 0.5, 0.5], dtype=np.float32)

    box_width = int(xs.max() - xs.min() + 1)
    box_height = int(ys.max() - ys.min() + 1)
    aspect_ratio = float(box_width / box_height)
    bbox_occupancy = float((box_width * box_height) / (width * height))

    left_right_similarity = _reflection_similarity(ink, np.fliplr(ink))
    top_bottom_similarity = _reflection_similarity(ink, np.flipud(ink))

    x_coordinates = np.arange(width, dtype=np.float32)
    y_coordinates = np.arange(height, dtype=np.float32)
    center_x = float(
        (ink * x_coordinates[np.newaxis, :]).sum()
        / total_ink
        / max(width - 1, 1)
    )
    center_y = float(
        (ink * y_coordinates[:, np.newaxis]).sum()
        / total_ink
        / max(height - 1, 1)
    )

    return np.asarray(
        [
            aspect_ratio,
            bbox_occupancy,
            ink_density,
            left_right_similarity,
            top_bottom_similarity,
            center_x,
            center_y,
        ],
        dtype=np.float32,
    )


def extract_features_v2(pixels: np.ndarray) -> np.ndarray:
    """Return the complete 511-value v2 vector (v1 features + 7 geometry)."""
    original = extract_features_v1(pixels)
    geometry = extract_geometry_features(pixels)
    return np.concatenate([original, geometry]).astype(np.float32)


_FEATURE_EXTRACTORS = {
    FEATURE_VERSION_V1: extract_features_v1,
    FEATURE_VERSION_V2: extract_features_v2,
}


def get_feature_extractor(feature_version: str):
    """Return the registered extractor for a model's feature version."""
    try:
        return _FEATURE_EXTRACTORS[feature_version]
    except KeyError as exc:
        raise ValueError(f"Unsupported feature version: {feature_version}") from exc


def extract_features_for_version(pixels: np.ndarray, feature_version: str) -> np.ndarray:
    """Extract features using an explicit version identifier."""
    return get_feature_extractor(feature_version)(pixels)


def extract_features(pixels: np.ndarray) -> np.ndarray:
    """Backward-compatible default extractor; always uses v1."""
    return extract_features_v1(pixels)
