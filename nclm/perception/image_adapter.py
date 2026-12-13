"""Local image input adapter. Images are never uploaded or transmitted."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image, ImageOps
from nclm.core.contracts import Percept

SUPPORTED_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

@dataclass
class ImageInput:
    pixels: np.ndarray
    percept: Percept

class ImageInputError(ValueError):
    pass

def load_image(path: str | Path, size: int = 32) -> ImageInput:
    p = Path(path).expanduser()
    if p.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ImageInputError(f"Unsupported image extension: {p.suffix or '(none)'}")
    if not p.is_file():
        raise ImageInputError(f"Image does not exist: {p}")
    try:
        with Image.open(p) as image:
            image.load()
            original_width, original_height = image.size
            if original_width < 2 or original_height < 2:
                raise ImageInputError("Image dimensions must be at least 2x2 pixels")
            gray = ImageOps.grayscale(image)
            normalized = ImageOps.contain(gray, (size, size), method=Image.Resampling.LANCZOS)
            canvas = Image.new("L", (size, size), color=255)
            offset = ((size - normalized.width) // 2, (size - normalized.height) // 2)
            canvas.paste(normalized, offset)
            pixels = np.asarray(canvas, dtype=np.float32) / 255.0
    except ImageInputError:
        raise
    except Exception as exc:
        raise ImageInputError(f"Could not read image {p}: {exc}") from exc
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    percept = Percept(str(p.resolve()), "image", original_width, original_height, size, digest)
    return ImageInput(pixels=pixels, percept=percept)

def load_pil_image(image: Image.Image, source_ref: str = "memory://image", size: int = 32) -> ImageInput:
    if image.width < 2 or image.height < 2:
        raise ImageInputError("Image dimensions must be at least 2x2 pixels")
    original = image.convert("L")
    normalized = ImageOps.contain(original, (size, size), method=Image.Resampling.LANCZOS)
    canvas = Image.new("L", (size, size), color=255)
    canvas.paste(normalized, ((size-normalized.width)//2, (size-normalized.height)//2))
    pixels = np.asarray(canvas, dtype=np.float32) / 255.0
    digest = hashlib.sha256(canvas.tobytes()).hexdigest()
    percept = Percept(source_ref, "image", image.width, image.height, size, digest)
    return ImageInput(pixels, percept)
