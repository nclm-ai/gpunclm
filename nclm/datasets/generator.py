"""Reproducible synthetic forms and uppercase A-E image dataset generator."""
from __future__ import annotations
from pathlib import Path
import json, math, random
from PIL import Image, ImageDraw, ImageFont
from nclm.core.labels import ALL_LABELS
from nclm.core.version import DATASET_FORMAT_VERSION

FONT_CANDIDATES = [
    "/data/data/com.termux/files/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]

def _font(size: int, rng: random.Random):
    existing = [p for p in FONT_CANDIDATES if Path(p).is_file()]
    if existing:
        try: return ImageFont.truetype(rng.choice(existing), size=size)
        except OSError: pass
    return ImageFont.load_default()

def _regular_polygon(cx, cy, radius, vertices, rotation):
    return [(cx + radius*math.cos(rotation + 2*math.pi*i/vertices),
             cy + radius*math.sin(rotation + 2*math.pi*i/vertices)) for i in range(vertices)]

def render_example(label: str, seed: int, size: int = 32) -> Image.Image:
    if label not in ALL_LABELS: raise ValueError(f"Unsupported label: {label}")
    rng = random.Random(seed)
    bg = rng.choice([235, 245, 255])
    image = Image.new("L", (size, size), color=bg)
    draw = ImageDraw.Draw(image)
    stroke = rng.choice([1, 2, 3])
    margin = rng.randint(5, 8)
    if label in {"circle", "square", "triangle", "rectangle", "star"}:
        cx = size/2 + rng.uniform(-1.2, 1.2); cy = size/2 + rng.uniform(-1.2, 1.2)
        radius = rng.uniform(9.0, 12.5)
        if label == "circle":
            box = (cx-radius, cy-radius, cx+radius, cy+radius)
            draw.ellipse(box, outline=0, width=stroke)
        elif label == "square":
            side = radius*1.65
            pts = _regular_polygon(cx, cy, side/math.sqrt(2), 4, math.pi/4+rng.uniform(-0.18,0.18))
            draw.polygon(pts, outline=0, fill=None, width=stroke)
        elif label == "triangle":
            pts = _regular_polygon(cx, cy, radius, 3, -math.pi/2+rng.uniform(-0.18,0.18))
            draw.polygon(pts, outline=0, fill=None, width=stroke)
        elif label == "rectangle":
            w = rng.uniform(17, 24); h = rng.uniform(11, 17)
            pts = [(-w/2,-h/2),(w/2,-h/2),(w/2,h/2),(-w/2,h/2)]
            angle = rng.uniform(-0.22,0.22); ca,sa=math.cos(angle),math.sin(angle)
            pts2=[(cx+x*ca-y*sa,cy+x*sa+y*ca) for x,y in pts]
            draw.polygon(pts2, outline=0, fill=None, width=stroke)
        else:
            outer = radius; inner = radius*0.43
            pts=[]
            rot=-math.pi/2+rng.uniform(-0.15,0.15)
            for i in range(10):
                rr=outer if i%2==0 else inner
                a=rot+math.pi*i/5
                pts.append((cx+rr*math.cos(a),cy+rr*math.sin(a)))
            draw.polygon(pts, outline=0, fill=None, width=stroke)
    else:
        font_size = rng.randint(21, 27)
        font = _font(font_size, rng)
        # Draw centered using the font's actual bounding box.
        bbox = draw.textbbox((0,0), label, font=font, stroke_width=0)
        tw, th = bbox[2]-bbox[0], bbox[3]-bbox[1]
        x = (size-tw)/2 - bbox[0] + rng.uniform(-1.0,1.0)
        y = (size-th)/2 - bbox[1] + rng.uniform(-1.0,1.0)
        draw.text((x,y), label, fill=0, font=font, stroke_width=0)
    # Mild global transform creates varied location/rotation. Keep a clear canvas.
    angle = rng.uniform(-10,10)
    image = image.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=bg)
    # A subtle background shift and image-quality change.
    if rng.random() < 0.30:
        factor = rng.uniform(0.92, 1.04)
        image = image.point(lambda p: max(0, min(255, int(p * factor))))
    return image

def generate_dataset(out_dir: str | Path, train_per_class: int = 100,
                     validation_per_class: int = 25, test_per_class: int = 30,
                     seed: int = 20261204):
    if min(train_per_class, validation_per_class, test_per_class) < 1:
        raise ValueError("Each split must contain at least one sample per class")
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.jsonl"
    counts = {"train": train_per_class, "validation": validation_per_class, "test": test_per_class}
    offsets = {"train": 0, "validation": 1_000_000, "test": 2_000_000}
    rows=[]
    with manifest.open("w", encoding="utf-8") as mf:
        for split, per_class in counts.items():
            for label_idx, label in enumerate(ALL_LABELS):
                folder = out / split / label
                folder.mkdir(parents=True, exist_ok=True)
                for i in range(per_class):
                    sample_seed = seed + offsets[split] + label_idx*100_000 + i
                    image = render_example(label, sample_seed)
                    name = f"{label}_{i:05d}.png"
                    path = folder / name
                    image.save(path, format="PNG")
                    row = {"dataset_format_version": DATASET_FORMAT_VERSION,
                           "sample_id": f"{split}:{label}:{i}", "label": label,
                           "category": "shape" if label_idx < 5 else "letter",
                           "split": split, "path": str(path.relative_to(out)),
                           "source": "synthetic:nclm-stage-a:v0.1", "seed": sample_seed,
                           "width": image.width, "height": image.height}
                    rows.append(row); mf.write(json.dumps(row)+"\n")
    return {"root": str(out.resolve()), "manifest": str(manifest.resolve()),
            "examples": len(rows), "counts_per_split": counts, "classes": list(ALL_LABELS)}
