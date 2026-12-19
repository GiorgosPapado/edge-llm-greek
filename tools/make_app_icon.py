"""Draw the app launcher icon (a sprout on green) and write it into the Android mipmap folders.

Original artwork drawn from shapes in code; no third-party image is used. Run: python tools/make_app_icon.py
"""
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "app/android/app/src/main/res"
SIZES = {"mdpi": 48, "hdpi": 72, "xhdpi": 96, "xxhdpi": 144, "xxxhdpi": 192}
BIG = 1024
BG, STEM, LEAF_A, LEAF_B, SOIL = "#2E7D32", "#E8F5E9", "#C5E1A5", "#9CCC65", "#5D4037"


def leaf(d: ImageDraw.ImageDraw, base: tuple[int, int], tip: tuple[int, int], width: int, fill: str) -> None:
    """Leaf outline: half-width follows sin(pi*t)^0.8 along the axis, widest a little before the middle."""
    from math import pi, sin

    (x0, y0), (x1, y1) = base, tip
    dx, dy = x1 - x0, y1 - y0
    norm = (dx * dx + dy * dy) ** 0.5
    nx, ny = -dy / norm, dx / norm
    left, right = [], []
    for i in range(41):
        t = i / 40
        w = width * sin(pi * t ** 0.85) ** 0.8
        cx, cy = x0 + dx * t, y0 + dy * t
        left.append((cx + nx * w, cy + ny * w))
        right.append((cx - nx * w, cy - ny * w))
    d.polygon(left + right[::-1], fill=fill)


def draw() -> Image.Image:
    """Full-size icon: rounded green square, soil mound, stem, two leaves."""
    img = Image.new("RGBA", (BIG, BIG), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, BIG - 1, BIG - 1), radius=220, fill=BG)
    d.ellipse((230, 700, 794, 960), fill=SOIL)
    d.rounded_rectangle((488, 430, 536, 790), radius=24, fill=STEM)
    leaf(d, (512, 580), (240, 340), 105, LEAF_A)
    leaf(d, (512, 500), (790, 250), 120, LEAF_B)
    return img


def main() -> None:
    big = draw()
    for name, px in SIZES.items():
        big.resize((px, px), Image.LANCZOS).save(RES / f"mipmap-{name}" / "ic_launcher.png")
    big.save(ROOT / "docs/app_icon_preview.png")
    print("wrote", ", ".join(f"{n}={p}px" for n, p in SIZES.items()))


if __name__ == "__main__":
    main()
