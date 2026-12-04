"""Make the site logo and favicon from the WHISPER banner image.

    python docs/_scripts/prepare_logo.py path/to/banner.(png|webp)

Writes docs/_static/whisper_logo.png (the banner cropped to its content, 1000 px wide) and
docs/_static/favicon.png (the ringed planet, 64 x 64). Needs Pillow.
"""
import sys
from pathlib import Path

from PIL import Image

STATIC = Path(__file__).resolve().parents[1] / "_static"
im = Image.open(sys.argv[1]).convert("RGB")
x0, y0, x1, y1 = im.convert("L").point(lambda v: 255 if v > 40 else 0).getbbox()
pad = int(0.015 * im.width)
logo = im.crop((max(0, x0 - pad), max(0, y0 - pad), min(im.width, x1 + pad),
                min(im.height, y1 + pad)))
logo = logo.resize((1000, round(1000 * logo.height / logo.width)), Image.LANCZOS)
logo.save(STATIC / "whisper_logo.png", optimize=True)
# favicon: the planet, upper right of the banner (fractions of the full image)
w, h = im.size
side = int(0.15 * w)
cx, cy = int(0.885 * w), int(0.37 * h)
fav = im.crop((cx - side // 2, cy - side // 2, cx + side // 2, cy + side // 2))
fav.resize((64, 64), Image.LANCZOS).save(STATIC / "favicon.png", optimize=True)
print("wrote", STATIC / "whisper_logo.png", logo.size, "and", STATIC / "favicon.png")
