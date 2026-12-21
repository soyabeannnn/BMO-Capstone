"""Make the square BMO app icon used by the desktop launcher and the window.

assets/BMO app icon.png is 1920x1080 with wide transparent margins, which
would show up tiny in an app menu. This trims it to the drawing, centres it
on a transparent square and saves assets/bmo_icon.png (256x256).

Re-run after changing the source picture:
    python tools/make_app_icon.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

SIZE = 256
MARGIN = 8  # px of breathing room around the drawing


def main() -> None:
    src = Image.open(config.APP_ICON_SOURCE).convert("RGBA")
    src = src.crop(src.getchannel("A").getbbox())
    inner = SIZE - 2 * MARGIN
    scale = inner / max(src.size)
    src = src.resize((round(src.width * scale), round(src.height * scale)), Image.LANCZOS)
    out = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    out.paste(src, ((SIZE - src.width) // 2, (SIZE - src.height) // 2), src)
    out.save(config.APP_ICON)
    print(f"wrote {config.APP_ICON} ({SIZE}x{SIZE})")


if __name__ == "__main__":
    main()
