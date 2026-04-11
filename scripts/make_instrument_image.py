"""Generate a deterministic mock instrument display image for the demo.

Renders a 1024x768 PNG that looks like an analytical lab balance front panel:
LCD-style 7-segment numerical readout, parameter label, unit, spec range,
status LEDs. Gemma 4 reads it via the Instrument Reading tab and emits a
LIMS-ready JSON record.

We synthesize instead of downloading a stock photo so the demo never depends
on a fragile image URL or third-party CDN. Swap in real instrument footage
later by overwriting samples/balance-display.png with whatever you have.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def _font(size: int) -> ImageFont.ImageFont:
    """Best-effort font load. Falls back to PIL default if no system font is found."""
    candidates = [
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",  # macOS
        "/System/Library/Fonts/Menlo.ttc",                          # macOS
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", # Linux
        "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf",             # Linux variant
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_balance(out_path: Path) -> None:
    W, H = 1024, 768
    img = Image.new("RGB", (W, H), (40, 42, 48))  # dark instrument body
    draw = ImageDraw.Draw(img)

    # ---- Front bezel ----
    draw.rounded_rectangle([40, 40, W - 40, H - 40], radius=24,
                           outline=(180, 180, 185), width=4, fill=(58, 60, 68))

    # ---- Brand / model strip ----
    brand_font = _font(28)
    draw.text((80, 70), "PrecisionLab PL-2200", font=brand_font, fill=(220, 220, 225))
    draw.text((W - 240, 78), "Analytical Balance", font=_font(20), fill=(170, 170, 175))

    # ---- LCD display window ----
    lcd_box = [80, 140, W - 80, 380]
    draw.rounded_rectangle(lcd_box, radius=16, fill=(20, 60, 25), outline=(80, 80, 80), width=3)

    # 7-segment-ish readout (just a big monospaced number for legibility — Gemma reads this fine)
    lcd_font = _font(140)
    value_text = "250.34"
    bbox = draw.textbbox((0, 0), value_text, font=lcd_font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text(((W - tw) // 2, 165), value_text, font=lcd_font, fill=(120, 255, 140))

    # Unit
    unit_font = _font(56)
    draw.text((W - 180, 280), "mg", font=unit_font, fill=(120, 255, 140))

    # Stable indicator (the little circle that tells you the reading has settled)
    draw.ellipse([100, 350, 124, 374], fill=(120, 255, 140), outline=(160, 255, 180), width=2)
    draw.text((132, 348), "STABLE", font=_font(20), fill=(180, 240, 190))

    # ---- Parameter & spec strip ----
    label_font = _font(26)
    draw.text((80, 410), "Sample ID:  BATCH-2026-04-11-073", font=label_font, fill=(230, 230, 235))
    draw.text((80, 448), "Parameter:  Tablet weight",        font=label_font, fill=(230, 230, 235))
    draw.text((80, 486), "Spec range: 245.0 - 255.0 mg",     font=label_font, fill=(230, 230, 235))
    draw.text((80, 524), "Result:     IN SPEC",              font=label_font, fill=(140, 230, 160))

    # ---- Status LEDs ----
    led_y = 600
    for i, (label, color) in enumerate([
        ("POWER", (120, 255, 140)),
        ("CALIBRATED", (120, 255, 140)),
        ("DOOR CLOSED", (120, 255, 140)),
        ("USB", (120, 180, 255)),
    ]):
        x = 80 + i * 220
        draw.ellipse([x, led_y, x + 18, led_y + 18], fill=color, outline=(80, 80, 80), width=1)
        draw.text((x + 28, led_y - 2), label, font=_font(18), fill=(200, 200, 205))

    # ---- Footer (timestamp) ----
    draw.text((80, 690), "2026-04-11  08:42:17 UTC   Operator: PKT", font=_font(18), fill=(160, 160, 165))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, "PNG")
    print(f"wrote {out_path}  ({W}x{H})")


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("samples/balance-display.png")
    render_balance(out)


if __name__ == "__main__":
    main()
