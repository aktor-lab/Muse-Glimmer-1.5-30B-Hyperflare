#!/usr/bin/env python3
"""Deterministic 1280x640 banner and evergreen social-preview renderer
for Muse-Glimmer-1.5-30B on Hyperflare (EXL3 + DFlash-2).

Equal collaborators:
  - Lasse (@lasse_ai)
  - Niklas Lenz (@niklaslenz_ai)

Renders at 2x (2560x1280) using Pillow + vendored OFL Space Grotesk and
JetBrains Mono fonts, then LANCZOS-downsamples to exact 1280x640 optimized PNG.
Zero network calls. Zero personal GitHub usernames or private paths.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

W1, H1 = 1280, 640
SCALE = 2
W, H = W1 * SCALE, H1 * SCALE

FONT_DIR = Path(__file__).resolve().parents[1] / "assets" / "fonts"
FONT_SG_BOLD = FONT_DIR / "SpaceGrotesk-Bold.ttf"
FONT_SG_MED = FONT_DIR / "SpaceGrotesk-Medium.ttf"
FONT_SG_REG = FONT_DIR / "SpaceGrotesk-Regular.ttf"
FONT_MONO = FONT_DIR / "JetBrainsMono[wght].ttf"

SIGNAL_ORANGE = (255, 77, 0, 255)      # #FF4D00
ACCENT_COBALT = (29, 99, 255, 255)     # #1D63FF
ACCENT_AZURE = (96, 165, 250, 255)     # #60A5FA
SUBTITLE_BLUE = (169, 209, 255, 255)   # #A9D1FF
EYEBROW_BLUE = (143, 184, 232, 255)    # #8FB8E8
PILL_TEXT = (214, 232, 255, 255)       # #D6E8FF
CREDIT_TEXT = (235, 243, 255, 255)     # #EBF3FF
WHITE = (255, 255, 255, 255)
MUTED_CARD = (176, 202, 236, 255)

_PRIVATE_PATTERNS = (
    re.compile(r"\b100\.(?:\d{1,3})\.(?:\d{1,3})\.(?:\d{1,3})\b"),
    re.compile(r"\b192\.168\.(?:\d{1,3})\.(?:\d{1,3})\b"),
    re.compile(r"/(?:home|mnt|Users|scratch|data)/"),
    re.compile(r"github\.com/"),
)


def _font(path: Path, px_1x: int, weight: int | None = None) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(path), px_1x * SCALE)
    if weight is not None:
        try:
            f.set_variation_by_axes([weight])
        except Exception:
            pass
    return f


def _check_clean_text(strings: list[str]) -> None:
    for s in strings:
        for pat in _PRIVATE_PATTERNS:
            if pat.search(s):
                raise ValueError(f"Refusing private/internal token in image text: {s!r}")


def _cover_crop(img: Image.Image, tw: int, th: int) -> Image.Image:
    sw, sh = img.size
    target_ratio = tw / th
    src_ratio = sw / sh
    if src_ratio > target_ratio:
        nw = int(sh * target_ratio)
        left = (sw - nw) // 2
        img = img.crop((left, 0, left + nw, sh))
    elif src_ratio < target_ratio:
        nh = int(sw / target_ratio)
        top = (sh - nh) // 2
        img = img.crop((0, top, sw, top + nh))
    return img.resize((tw, th), Image.Resampling.LANCZOS)


def _apply_left_obsidian_scrim(base: Image.Image) -> Image.Image:
    """Apply smooth left-side midnight obsidian contrast scrim so the right-side
    cobalt glass sculpture shines brightly while left-62% text stays ultra-crisp."""
    scrim = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    px = scrim.load()
    x_full = 1420  # 2x coords (~55.5% of width)
    x_zero = 1920  # 2x coords (~75% of width)
    for x in range(W):
        if x <= x_full:
            alpha = 232
        elif x >= x_zero:
            alpha = 0
        else:
            t = (x - x_full) / (x_zero - x_full)
            # Smoothstep fade
            s = t * t * (3.0 - 2.0 * t)
            alpha = int(round(232 * (1.0 - s)))
        col = (6, 10, 19, alpha)
        for y in range(H):
            px[x, y] = col
    return Image.alpha_composite(base, scrim)


def _draw_infinity_glyph(draw: ImageDraw.ImageDraw, cx: float, cy: float, rx: float, ry: float, stroke: int) -> None:
    """Draw a crisp two-lobe Meta-inspired sapphire-to-cyan infinity glyph."""
    import math

    pts = []
    steps = 120
    for i in range(steps + 1):
        t = (2.0 * math.pi * i) / steps
        denom = 1.0 + math.sin(t) ** 2
        x = cx + (rx * math.cos(t)) / denom
        y = cy + (ry * math.sin(t) * math.cos(t)) / denom
        pts.append((x, y))
    for i in range(len(pts) - 1):
        t = i / (len(pts) - 1)
        # Smooth gradient from electric cobalt (#2563EB) to luminous ice-cyan (#7DD3FC)
        r = int(37 + (125 - 37) * abs(math.sin(t * math.pi)))
        g = int(99 + (211 - 99) * abs(math.sin(t * math.pi)))
        b = int(235 + (252 - 235) * abs(math.sin(t * math.pi)))
        draw.line([pts[i], pts[i + 1]], fill=(r, g, b, 255), width=stroke, joint="curve")


def _rounded_rect(
    overlay: Image.Image,
    box_1x: tuple[int, int, int, int],
    radius_1x: int,
    fill: tuple[int, int, int, int],
    outline: tuple[int, int, int, int],
    width_1x: float = 1.0,
) -> None:
    d = ImageDraw.Draw(overlay)
    x0, y0, x1, y1 = [v * SCALE for v in box_1x]
    d.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=radius_1x * SCALE,
        fill=fill,
        outline=outline,
        width=max(1, int(round(width_1x * SCALE))),
    )


def _draw_top_pills(canvas: Image.Image, left_label: str) -> None:
    d = ImageDraw.Draw(canvas)
    f_left = _font(FONT_MONO, 14, weight=600)
    f_right = _font(FONT_SG_MED, 15)

    pill_y0, pill_y1 = 36, 76
    pill_h = pill_y1 - pill_y0
    fill = (10, 20, 42, 204)
    outline = (96, 165, 250, 96)

    # Left pill with infinity glyph
    bbox_l = d.textbbox((0, 0), left_label, font=f_left)
    tw_l = (bbox_l[2] - bbox_l[0]) / SCALE
    left_x0 = 56
    left_x1 = int(left_x0 + 18 + 30 + 10 + tw_l + 18)
    _rounded_rect(canvas, (left_x0, pill_y0, left_x1, pill_y1), 20, fill, outline, 1.0)
    d = ImageDraw.Draw(canvas)
    _draw_infinity_glyph(d, (left_x0 + 30) * SCALE, ((pill_y0 + pill_y1) / 2) * SCALE, 12.5 * SCALE, 11.5 * SCALE, 3 * SCALE)
    th_l = bbox_l[3] - bbox_l[1]
    d.text(
        ((left_x0 + 52) * SCALE, ((pill_y0 + pill_y1) * SCALE - th_l) / 2 - bbox_l[1]),
        left_label,
        font=f_left,
        fill=PILL_TEXT,
    )

    # Right pill with equal co-authors
    credit = "Lasse (@lasse_ai) · Niklas Lenz (@niklaslenz_ai)"
    bbox_r = d.textbbox((0, 0), credit, font=f_right)
    tw_r = (bbox_r[2] - bbox_r[0]) / SCALE
    right_x1 = 1224
    right_x0 = int(right_x1 - tw_r - 36)
    _rounded_rect(canvas, (right_x0, pill_y0, right_x1, pill_y1), 20, fill, outline, 1.0)
    d = ImageDraw.Draw(canvas)
    th_r = bbox_r[3] - bbox_r[1]
    d.text(
        ((right_x0 + 18) * SCALE, ((pill_y0 + pill_y1) * SCALE - th_r) / 2 - bbox_r[1]),
        credit,
        font=f_right,
        fill=CREDIT_TEXT,
    )


def _draw_headline_and_sub(
    canvas: Image.Image,
    title: str,
    subtitle: str,
    accent_pill: str,
    *,
    subtitle_is_hero_stat: bool = False,
) -> None:
    d = ImageDraw.Draw(canvas)
    max_title_w = 700 * SCALE
    size = 58
    f_title = _font(FONT_SG_BOLD, size)
    while size >= 40 and d.textlength(title, font=f_title) > max_title_w:
        size -= 2
        f_title = _font(FONT_SG_BOLD, size)
    d.text((56 * SCALE, 126 * SCALE), title, font=f_title, fill=WHITE)

    y_sub = 212
    if subtitle_is_hero_stat:
        parts = subtitle.split(" ", 1)
        f_num = _font(FONT_SG_BOLD, 44)
        f_unit = _font(FONT_SG_MED, 26)
        w_num = d.textlength(parts[0], font=f_num)
        d.text((56 * SCALE, (y_sub - 6) * SCALE), parts[0], font=f_num, fill=WHITE)
        sub_end = 56 * SCALE + w_num
        if len(parts) > 1:
            unit = " " + parts[1]
            d.text((sub_end, (y_sub + 8) * SCALE), unit, font=f_unit, fill=SUBTITLE_BLUE)
            sub_end += d.textlength(unit, font=f_unit)
    else:
        f_sub = _font(FONT_SG_MED, 29)
        d.text((56 * SCALE, y_sub * SCALE), subtitle, font=f_sub, fill=SUBTITLE_BLUE)
        sub_end = 56 * SCALE + d.textlength(subtitle, font=f_sub)

    f_pill = _font(FONT_MONO, 15, weight=700)
    bp = d.textbbox((0, 0), accent_pill, font=f_pill)
    pw_1x = (bp[2] - bp[0]) / SCALE + 30
    px0 = int(sub_end / SCALE + 16)
    py0, py1 = y_sub + 1, y_sub + 37
    # Subtle glow behind accent pill
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.rounded_rectangle(
        [(px0 - 2) * SCALE, (py0 - 2) * SCALE, (px0 + pw_1x + 2) * SCALE, (py1 + 2) * SCALE],
        radius=20 * SCALE,
        fill=(29, 99, 255, 85),
    )
    glow = glow.filter(ImageFilter.GaussianBlur(radius=8 * SCALE))
    canvas.alpha_composite(glow)
    _rounded_rect(canvas, (px0, py0, int(px0 + pw_1x), py1), 18, ACCENT_COBALT, (125, 211, 252, 130), 1.0)
    d = ImageDraw.Draw(canvas)
    ph = bp[3] - bp[1]
    d.text(
        ((px0 + 15) * SCALE, ((py0 + py1) * SCALE - ph) / 2 - bp[1]),
        accent_pill,
        font=f_pill,
        fill=WHITE,
    )


def _draw_card(
    canvas: Image.Image,
    box_1x: tuple[int, int, int, int],
    heading: str,
    sub: str,
    *,
    heading_size: int = 21,
    sub_size: int = 14,
) -> None:
    _rounded_rect(
        canvas,
        box_1x,
        16,
        fill=(10, 20, 42, 204),
        outline=(96, 165, 250, 77),
        width_1x=1.0,
    )
    d = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = box_1x
    f_h = _font(FONT_SG_BOLD, heading_size)
    f_s = _font(FONT_SG_REG, sub_size)
    max_w = (x1 - x0 - 32) * SCALE
    while heading_size >= 16 and d.textlength(heading, font=f_h) > max_w:
        heading_size -= 1
        f_h = _font(FONT_SG_BOLD, heading_size)
    d.text(((x0 + 18) * SCALE, (y0 + 22) * SCALE), heading, font=f_h, fill=WHITE)
    d.text(((x0 + 18) * SCALE, (y0 + 58) * SCALE), sub, font=f_s, fill=MUTED_CARD)


def render_social_preview(backdrop_path: Path, out_path: Path) -> None:
    eyebrow = "SUPPORTED NVIDIA BLACKWELL GPUS · 16 GB TO 96 GB + ARM64"
    strings = [
        "META AI · HYPERFLARE EXL3",
        "Lasse (@lasse_ai) · Niklas Lenz (@niklaslenz_ai)",
        "Muse-Glimmer-1.5-30B",
        "Hyperflare EXL3 Serving Kit",
        "DFlash-2 + Vision",
        eyebrow,
        "RTX 5090", "32 GB · 4.0-6.0 bpw",
        "RTX PRO 6000", "96 GB · Full EXL3 Ladder",
        "RTX PRO 4500", "32 GB · Workstation",
        "RTX 5060 Ti · 5070 Ti · 5080", "16 GB Consumer · 3.0-3.5 bpw",
        "DGX Spark GB10", "121 GiB · sm_121 Arm64",
    ]
    _check_clean_text(strings)

    bg = _cover_crop(Image.open(backdrop_path).convert("RGBA"), W, H)
    canvas = _apply_left_obsidian_scrim(bg)

    _draw_top_pills(canvas, "META AI · HYPERFLARE EXL3")
    _draw_headline_and_sub(
        canvas,
        "Muse-Glimmer-1.5-30B",
        "Hyperflare EXL3 Serving Kit",
        "DFlash-2 + Vision",
    )

    # Eyebrow with surgical Signal Orange square
    d = ImageDraw.Draw(canvas)
    d.rectangle([56 * SCALE, 281 * SCALE, 64 * SCALE, 289 * SCALE], fill=SIGNAL_ORANGE)
    f_eye = _font(FONT_MONO, 12, weight=600)
    d.text((73 * SCALE, 277 * SCALE), eyebrow, font=f_eye, fill=EYEBROW_BLUE)

    # Row 1: 3 cards (y=308..412, x=56..747)
    _draw_card(canvas, (56, 308, 277, 412), "RTX 5090", "32 GB · 4.0-6.0 bpw")
    _draw_card(canvas, (291, 308, 512, 412), "RTX PRO 6000", "96 GB · Full EXL3 Ladder")
    _draw_card(canvas, (526, 308, 747, 412), "RTX PRO 4500", "32 GB · Workstation")

    # Row 2: 2 cards (y=426..530, strictly <= 548px X safe clearance!)
    _draw_card(canvas, (56, 426, 442, 530), "RTX 5060 Ti · 5070 Ti · 5080", "16 GB Consumer · 3.0-3.5 bpw")
    _draw_card(canvas, (456, 426, 747, 530), "DGX Spark GB10", "121 GiB · sm_121 Arm64")

    final = canvas.resize((W1, H1), Image.Resampling.LANCZOS).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final.save(out_path, format="PNG", optimize=True)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"WROTE {out_path} ({W1}x{H1}, {size_kb:.1f} KiB)")


def render_preview_banner(backdrop_path: Path, pin_path: Path, out_path: Path) -> None:
    pin: dict[str, Any] = json.loads(pin_path.read_text(encoding="utf-8"))
    banner = (pin.get("receipts") or {}).get("banner") or {}
    title = str(pin.get("model_title") or "Muse-Glimmer-1.5-30B")
    hero_stat = str(banner.get("hero_stat") or "EXL3 Verified")
    hero_pill = str(banner.get("hero_pill") or "4.0 bpw · DFlash-2")
    cards = list(banner.get("cards") or [
        {"headline": "KL 0.0265", "subline": "4.0 bpw · 95.4% top-1"},
        {"headline": "KL 0.0139", "subline": "5.0 bpw · 96.8% top-1"},
        {"headline": "BF16 Vision", "subline": "809/809 exact via -vb 16"},
    ])[:3]
    pills = list(banner.get("pills") or ["PRO 6000", "RTX 5090", "PRO 4500", "16 GB", "DGX SPARK"])[:5]

    strings = [title, hero_stat, hero_pill] + [c["headline"] for c in cards] + [c["subline"] for c in cards] + pills
    _check_clean_text(strings)

    bg = _cover_crop(Image.open(backdrop_path).convert("RGBA"), W, H)
    canvas = _apply_left_obsidian_scrim(bg)
    _draw_top_pills(canvas, "META AI · HYPERFLARE EXL3")
    _draw_headline_and_sub(canvas, title, hero_stat, hero_pill, subtitle_is_hero_stat=True)

    # 3 verified metric cards (y=298..438)
    cw, gap, x = 221, 14, 56
    for c in cards:
        _draw_card(canvas, (x, 298, x + cw, 438), str(c["headline"]), str(c["subline"]), heading_size=26, sub_size=14)
        x += cw + gap

    # Hardware pill strip (y=486..526, strictly <= 565px)
    d = ImageDraw.Draw(canvas)
    f_hw = _font(FONT_MONO, 12, weight=600)
    px = 56
    for label in pills:
        bb = d.textbbox((0, 0), label, font=f_hw)
        pw = int((bb[2] - bb[0]) / SCALE + 28)
        _rounded_rect(canvas, (px, 486, px + pw, 524), 19, (10, 20, 42, 204), (96, 165, 250, 88), 1.0)
        d = ImageDraw.Draw(canvas)
        th = bb[3] - bb[1]
        d.text(((px + 14) * SCALE, ((486 + 524) * SCALE - th) / 2 - bb[1]), label, font=f_hw, fill=PILL_TEXT)
        px += pw + 12

    final = canvas.resize((W1, H1), Image.Resampling.LANCZOS).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final.save(out_path, format="PNG", optimize=True)
    size_kb = out_path.stat().st_size / 1024.0
    print(f"WROTE {out_path} ({W1}x{H1}, {size_kb:.1f} KiB)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Render Muse-Glimmer-1.5-30B Hyperflare 1280x640 banners")
    ap.add_argument("--mode", choices=("social-preview", "preview-banner"), required=True)
    ap.add_argument("--backdrop", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pin", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "social-preview":
        render_social_preview(args.backdrop, args.out)
    else:
        if args.pin is None:
            ap.error("--pin is required for --mode preview-banner")
        render_preview_banner(args.backdrop, args.pin, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
