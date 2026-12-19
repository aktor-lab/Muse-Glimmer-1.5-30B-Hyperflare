#!/usr/bin/env python3
"""Deterministic 1280x640 frosted-glass (v4_glass) banner and social-preview
renderer for Muse-Glimmer-1.5-30B on Hyperflare (EXL3 + DFlash-2).

Equal collaborators:
  - Lasse (@lasse_ai)
  - Niklas Lenz (@niklaslenz_ai)

Renders at 2x (2560x1280) using Pillow with real backdrop-blurred frosted
glassmorphism panes, specular rim highlights, and LANCZOS downsampling to
exact 1280x640 optimized PNG (< 1 MB).
Zero network calls. Zero personal GitHub usernames or private paths.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

W1, H1 = 1280, 640
SCALE = 2
W, H = W1 * SCALE, H1 * SCALE

SIGNAL_ORANGE = (255, 77, 0, 255)
ACCENT_COBALT = (29, 99, 255, 255)
SUBTITLE_BLUE = (178, 216, 255, 255)
EYEBROW_BLUE = (150, 192, 240, 255)
PILL_TEXT = (224, 238, 255, 255)
CREDIT_TEXT = (238, 245, 255, 255)
WHITE = (255, 255, 255, 255)
MUTED_CARD = (188, 214, 246, 255)

_PRIVATE_PATTERNS = (
    re.compile(r"\b100\.(?:\d{1,3})\.(?:\d{1,3})\.(?:\d{1,3})\b"),
    re.compile(r"\b192\.168\.(?:\d{1,3})\.(?:\d{1,3})\b"),
    re.compile(r"/(?:home|mnt|Users|scratch|data)/"),
    re.compile(r"github\.com/"),
    re.compile(r"\bMax" + r"rio9\b"),
)

_FONT_CANDIDATES: dict[str, tuple[str, ...]] = {
    "sg_bold": ("SpaceGrotesk-Bold.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"),
    "sg_med": ("SpaceGrotesk-Medium.ttf", "SpaceGrotesk-Regular.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"),
    "sg_reg": ("SpaceGrotesk-Regular.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"),
    "mono": ("JetBrainsMono[wght].ttf", "JetBrainsMono-Bold.ttf", "DejaVuSansMono-Bold.ttf", "DejaVuSansMono.ttf", "LiberationMono-Bold.ttf", "LiberationMono-Regular.ttf"),
}


def _candidate_font_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get("BRAND_KIT_FONT_DIR")
    if env_dir:
        dirs.append(Path(env_dir))
    dirs.append(Path(__file__).resolve().parents[1] / "assets" / "fonts")
    dirs.extend(
        [
            Path("/usr/share/fonts/truetype/space-grotesk"),
            Path("/usr/share/fonts/truetype/jetbrains-mono"),
            Path("/usr/share/fonts/truetype/dejavu"),
            Path("/usr/share/fonts/truetype/liberation"),
            Path("/usr/share/fonts"),
        ]
    )
    return dirs


def _resolve_font(role: str) -> Path:
    names = _FONT_CANDIDATES[role]
    for directory in _candidate_font_dirs():
        if not directory.is_dir():
            continue
        for name in names:
            path = directory / name
            if path.is_file():
                return path
    raise FileNotFoundError(
        f"Could not locate font for role {role!r} (tried {names}). "
        "Set BRAND_KIT_FONT_DIR or vendor fonts under assets/fonts/."
    )


def _font(role: str, px_1x: int, weight: int | None = None) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(_resolve_font(role)), px_1x * SCALE)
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


def _radial_orb(
    w: int,
    h: int,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    rgb: tuple[int, int, int],
    max_alpha: int,
) -> Image.Image:
    # Draw downscaled then upsample smoothly for instant soft volumetric glow
    dw, dh = w // 8, h // 8
    orb = Image.new("RGBA", (dw, dh), (0, 0, 0, 0))
    px = orb.load()
    dcx, dcy, drx, dry = cx / 8.0, cy / 8.0, rx / 8.0, ry / 8.0
    r, g, b = rgb
    for y in range(dh):
        dy = (y - dcy) / dry
        dy2 = dy * dy
        if dy2 >= 1.0:
            continue
        for x in range(dw):
            dx = (x - dcx) / drx
            d2 = dx * dx + dy2
            if d2 < 1.0:
                falloff = (1.0 - d2) ** 2.4
                px[x, y] = (r, g, b, int(max_alpha * falloff))
    return orb.resize((w, h), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(radius=14 * SCALE))


def _build_ambient_canvas(backdrop_path: Path) -> Image.Image:
    base = _cover_crop(Image.open(backdrop_path).convert("RGBA"), W, H)
    # Subtle refractive sapphire-cyan light field purely on the left glass zone
    # so frosted glass panes refract luminous cobalt/cyan depth while the right
    # character stays cleanly framed on dark obsidian.
    orb1 = _radial_orb(W, H, 310 * SCALE, 395 * SCALE, 380 * SCALE, 230 * SCALE, (37, 99, 235), 92)
    orb2 = _radial_orb(W, H, 610 * SCALE, 455 * SCALE, 280 * SCALE, 185 * SCALE, (56, 189, 248), 72)
    orb3 = _radial_orb(W, H, 150 * SCALE, 240 * SCALE, 240 * SCALE, 150 * SCALE, (99, 102, 241), 42)
    # Clip subtle ambient glow so it fades completely before the right subject (x=680..855)
    mask = Image.new("L", (W, H), 255)
    mpx = mask.load()
    x0, x1 = 680 * SCALE, 855 * SCALE
    for x in range(W):
        if x <= x0:
            continue
        a = 0 if x >= x1 else int(255 * (1.0 - ((x - x0) / (x1 - x0))) ** 1.7)
        for y in range(H):
            mpx[x, y] = a
    glow = Image.alpha_composite(Image.alpha_composite(orb1, orb2), orb3)
    gr, gg, gb, ga = glow.split()
    ga = ImageChops.multiply(ga, mask)
    glow = Image.merge("RGBA", (gr, gg, gb, ga))
    return Image.alpha_composite(base, glow)


def _draw_infinity_glyph(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    stroke: int,
) -> None:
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
        s = abs(math.sin(t * math.pi))
        r = int(37 + (125 - 37) * s)
        g = int(99 + (211 - 99) * s)
        b = int(235 + (252 - 235) * s)
        draw.line([pts[i], pts[i + 1]], fill=(r, g, b, 255), width=stroke, joint="curve")


def _make_rounded_mask(w: int, h: int, r: int) -> Image.Image:
    # 2x supersampled mask for silky anti-aliased glass edges
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=r, fill=255)
    return m


def _draw_glass_pane(
    canvas: Image.Image,
    box_1x: tuple[int, int, int, int],
    radius_1x: int = 18,
    *,
    blur_radius_1x: int = 20,
    frost_tint: float = 1.0,
    is_pill: bool = False,
) -> None:
    x0, y0, x1, y1 = [v * SCALE for v in box_1x]
    pw, ph = x1 - x0, y1 - y0
    rad = radius_1x * SCALE

    # 1. Floating soft ambient shadow underneath pane
    pad = 24 * SCALE
    shadow = Image.new("RGBA", (pw + 2 * pad, ph + 2 * pad), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.rounded_rectangle(
        [pad, pad + 6 * SCALE, pad + pw - 1, pad + ph + 5 * SCALE],
        radius=rad,
        fill=(0, 3, 12, 130 if not is_pill else 90),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=(12 if not is_pill else 7) * SCALE))
    canvas.alpha_composite(shadow, (x0 - pad, y0 - pad))

    # 2. Real frosted backdrop blur sampled directly from canvas behind pane
    bx0, by0 = max(0, x0 - pad), max(0, y0 - pad)
    bx1, by1 = min(W, x1 + pad), min(H, y1 + pad)
    region = canvas.crop((bx0, by0, bx1, by1)).filter(ImageFilter.GaussianBlur(radius=blur_radius_1x * SCALE))
    crop = region.crop((x0 - bx0, y0 - by0, x1 - bx0, y1 - by0)).convert("RGBA")

    # 3. Frosted smoked-sapphire translucent body gradient (brighter top -> deeper bottom)
    grad = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    gpx = grad.load()
    for y in range(ph):
        ty = y / max(1, ph - 1)
        base_r = int(28 + (10 - 28) * ty)
        base_g = int(52 + (20 - 52) * ty)
        base_b = int(98 + (48 - 98) * ty)
        base_a = int((122 + (160 - 122) * ty) * frost_tint)
        if is_pill:
            base_a = int((96 + (134 - 96) * ty) * frost_tint)
        top_sheen = max(0.0, 1.0 - ty * 4.2)
        if top_sheen > 0:
            base_r = int(base_r + 95 * top_sheen)
            base_g = int(base_g + 115 * top_sheen)
            base_b = int(base_b + 130 * top_sheen)
            base_a = min(215, int(base_a + 32 * top_sheen))
        for x in range(pw):
            tx = x / max(1, pw - 1)
            diag = tx * 0.55 + ty * 0.9
            sheen = 0.0
            if 0.04 < diag < 0.42:
                sheen = math.sin(((diag - 0.04) / 0.38) * math.pi) * 0.16
            if sheen > 0:
                rr = min(255, int(base_r + 210 * sheen))
                gg = min(255, int(base_g + 230 * sheen))
                bb = min(255, int(base_b + 255 * sheen))
                aa = min(225, int(base_a + 34 * sheen))
                gpx[x, y] = (rr, gg, bb, aa)
            else:
                gpx[x, y] = (min(255, base_r), min(255, base_g), min(255, base_b), min(225, base_a))

    pane = Image.alpha_composite(crop, grad)

    # 4. Clip frosted pane cleanly to rounded rect
    rmask = _make_rounded_mask(pw, ph, rad)
    pr, pg, pb, pa = pane.split()
    pa = ImageChops.multiply(pa, rmask)
    pane = Image.merge("RGBA", (pr, pg, pb, pa))
    canvas.alpha_composite(pane, (x0, y0))

    # 5. Gradient specular glass rim border (luminous ice-blue top-left -> subtle cobalt bottom-right)
    bmask_outer = _make_rounded_mask(pw, ph, rad)
    bmask_inner = Image.new("L", (pw, ph), 0)
    bw = max(2, int(round(1.25 * SCALE)))
    ImageDraw.Draw(bmask_inner).rounded_rectangle(
        [bw, bw, pw - 1 - bw, ph - 1 - bw],
        radius=max(1, rad - bw),
        fill=255,
    )
    ring_mask = ImageChops.subtract(bmask_outer, bmask_inner)
    border = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    bpx = border.load()
    for y in range(ph):
        ty = y / max(1, ph - 1)
        for x in range(pw):
            if ring_mask.getpixel((x, y)) == 0:
                continue
            tx = x / max(1, pw - 1)
            spec = max(0.0, 1.0 - (tx * 0.45 + ty * 0.78))
            r = int(72 + 158 * (spec ** 1.4))
            g = int(128 + 118 * (spec ** 1.3))
            b = int(218 + 37 * spec)
            a = int(68 + 155 * (spec ** 1.35))
            bpx[x, y] = (r, g, b, a)
    canvas.alpha_composite(border, (x0, y0))

    # 6. Razor-sharp tapered top-edge specular hairline glint
    glint = Image.new("RGBA", (pw, 4 * SCALE), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glint)
    gx0 = rad // 2 + 6 * SCALE
    gx1 = pw - rad // 2 - 6 * SCALE
    if gx1 > gx0 + 10:
        span = gx1 - gx0
        for x in range(gx0, gx1):
            u = (x - gx0) / span
            peak = math.sin(u * math.pi) ** 1.6
            a = int(185 * peak)
            gd.line([(x, SCALE), (x, 2 * SCALE)], fill=(230, 246, 255, a))
        canvas.alpha_composite(glint, (x0, y0))


def _draw_top_pills(canvas: Image.Image, left_label: str) -> None:
    d = ImageDraw.Draw(canvas)
    f_left = _font("mono", 14, weight=600)
    f_right = _font("sg_med", 15)

    pill_y0, pill_y1 = 36, 76
    bbox_l = d.textbbox((0, 0), left_label, font=f_left)
    tw_l = (bbox_l[2] - bbox_l[0]) / SCALE
    left_x0 = 56
    left_x1 = int(left_x0 + 18 + 30 + 10 + tw_l + 18)
    _draw_glass_pane(canvas, (left_x0, pill_y0, left_x1, pill_y1), 20, blur_radius_1x=14, is_pill=True)
    d = ImageDraw.Draw(canvas)
    _draw_infinity_glyph(d, (left_x0 + 30) * SCALE, ((pill_y0 + pill_y1) / 2) * SCALE, 12.5 * SCALE, 11.5 * SCALE, 3 * SCALE)
    th_l = bbox_l[3] - bbox_l[1]
    d.text(
        ((left_x0 + 52) * SCALE, ((pill_y0 + pill_y1) * SCALE - th_l) / 2 - bbox_l[1]),
        left_label,
        font=f_left,
        fill=PILL_TEXT,
    )

    credit = "Lasse (@lasse_ai) · Niklas Lenz (@niklaslenz_ai)"
    bbox_r = d.textbbox((0, 0), credit, font=f_right)
    tw_r = (bbox_r[2] - bbox_r[0]) / SCALE
    right_x1 = 1224
    right_x0 = int(right_x1 - tw_r - 36)
    _draw_glass_pane(canvas, (right_x0, pill_y0, right_x1, pill_y1), 20, blur_radius_1x=14, is_pill=True)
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
    f_title = _font("sg_bold", size)
    while size >= 40 and d.textlength(title, font=f_title) > max_title_w:
        size -= 2
        f_title = _font("sg_bold", size)
    d.text((56 * SCALE, 126 * SCALE), title, font=f_title, fill=WHITE)

    y_sub = 212
    if subtitle_is_hero_stat:
        parts = subtitle.split(" ", 1)
        f_num = _font("sg_bold", 44)
        f_unit = _font("sg_med", 26)
        w_num = d.textlength(parts[0], font=f_num)
        d.text((56 * SCALE, (y_sub - 6) * SCALE), parts[0], font=f_num, fill=WHITE)
        sub_end = 56 * SCALE + w_num
        if len(parts) > 1:
            unit = " " + parts[1]
            d.text((sub_end, (y_sub + 8) * SCALE), unit, font=f_unit, fill=SUBTITLE_BLUE)
            sub_end += d.textlength(unit, font=f_unit)
    else:
        f_sub = _font("sg_med", 29)
        d.text((56 * SCALE, y_sub * SCALE), subtitle, font=f_sub, fill=SUBTITLE_BLUE)
        sub_end = 56 * SCALE + d.textlength(subtitle, font=f_sub)

    f_pill = _font("mono", 15, weight=700)
    bp = d.textbbox((0, 0), accent_pill, font=f_pill)
    pw_1x = (bp[2] - bp[0]) / SCALE + 30
    px0 = int(sub_end / SCALE + 16)
    py0, py1 = y_sub + 1, y_sub + 37

    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(glow).rounded_rectangle(
        [(px0 - 2) * SCALE, (py0 - 2) * SCALE, (px0 + pw_1x + 2) * SCALE, (py1 + 2) * SCALE],
        radius=20 * SCALE,
        fill=(29, 99, 255, 110),
    )
    glow = glow.filter(ImageFilter.GaussianBlur(radius=9 * SCALE))
    canvas.alpha_composite(glow)

    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle(
        [px0 * SCALE, py0 * SCALE, int(px0 + pw_1x) * SCALE, py1 * SCALE],
        radius=18 * SCALE,
        fill=ACCENT_COBALT,
        outline=(165, 224, 255, 175),
        width=max(1, int(1.1 * SCALE)),
    )
    # Crisp top glint inside cobalt pill
    d.line(
        [(px0 + 18) * SCALE, (py0 + 2) * SCALE, (int(px0 + pw_1x) - 18) * SCALE, (py0 + 2) * SCALE],
        fill=(230, 246, 255, 155),
        width=max(1, SCALE),
    )
    ph = bp[3] - bp[1]
    d.text(((px0 + 15) * SCALE, ((py0 + py1) * SCALE - ph) / 2 - bp[1]), accent_pill, font=f_pill, fill=WHITE)


def _draw_card(
    canvas: Image.Image,
    box_1x: tuple[int, int, int, int],
    heading: str,
    sub: str,
    *,
    label: str | None = None,
    meta: str | None = None,
    heading_size: int = 21,
    sub_size: int = 14,
    accent_rgb: tuple[int, int, int] = (96, 165, 250),
) -> None:
    _draw_glass_pane(canvas, box_1x, 18, blur_radius_1x=22)
    d = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = box_1x
    pad_x = 16
    max_w = (x1 - x0 - 2 * pad_x) * SCALE
    # Tiny crisp glowing accent indicator bar at top-left inside pane
    d.rounded_rectangle(
        [(x0 + pad_x) * SCALE, (y0 + 13) * SCALE, (x0 + pad_x + 22) * SCALE, (y0 + 16) * SCALE],
        radius=2 * SCALE,
        fill=(accent_rgb[0], accent_rgb[1], accent_rgb[2], 225),
    )
    if label:
        f_lbl = _font("mono", 10, weight=700)
        ls = 10
        while ls >= 8 and d.textlength(label, font=f_lbl) > max_w:
            ls -= 1
            f_lbl = _font("mono", ls, weight=700)
        d.text(((x0 + pad_x) * SCALE, (y0 + 24) * SCALE), label, font=f_lbl, fill=EYEBROW_BLUE)
        hy = y0 + 44
    else:
        hy = y0 + 28

    hs = heading_size
    f_h = _font("sg_bold", hs)
    while hs >= 16 and d.textlength(heading, font=f_h) > max_w:
        hs -= 1
        f_h = _font("sg_bold", hs)
    d.text(((x0 + pad_x) * SCALE, hy * SCALE), heading, font=f_h, fill=WHITE)

    if meta:
        ms = 12
        f_m = _font("sg_med", ms)
        while ms >= 9 and d.textlength(meta, font=f_m) > max_w:
            ms -= 1
            f_m = _font("sg_med", ms)
        d.text(((x0 + pad_x) * SCALE, (hy + 34) * SCALE), meta, font=f_m, fill=SUBTITLE_BLUE)
        div_y = y1 - 40
        d.line(
            [((x0 + pad_x) * SCALE, div_y * SCALE), ((x1 - pad_x) * SCALE, div_y * SCALE)],
            fill=(165, 210, 255, 48),
            width=max(1, SCALE),
        )
        ss = sub_size
        f_s = _font("sg_reg", ss)
        while ss >= 9 and d.textlength(sub, font=f_s) > max_w:
            ss -= 1
            f_s = _font("sg_reg", ss)
        d.text(((x0 + pad_x) * SCALE, (div_y + 11) * SCALE), sub, font=f_s, fill=MUTED_CARD)
    else:
        ss = sub_size
        f_s = _font("sg_reg", ss)
        while ss >= 10 and d.textlength(sub, font=f_s) > max_w:
            ss -= 1
            f_s = _font("sg_reg", ss)
        d.text(((x0 + pad_x) * SCALE, (y0 + 64) * SCALE), sub, font=f_s, fill=MUTED_CARD)


def render_social_preview(backdrop_path: Path, out_path: Path) -> None:
    eyebrow = "SUPPORTED NVIDIA BLACKWELL GPUS · 16 GB TO 96 GB + ARM64"
    _check_clean_text(
        [
            "META AI · HYPERFLARE EXL3",
            "Lasse (@lasse_ai) · Niklas Lenz (@niklaslenz_ai)",
            "Muse-Glimmer-1.5-30B",
            "Hyperflare EXL3 Serving Kit",
            "DFlash-2 + Vision",
            eyebrow,
            "RTX 5090", "32 GB · 4.0 bpw Verified",
            "RTX PRO 6000", "96 GB · Full EXL3 Ladder",
            "RTX PRO 4500", "32 GB · 3.0-6.0 bpw",
            "RTX 5060 Ti · 5070 Ti · 5080", "16 GB · 3.0 bpw (13.68 GiB -vb 6)",
            "DGX Spark GB10", "121 GiB · 3.0-6.0 bpw Arm64",
        ]
    )

    canvas = _build_ambient_canvas(backdrop_path)
    _draw_top_pills(canvas, "META AI · HYPERFLARE EXL3")
    _draw_headline_and_sub(
        canvas,
        "Muse-Glimmer-1.5-30B",
        "Hyperflare EXL3 Serving Kit",
        "DFlash-2 + Vision",
    )

    d = ImageDraw.Draw(canvas)
    d.rectangle([56 * SCALE, 281 * SCALE, 64 * SCALE, 289 * SCALE], fill=SIGNAL_ORANGE)
    d.text((73 * SCALE, 277 * SCALE), eyebrow, font=_font("mono", 12, weight=600), fill=EYEBROW_BLUE)

    # Row 1: 3 frosted glass cards (y=308..412, x=56..747)
    _draw_card(canvas, (56, 308, 277, 412), "RTX 5090", "32 GB · 4.0 bpw Verified", accent_rgb=(96, 165, 250))
    _draw_card(canvas, (291, 308, 512, 412), "RTX PRO 6000", "96 GB · Full EXL3 Ladder", accent_rgb=(56, 189, 248))
    _draw_card(canvas, (526, 308, 747, 412), "RTX PRO 4500", "32 GB · 3.0-6.0 bpw", accent_rgb=(129, 140, 248))

    # Row 2: 2 frosted glass cards (y=426..530, <= 548px X safe clearance)
    _draw_card(
        canvas,
        (56, 426, 442, 530),
        "RTX 5060 Ti · 5070 Ti · 5080",
        "16 GB · 3.0 bpw (13.68 GiB -vb 6)",
        accent_rgb=(96, 165, 250),
    )
    _draw_card(
        canvas,
        (456, 426, 747, 530),
        "DGX Spark GB10",
        "121 GiB · 3.0-6.0 bpw Arm64",
        accent_rgb=(56, 189, 248),
    )

    final = canvas.resize((W1, H1), Image.Resampling.LANCZOS).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final.save(out_path, format="PNG", optimize=True)
    print(f"WROTE {out_path} ({W1}x{H1}, {out_path.stat().st_size / 1024:.1f} KiB)")


def render_preview_banner(backdrop_path: Path, pin_path: Path, out_path: Path) -> None:
    pin: dict[str, Any] = json.loads(pin_path.read_text(encoding="utf-8"))
    banner = (pin.get("receipts") or {}).get("banner") or {}
    title = str(pin.get("model_title") or "Muse-Glimmer-1.5-30B")
    hero_stat = str(banner.get("hero_stat") or "4-GPU Verified")
    hero_pill = str(banner.get("hero_pill") or "3.0-6.0 bpw · DFlash-2")
    cards = list(
        banner.get("cards")
        or [
            {
                "label": "DECODE + DFLASH-2",
                "headline": "274.6 tok/s",
                "meta": "5-domain mean, PRO 6000, 4.0 bpw",
                "subline": "RTX 5090 212 · DGX Spark 57",
            },
            {
                "label": "CONCURRENCY",
                "headline": "1,127 tok/s",
                "meta": "c=64, PRO 6000",
                "subline": "RTX 5090 692 · Spark 383 (c=32)",
            },
            {
                "label": "PREFILL",
                "headline": "5,069 tok/s",
                "meta": "2K, PRO 6000",
                "subline": "64K 4,255 · DGX Spark 1,103",
            },
        ]
    )[:3]
    pills = list(banner.get("pills") or ["PRO 6000", "RTX 5090", "PRO 4500", "16 GB", "DGX SPARK"])[:5]

    _check_clean_text(
        [title, hero_stat, hero_pill]
        + [str(c.get("label", "")) for c in cards]
        + [str(c["headline"]) for c in cards]
        + [str(c.get("meta", "")) for c in cards]
        + [str(c["subline"]) for c in cards]
        + [str(p) for p in pills]
    )

    canvas = _build_ambient_canvas(backdrop_path)
    _draw_top_pills(canvas, "META AI · HYPERFLARE EXL3")
    _draw_headline_and_sub(canvas, title, hero_stat, hero_pill, subtitle_is_hero_stat=True)

    accents = [(96, 165, 250), (56, 189, 248), (129, 140, 248)]
    cw, gap, x = 228, 12, 56
    for i, c in enumerate(cards):
        _draw_card(
            canvas,
            (x, 292, x + cw, 448),
            str(c["headline"]),
            str(c["subline"]),
            label=str(c.get("label") or "") or None,
            meta=str(c.get("meta") or "") or None,
            heading_size=26,
            sub_size=12,
            accent_rgb=accents[i % len(accents)],
        )
        x += cw + gap

    d = ImageDraw.Draw(canvas)
    f_hw = _font("mono", 12, weight=600)
    px = 56
    for label in pills:
        label_s = str(label)
        bb = d.textbbox((0, 0), label_s, font=f_hw)
        pw = int((bb[2] - bb[0]) / SCALE + 28)
        _draw_glass_pane(canvas, (px, 486, px + pw, 524), 19, blur_radius_1x=14, is_pill=True)
        d = ImageDraw.Draw(canvas)
        th = bb[3] - bb[1]
        d.text(((px + 14) * SCALE, ((486 + 524) * SCALE - th) / 2 - bb[1]), label_s, font=f_hw, fill=PILL_TEXT)
        px += pw + 12

    final = canvas.resize((W1, H1), Image.Resampling.LANCZOS).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final.save(out_path, format="PNG", optimize=True)
    print(f"WROTE {out_path} ({W1}x{H1}, {out_path.stat().st_size / 1024:.1f} KiB)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Render Muse-Glimmer-1.5-30B Hyperflare 1280x640 frosted-glass banners")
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
