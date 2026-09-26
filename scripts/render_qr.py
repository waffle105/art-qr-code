"""Render an exact QR matrix with image-inspired colors and an optional hero poster.

The artwork never moves, hides, or reclassifies a module. An optional small
corner radius applies only to data cells. Four quiet-zone modules stay light.
"""

import argparse
import colorsys
from pathlib import Path

import qrcode
from PIL import Image, ImageDraw
from qrcode.constants import ERROR_CORRECT_H
from qrcode.util import pattern_position


def luminance(rgb):
    return sum(channel * weight for channel, weight in zip(rgb, (0.2126, 0.7152, 0.0722)))


def module_colors(sample):
    hue, saturation, _ = colorsys.rgb_to_hsv(*(value / 255 for value in sample))
    if saturation < 0.12:
        hue = 0.64  # indigo for neutral or transparent parts of a reference
    elif hue < 0.17 or hue > 0.96:
        hue = 0.94  # warm skin/hair tones become the reference's pink accent
    dark = tuple(round(value * 255) for value in colorsys.hsv_to_rgb(hue, 0.78, 0.27))
    if luminance(dark) > 54:
        scale = 54 / luminance(dark)
        dark = tuple(round(value * scale) for value in dark)
    light = tuple(round(250 + value * 5 / 255) for value in sample)
    return dark, light


def structural_cell(row, col, side, version):
    r, c, n = row - 4, col - 4, side - 8
    if (r <= 8 and c <= 8) or (r <= 8 and c >= n - 9) or (r >= n - 9 and c <= 8):
        return True
    if r in (6, 8) or c in (6, 8):
        return True
    for center_r in pattern_position(version):
        for center_c in pattern_position(version):
            if ((center_r == 6 and center_c in (6, n - 7))
                    or (center_c == 6 and center_r == n - 7)):
                continue
            if abs(r - center_r) <= 2 and abs(c - center_c) <= 2:
                return True
    if version >= 7 and ((r <= 5 and n - 11 <= c <= n - 9)
                         or (c <= 5 and n - 11 <= r <= n - 9)):
        return True
    return False


def render(payload, style_path, module_px, round_data):
    qr = qrcode.QRCode(error_correction=ERROR_CORRECT_H, border=4, box_size=1)
    qr.add_data(payload)
    qr.make(fit=True)
    matrix = qr.get_matrix()
    side = len(matrix)
    canvas = Image.new("RGB", (side * module_px, side * module_px), (255, 253, 250))
    draw = ImageDraw.Draw(canvas)
    style = None
    if style_path:
        with Image.open(style_path) as source:
            style = source.convert("RGB").resize((side - 8, side - 8), Image.Resampling.LANCZOS)
    for row in range(side):
        for col in range(side):
            if row < 4 or col < 4 or row >= side - 4 or col >= side - 4:
                continue
            sample = style.getpixel((col - 4, row - 4)) if style else (45, 71, 160)
            dark, light = module_colors(sample)
            color = dark if matrix[row][col] else light
            x0, y0 = col * module_px, row * module_px
            bounds = (x0, y0, x0 + module_px - 1, y0 + module_px - 1)
            if matrix[row][col] and round_data and not structural_cell(row, col, side, qr.version):
                draw.rounded_rectangle(bounds, radius=round_data, fill=color)
            else:
                draw.rectangle(bounds, fill=color)
    return canvas, qr.version


def make_poster(code, hero_path):
    pad = 120
    top = 625
    poster = Image.new("RGB", (code.width + 2 * pad, code.height + top + pad), (255, 253, 250))
    draw = ImageDraw.Draw(poster)
    width = poster.width
    for y in range(top):
        t = y / max(top - 1, 1)
        color = (round(245 + 10 * t), round(235 + 18 * t), round(251 - t))
        draw.line((0, y, width, y), fill=color)
    # Color bands are decoration outside the QR quiet zone.
    draw.polygon([(0, 0), (420, 0), (0, 520)], fill=(48, 77, 183))
    draw.polygon([(width, 0), (width - 370, 0), (width, 510)], fill=(224, 68, 144))
    draw.polygon([(0, 505), (320, 625), (0, 625)], fill=(93, 78, 202))
    draw.polygon([(width, 495), (width - 290, 625), (width, 625)], fill=(255, 150, 124))
    if hero_path:
        with Image.open(hero_path) as source:
            hero = source.convert("RGBA")
        hero.thumbnail((660, 600), Image.Resampling.LANCZOS)
        x = (width - hero.width) // 2
        y = 14
        poster.paste(hero, (x, y), hero)
    poster.paste(code, (pad, top))
    return poster


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("payload", help="Exact text or URL to encode")
    parser.add_argument("output", type=Path)
    parser.add_argument("--style-image", type=Path)
    parser.add_argument("--hero-image", type=Path, help="Transparent illustration above the code")
    parser.add_argument("--module-px", type=int, default=28)
    parser.add_argument("--round-data", type=int, default=0,
                        help="Corner radius for dark data cells only; 0 keeps exact squares")
    parser.add_argument("--code-output", type=Path, help="Also save QR alone")
    args = parser.parse_args()
    if args.module_px < 8:
        parser.error("--module-px must be at least 8")
    if not 0 <= args.round_data <= args.module_px // 5:
        parser.error("--round-data must be between 0 and one fifth of --module-px")
    code, version = render(args.payload, args.style_image, args.module_px, args.round_data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.hero_image:
        make_poster(code, args.hero_image).save(args.output)
    else:
        code.save(args.output)
    if args.code_output:
        args.code_output.parent.mkdir(parents=True, exist_ok=True)
        code.save(args.code_output)
    print(f"QR version {version}; matrix with quiet zone: {code.width // args.module_px} modules")


if __name__ == "__main__":
    main()
