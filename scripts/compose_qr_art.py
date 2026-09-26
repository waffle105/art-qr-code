"""Fuse an illustration with an exact QR matrix using luminance constraints.

The illustration supplies color and texture. The QR generator supplies every
module state, including finder, timing, format, and alignment patterns. This
script is a deterministic alternative when a generative model cannot accept a
ControlNet brightness condition directly. Always decode the exported image.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import qrcode
from PIL import Image, ImageDraw
from qrcode.constants import ERROR_CORRECT_H
from qrcode.util import pattern_position


def structural_cell(row, col, n, version):
    if ((row <= 8 and col <= 8) or (row <= 8 and col >= n - 9)
            or (row >= n - 9 and col <= 8)):
        return True
    if row in (6, 8) or col in (6, 8):
        return True
    for center_r in pattern_position(version):
        for center_c in pattern_position(version):
            if ((center_r == 6 and center_c in (6, n - 7))
                    or (center_c == 6 and center_r == n - 7)):
                continue
            if abs(row - center_r) <= 2 and abs(col - center_c) <= 2:
                return True
    if version >= 7 and ((row <= 5 and n - 11 <= col <= n - 9)
                         or (col <= 5 and n - 11 <= row <= n - 9)):
        return True
    return False


def qr_for_mask(payload, mask_id):
    qr = qrcode.QRCode(error_correction=ERROR_CORRECT_H, border=0,
                       box_size=1, mask_pattern=mask_id)
    qr.add_data(payload)
    qr.make(fit=True)
    return qr


def select_qr(payload, art, pitch, margin, mask_id):
    if mask_id is not None:
        return qr_for_mask(payload, mask_id), mask_id
    grey = np.asarray(Image.fromarray(art).convert("L"), dtype=np.float32)
    choices = []
    for candidate in range(8):
        qr = qr_for_mask(payload, candidate)
        matrix = qr.get_matrix()
        n = len(matrix)
        score = 0.0
        for row in range(n):
            for col in range(n):
                if structural_cell(row, col, n, qr.version):
                    continue
                y0, x0 = margin + row * pitch, margin + col * pitch
                mean = float(grey[y0:y0 + pitch, x0:x0 + pitch].mean())
                score += mean if matrix[row][col] else 255 - mean
        choices.append((score, candidate, qr))
    choices.sort(key=lambda item: item[0])
    return choices[0][2], choices[0][1]


def maps(art, light_floor):
    hsv = cv2.cvtColor(art, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1].astype(np.float32), hsv[:, :, 2].astype(np.float32)
    hue = np.where(sat < 24, 115, hue).astype(np.uint8)
    dark = cv2.cvtColor(np.stack([
        hue,
        np.clip(115 + sat * 0.45, 0, 220).astype(np.uint8),
        np.clip(35 + val * 0.21, 0, 88).astype(np.uint8),
    ], axis=-1), cv2.COLOR_HSV2RGB)
    src = art.astype(np.float32)
    luma = np.einsum("...c,c->...", src,
                     np.array([0.2126, 0.7152, 0.0722], dtype=np.float32))

    def brightened(floor):
        blend = np.clip((floor - luma) / np.maximum(255 - luma, 1), 0, 1)
        return np.clip(src + blend[:, :, None] * (255 - src), 0, 255).astype(np.uint8)

    return dark, brightened(light_floor), brightened(235)


def shape_mask(pitch, row, col, circle_cells, bevel_start):
    mask = Image.new("L", (pitch, pitch), 0)
    draw = ImageDraw.Draw(mask)
    if circle_cells and circle_cells[0] <= col <= circle_cells[2] and circle_cells[1] <= row <= circle_cells[3]:
        draw.ellipse((1, 1, pitch - 2, pitch - 2), fill=255)
    elif bevel_start is not None and row >= bevel_start:
        cut = max(2, pitch // 4)
        draw.polygon([(cut, 0), (pitch - cut - 1, 0), (pitch - 1, cut),
                      (pitch - 1, pitch - cut - 1), (pitch - cut - 1, pitch - 1),
                      (cut, pitch - 1), (0, pitch - cut - 1), (0, cut)], fill=255)
    else:
        draw.rounded_rectangle((0, 0, pitch - 1, pitch - 1),
                               radius=max(2, pitch // 6), fill=255)
    return np.asarray(mask)[:, :, None] / 255


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("payload", help="Exact URL or text to encode")
    parser.add_argument("illustration", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=1350)
    parser.add_argument("--module-px", type=int, default=27)
    parser.add_argument("--mask", type=int, choices=range(8))
    parser.add_argument("--light-floor", type=int, default=190)
    parser.add_argument("--circle-cells", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--bevel-start-row", type=int)
    args = parser.parse_args()
    if args.size < 256 or args.module_px < 8 or not 160 <= args.light_floor <= 235:
        parser.error("invalid size, module size, or light floor")
    if args.circle_cells and (args.circle_cells[0] > args.circle_cells[2]
                              or args.circle_cells[1] > args.circle_cells[3]):
        parser.error("circle cell bounds must increase")
    with Image.open(args.illustration) as loaded:
        art = np.asarray(loaded.convert("RGB").resize((args.size, args.size), Image.Resampling.LANCZOS))
    probe_qr = qr_for_mask(args.payload, 0)
    n = len(probe_qr.get_matrix())
    margin = (args.size - n * args.module_px) // 2
    if margin < 4 * args.module_px:
        parser.error("canvas needs at least four clear modules of margin on every side")
    qr, chosen_mask = select_qr(args.payload, art, args.module_px, margin, args.mask)
    matrix = qr.get_matrix()
    dark, light, light_struct = maps(art, args.light_floor)
    # A very pale image tint keeps the quiet zone optically clear.
    result = np.clip(235 + art.astype(np.float32) * (20 / 255), 0, 255).astype(np.uint8)
    for row in range(n):
        for col in range(n):
            y0, x0 = margin + row * args.module_px, margin + col * args.module_px
            area = np.s_[y0:y0 + args.module_px, x0:x0 + args.module_px]
            structural = structural_cell(row, col, n, qr.version)
            pale = light_struct[area] if structural else light[area]
            if not matrix[row][col]:
                result[area] = pale
            elif structural:
                result[area] = dark[area]
            else:
                opacity = shape_mask(args.module_px, row, col,
                                     args.circle_cells, args.bevel_start_row)
                result[area] = np.clip(dark[area] * opacity + pale * (1 - opacity),
                                       0, 255).astype(np.uint8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(result).save(args.output)
    print(f"QR version {qr.version}, mask {chosen_mask}, {n}x{n} modules; quiet margin {margin}px")


if __name__ == "__main__":
    main()
