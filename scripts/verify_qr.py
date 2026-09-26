"""Decode a QR artwork and compare its payload exactly with a source QR or text."""

import argparse
import json
import sys
from pathlib import Path

try:
    from PIL import Image, ImageOps
    import cv2
    import numpy as np
    import zxingcpp
except ImportError as exc:
    raise SystemExit("Missing dependency. Run: python -m pip install Pillow zxing-cpp opencv-python-headless numpy") from exc


def read_qr(image):
    payloads = []
    for result in zxingcpp.read_barcodes(image):
        if result.format != zxingcpp.BarcodeFormat.QRCode:
            continue
        try:
            payloads.append(result.bytes.decode("utf-8"))
        except UnicodeDecodeError:
            payloads.append(result.text)
    return payloads


def decode_file(path):
    with Image.open(path) as image:
        return read_qr(ImageOps.exif_transpose(image).convert("RGB"))


def probe(image):
    rgb = np.asarray(image.convert("RGB"))
    decoded, _, _ = cv2.QRCodeDetector().detectAndDecode(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return {"zxing": read_qr(image), "opencv": [decoded] if decoded else []}


def probe_sizes(image, widths):
    probes = {"original": probe(image)}
    for width in widths:
        if image.width <= width:
            continue
        height = max(1, round(image.height * width / image.width))
        smaller = image.resize((width, height), Image.Resampling.LANCZOS)
        probes[f"width_{width}"] = probe(smaller)
    return probes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artwork", type=Path)
    parser.add_argument("--reference", type=Path, help="Verified source QR image")
    parser.add_argument("--expected", help="Exact expected decoded text")
    parser.add_argument("--widths", nargs="*", type=int, default=[800, 400],
                        help="Additional downscaled scan probes, default: 800 400")
    args = parser.parse_args()

    if args.reference is None and args.expected is None:
        parser.error("provide --reference or --expected")
    if any(w <= 0 for w in args.widths):
        parser.error("probe widths must be positive")

    source = decode_file(args.reference) if args.reference else None
    if source is not None and len(source) != 1:
        raise SystemExit("Reference must decode to exactly one QR code")
    expected = args.expected if args.expected is not None else source[0]
    if source is not None and source[0] != expected:
        raise SystemExit("--expected differs from the reference QR payload")

    reference_probes = None
    reference_support = None
    if args.reference:
        with Image.open(args.reference) as loaded:
            reference_probes = probe_sizes(
                ImageOps.exif_transpose(loaded).convert("RGB"), args.widths)
        reference_support = {
            decoder: {
                "original": reference_probes["original"][decoder] == [expected],
                "all_probes": all(result[decoder] == [expected]
                                  for result in reference_probes.values()),
            }
            for decoder in ("zxing", "opencv")
        }

    with Image.open(args.artwork) as loaded:
        probes = probe_sizes(ImageOps.exif_transpose(loaded).convert("RGB"), args.widths)

    passed_original = all(values == [expected] for values in probes["original"].values())
    passed_all = all(values == [expected] for probe_result in probes.values()
                     for values in probe_result.values())
    print(json.dumps({"passed_original": passed_original, "passed_all": passed_all,
                      "expected": expected,
                      "artwork": str(args.artwork), "probes": probes,
                      "reference_support": reference_support,
                      "reference_probes": reference_probes},
                     ensure_ascii=False, indent=2))
    return 0 if passed_all else 2


if __name__ == "__main__":
    sys.exit(main())
