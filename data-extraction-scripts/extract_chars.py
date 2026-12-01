"""Extract handwritten characters (A-Z, 0-9) from GoodNotes PDF exports.

How it works
------------
GoodNotes/iOS exports contain the handwriting as filled vector paths plus an
invisible OCR text layer (font ".SFUI-*", alpha 0) with one bounding box per
recognised *word*. For every OCR word we

1. render the page, drop the light grid paper, embedded images and visible
   (printed) text, and threshold the remaining ink,
2. collect the ink connected components whose centre lies inside the word box,
3. merge components that overlap horizontally (i-dots, '=', multi-stroke letters),
4. keep the word only if the number of resulting glyphs equals the number of
   characters in the OCR text, and assign the characters left-to-right.

Labels therefore come from the OCR and contain errors -> use review_server.py.

Usage:  .venv/bin/python scripts/extract_chars.py [--raw raw-data] [--out extracted-data]
"""
import argparse
import csv
import hashlib
import re
import string
import sys
from pathlib import Path

import cv2
import numpy as np
import pymupdf

ZOOM = 4.0                 # 288 dpi
INK_THRESHOLD = 170        # min(R,G,B) below this is ink; grid paper is ~210
PAD = 4                    # px padding around each crop
MIN_COMPONENT_AREA = 8     # px, drop specks
ALLOWED = set(string.ascii_letters + string.digits)
SKIP_PATTERNS = [r"Programmentwurf", r"keynote template"]


def is_ocr_span(span):
    return span["font"].startswith(".SFUI") and span.get("alpha", 255) == 0


def page_words(page):
    """Return (ocr_words, printed_rects). ocr_words: list of (text, Rect)."""
    words, printed = [], []
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                if not is_ocr_span(span):
                    if any(not c["c"].isspace() for c in span["chars"]):
                        printed.append(pymupdf.Rect(span["bbox"]))
                    continue
                cur_txt, cur_rect = "", None
                for ch in span["chars"] + [{"c": " ", "bbox": None}]:
                    if ch["c"].isspace():
                        if cur_txt:
                            words.append((cur_txt, cur_rect))
                        cur_txt, cur_rect = "", None
                    else:
                        r = pymupdf.Rect(ch["bbox"])
                        cur_txt += ch["c"]
                        cur_rect = r if cur_rect is None else cur_rect | r
    return words, printed


def page_signature(page, words):
    s = "|".join(f"{t}@{int(r.x0)},{int(r.y0)}" for t, r in words)
    return hashlib.md5(f"{page.rect}|{s}".encode()).hexdigest()


def render_ink(page, blank_rects):
    pix = page.get_pixmap(matrix=pymupdf.Matrix(ZOOM, ZOOM), alpha=False)
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]
    gray = rgb.min(axis=2).copy()          # coloured ink (red, blue) -> dark
    for r in blank_rects:
        x0, y0, x1, y1 = (int(v * ZOOM) for v in (r.x0, r.y0, r.x1, r.y1))
        gray[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = 255
    mask = (gray < INK_THRESHOLD).astype(np.uint8)
    return gray, mask


def group_components(comps):
    """comps: list of (label, x0, y0, x1, y1). Merge horizontally overlapping ones."""
    groups = [[c] for c in sorted(comps, key=lambda c: c[1])]
    changed = True
    while changed:
        changed = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                a = (min(c[1] for c in groups[i]), max(c[3] for c in groups[i]))
                b = (min(c[1] for c in groups[j]), max(c[3] for c in groups[j]))
                ov = min(a[1], b[1]) - max(a[0], b[0])
                if ov > 0.5 * min(a[1] - a[0], b[1] - b[0]):
                    groups[i] += groups.pop(j)
                    changed = True
                    break
            if changed:
                break
    groups.sort(key=lambda g: min(c[1] for c in g))
    return groups


def is_stacked(grp, word_h):
    """True if the group holds big strokes stacked vertically (fractions, x/y over each other).
    Small parts like i/j dots are ignored."""
    big = sorted((c for c in grp if c[4] - c[2] > 0.3 * word_h), key=lambda c: c[2])
    bottom = None
    for c in big:
        if bottom is not None and c[2] - bottom > 0.1 * word_h:
            return True
        bottom = c[4] if bottom is None else max(bottom, c[4])
    return False


def slug(path, raw_root):
    rel = path.relative_to(raw_root).with_suffix("")
    parts = [re.sub(r"-\d{8}T\d{6}Z-\d-\d{3}$", "", p) for p in rel.parts]
    return re.sub(r"[^A-Za-z0-9]+", "_", "_".join(dict.fromkeys(parts))).strip("_")


def process_page(page, doc_slug, out_dir, writer, stats, seen_crops):
    words, printed = page_words(page)
    blank = printed + [pymupdf.Rect(i["bbox"]) for i in page.get_image_info()]
    if not words:
        return
    gray, mask = render_ink(page, blank)
    n, labels, cstats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    H, W = mask.shape

    for wi, (text, rect) in enumerate(words):
        stats["words"] += 1
        if any(rect.intersects(b) for b in blank):
            continue
        x0, y0, x1, y1 = (v * ZOOM for v in (rect.x0, rect.y0, rect.x1, rect.y1))
        wh = y1 - y0
        ex = 0.15 * wh
        sel = np.where(
            (cents[:, 0] >= x0 - ex) & (cents[:, 0] <= x1 + ex)
            & (cents[:, 1] >= y0 - ex) & (cents[:, 1] <= y1 + ex)
            & (cstats[:, cv2.CC_STAT_AREA] >= MIN_COMPONENT_AREA)
        )[0]
        sel = sel[sel != 0]
        comps = [(l, cstats[l, 0], cstats[l, 1], cstats[l, 0] + cstats[l, 2],
                  cstats[l, 1] + cstats[l, 3]) for l in sel]
        groups = group_components(comps)
        if len(groups) != len(text) or not groups:
            stats["words_mismatch"] += 1
            continue
        stats["words_ok"] += 1

        for ci, (ch, grp) in enumerate(zip(text, groups)):
            if ch not in ALLOWED:
                continue
            gx0 = max(min(c[1] for c in grp) - PAD, 0)
            gy0 = max(min(c[2] for c in grp) - PAD, 0)
            gx1 = min(max(c[3] for c in grp) + PAD, W)
            gy1 = min(max(c[4] for c in grp) + PAD, H)
            gh, gw = gy1 - gy0, gx1 - gx0
            if gh < 0.2 * wh or gw > 4 * gh or gh < 10 or is_stacked(grp, wh):
                stats["glyph_rejected"] += 1
                continue
            lab = labels[gy0:gy1, gx0:gx1]
            own = np.isin(lab, [c[0] for c in grp]).astype(np.uint8)
            own = cv2.dilate(own, np.ones((3, 3), np.uint8))    # keep anti-aliased edge
            crop = np.where(own > 0, gray[gy0:gy1, gx0:gx1], 255).astype(np.uint8)
            digest = hashlib.md5(crop.tobytes() + str(crop.shape).encode()).hexdigest()
            if digest in seen_crops:                 # same ink in a near-duplicate PDF
                stats["dup_glyphs"] += 1
                continue
            seen_crops.add(digest)

            label = ch.upper()
            name = f"{doc_slug}_p{page.number + 1:03d}_w{wi:04d}_c{ci:02d}.png"
            dst = out_dir / label / name
            cv2.imwrite(str(dst), crop)
            writer.writerow([f"{label}/{name}", label, ch, doc_slug, page.number + 1,
                             text, f"{gx0},{gy0},{gx1},{gy1}"])
            stats["chars"] += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="raw-data")
    ap.add_argument("--out", default="extracted-data")
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    for c in sorted({c.upper() for c in ALLOWED}):
        (out / c).mkdir(parents=True, exist_ok=True)

    seen_pages, seen_crops = set(), set()
    stats = dict(words=0, words_ok=0, words_mismatch=0, glyph_rejected=0, dup_glyphs=0, chars=0,
                 pages=0, dup_pages=0, skipped_files=0)
    with open(out / "manifest.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "label", "ocr_char", "source", "page", "ocr_word", "bbox_px"])
        for pdf in sorted(raw.rglob("*.pdf")):
            if any(re.search(p, pdf.name) for p in SKIP_PATTERNS):
                stats["skipped_files"] += 1
                print(f"skip   {pdf}")
                continue
            doc_slug = slug(pdf, raw)
            before = stats["chars"]
            doc = pymupdf.open(pdf)
            for page in doc:
                words, _ = page_words(page)
                sig = page_signature(page, words)
                if words and sig in seen_pages:
                    stats["dup_pages"] += 1
                    continue
                seen_pages.add(sig)
                stats["pages"] += 1
                process_page(page, doc_slug, out, writer, stats, seen_crops)
            print(f"{stats['chars'] - before:6d}  {pdf}", flush=True)
    print(stats)


if __name__ == "__main__":
    sys.exit(main())
