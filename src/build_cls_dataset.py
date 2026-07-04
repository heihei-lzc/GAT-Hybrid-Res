from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass(frozen=True)
class _Item:
    image_path: Path
    json_path: Path


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build an independent crack-type classification dataset from LabelMe (1..4).")
    p.add_argument("--data_dir", type=str, required=True, help="Folder with images + same-stem LabelMe jsons.")
    p.add_argument("--out_dir", type=str, required=True, help="Output dataset folder.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_ratio", type=float, default=0.2)
    p.add_argument("--num_types", type=int, default=4, help="Number of crack types (LabelMe labels 1..K).")
    p.add_argument(
        "--mode",
        type=str,
        default="image",
        choices=["image", "crop"],
        help="image: one sample per original image (merged crack mask). crop: one sample per polygon crop.",
    )

    p.add_argument("--pad", type=int, default=8, help="Extra pixels around polygon bbox.")
    p.add_argument("--min_side", type=int, default=32, help="Skip crops whose bbox short side < this.")
    p.add_argument("--min_area", type=int, default=200, help="Skip polygons whose raster area < this (pixels).")
    p.add_argument("--square", action="store_true", default=True, help="Make crops square by expanding bbox.")
    p.add_argument("--no-square", dest="square", action="store_false")
    p.add_argument("--save_mask", action="store_true", default=True, help="Also save per-crop mask PNG under masks/.")
    p.add_argument("--no-save_mask", dest="save_mask", action="store_false")
    return p.parse_args()


def _collect_pairs(data_dir: Path) -> list[_Item]:
    imgs = sorted([p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS])
    jsons = {p.stem: p for p in data_dir.glob("*.json") if p.is_file()}
    out: list[_Item] = []
    for ip in imgs:
        jp = jsons.get(ip.stem)
        if jp is not None:
            out.append(_Item(image_path=ip, json_path=jp))
    if not out:
        raise FileNotFoundError(f"no (image,json) pairs found in {data_dir}")
    return out


def _read_labelme(json_path: Path) -> dict:
    obj = json.loads(json_path.read_text(encoding="utf-8", errors="ignore"))
    if not isinstance(obj, dict) or "shapes" not in obj:
        raise ValueError(f"invalid labelme json: {json_path}")
    return obj


def _poly_area(poly: list[tuple[float, float]]) -> float:
    if len(poly) < 3:
        return 0.0
    s = 0.0
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + [poly[0]]):
        s += x0 * y1 - x1 * y0
    return abs(s) * 0.5


def _clamp_bbox(x0: int, y0: int, x1: int, y1: int, w: int, h: int) -> tuple[int, int, int, int]:
    x0 = max(0, min(w - 1, int(x0)))
    y0 = max(0, min(h - 1, int(y0)))
    x1 = max(1, min(w, int(x1)))
    y1 = max(1, min(h, int(y1)))
    if x1 <= x0:
        x1 = min(w, x0 + 1)
    if y1 <= y0:
        y1 = min(h, y0 + 1)
    return x0, y0, x1, y1


def _expand_to_square(x0: int, y0: int, x1: int, y1: int, w: int, h: int) -> tuple[int, int, int, int]:
    bw = x1 - x0
    bh = y1 - y0
    s = max(bw, bh)
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    nx0 = int(math.floor(cx - s / 2))
    nx1 = int(math.ceil(cx + s / 2))
    ny0 = int(math.floor(cy - s / 2))
    ny1 = int(math.ceil(cy + s / 2))
    return _clamp_bbox(nx0, ny0, nx1, ny1, w=w, h=h)


def main() -> None:
    args = _parse_args()
    data_dir = Path(args.data_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_images = out_dir / "images"
    out_masks = out_dir / "masks"
    out_images.mkdir(parents=True, exist_ok=True)
    if bool(args.save_mask):
        out_masks.mkdir(parents=True, exist_ok=True)

    pairs = _collect_pairs(data_dir)

    rng = np.random.default_rng(int(args.seed))
    idx = np.arange(len(pairs))
    rng.shuffle(idx)
    n_val = int(round(len(pairs) * float(args.val_ratio)))
    n_val = max(1, min(len(pairs) - 1, n_val)) if len(pairs) >= 2 else 0
    val_set = set(idx[:n_val].tolist())

    meta_csv = out_dir / "labels.csv"
    with meta_csv.open("w", newline="", encoding="utf-8") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(
            [
                "rel_image",
                "rel_mask",
                "type_id",  # 0..K-1
                "type_label",  # 1..K as in LabelMe
                "split",
                "src_image",
                "src_json",
                "bbox_x0",
                "bbox_y0",
                "bbox_x1",
                "bbox_y1",
            ]
        )

        kept = 0
        skipped = 0
        for i, it in enumerate(tqdm(pairs, desc=f"building cls dataset ({args.mode})")):
            split = "val" if i in val_set else "train"
            img = Image.open(it.image_path).convert("RGB")
            W, H = img.size
            obj = _read_labelme(it.json_path)
            shapes = obj.get("shapes", [])

            if str(args.mode).lower() == "image":
                # One sample per image. Merge all crack polygons into one mask.
                # Determine image label by dominant (largest area) crack type among polygons.
                k = int(args.num_types)
                area_by_type = np.zeros((k,), dtype=np.float64)
                polys: list[tuple[list[tuple[float, float]], int]] = []

                for sh in shapes:
                    if not isinstance(sh, dict):
                        continue
                    pts = sh.get("points", None)
                    if not pts or not isinstance(pts, list) or len(pts) < 3:
                        continue
                    poly: list[tuple[float, float]] = []
                    ok = True
                    for p in pts:
                        if not isinstance(p, (list, tuple)) or len(p) < 2:
                            ok = False
                            break
                        poly.append((float(p[0]), float(p[1])))
                    if not ok:
                        continue

                    raw_lbl = sh.get("label", "1")
                    try:
                        li = int(str(raw_lbl).strip())
                    except (TypeError, ValueError):
                        li = 1
                    if not (1 <= li <= k):
                        skipped += 1
                        continue

                    poly_area = _poly_area(poly)
                    if not math.isfinite(poly_area) or poly_area < float(args.min_area):
                        skipped += 1
                        continue
                    polys.append((poly, li))
                    area_by_type[li - 1] += float(poly_area)

                if not polys:
                    skipped += 1
                    continue

                best_type = int(area_by_type.argmax())  # 0..K-1
                type_id = int(best_type)
                type_label = int(best_type + 1)

                # Save full image (optionally you can keep original path, but we copy for portability)
                rel_img = f"images/{it.image_path.stem}.jpg"
                img.save(out_dir / rel_img, quality=95)

                rel_mask = ""
                if bool(args.save_mask):
                    mask = Image.new("L", (W, H), 0)
                    draw = ImageDraw.Draw(mask)
                    for poly, _li in polys:
                        draw.polygon(poly, fill=255)
                    rel_mask = f"masks/{it.image_path.stem}.png"
                    mask.save(out_dir / rel_mask)

                wcsv.writerow(
                    [
                        rel_img,
                        rel_mask,
                        int(type_id),
                        int(type_label),
                        split,
                        str(it.image_path),
                        str(it.json_path),
                        "",  # bbox_x0
                        "",  # bbox_y0
                        "",  # bbox_x1
                        "",  # bbox_y1
                    ]
                )
                kept += 1
                continue

            # crop mode (previous behavior): one sample per polygon crop
            for si, sh in enumerate(shapes):
                if not isinstance(sh, dict):
                    continue
                pts = sh.get("points", None)
                if not pts or not isinstance(pts, list) or len(pts) < 3:
                    continue
                poly: list[tuple[float, float]] = []
                ok = True
                for p in pts:
                    if not isinstance(p, (list, tuple)) or len(p) < 2:
                        ok = False
                        break
                    poly.append((float(p[0]), float(p[1])))
                if not ok:
                    continue

                raw_lbl = sh.get("label", "1")
                try:
                    li = int(str(raw_lbl).strip())
                except (TypeError, ValueError):
                    li = 1
                k = int(args.num_types)
                if not (1 <= li <= k):
                    skipped += 1
                    continue

                # Raster area filter (helps skip tiny annotations)
                poly_area = _poly_area(poly)
                if not math.isfinite(poly_area) or poly_area < float(args.min_area):
                    skipped += 1
                    continue

                xs = [p[0] for p in poly]
                ys = [p[1] for p in poly]
                x0 = int(math.floor(min(xs))) - int(args.pad)
                y0 = int(math.floor(min(ys))) - int(args.pad)
                x1 = int(math.ceil(max(xs))) + int(args.pad)
                y1 = int(math.ceil(max(ys))) + int(args.pad)
                x0, y0, x1, y1 = _clamp_bbox(x0, y0, x1, y1, w=W, h=H)
                if bool(args.square):
                    x0, y0, x1, y1 = _expand_to_square(x0, y0, x1, y1, w=W, h=H)

                bw = x1 - x0
                bh = y1 - y0
                if min(bw, bh) < int(args.min_side):
                    skipped += 1
                    continue

                crop = img.crop((x0, y0, x1, y1))

                # Mask crop
                rel_mask = ""
                if bool(args.save_mask):
                    mask = Image.new("L", (W, H), 0)
                    draw = ImageDraw.Draw(mask)
                    draw.polygon(poly, fill=255)
                    mask_crop = mask.crop((x0, y0, x1, y1))
                    rel_mask = f"masks/{it.image_path.stem}_{si:03d}.png"
                    (out_dir / rel_mask).parent.mkdir(parents=True, exist_ok=True)
                    mask_crop.save(out_dir / rel_mask)

                rel_img = f"images/{it.image_path.stem}_{si:03d}.jpg"
                (out_dir / rel_img).parent.mkdir(parents=True, exist_ok=True)
                crop.save(out_dir / rel_img, quality=95)

                type_id = li - 1
                wcsv.writerow(
                    [
                        rel_img,
                        rel_mask,
                        int(type_id),
                        int(li),
                        split,
                        str(it.image_path),
                        str(it.json_path),
                        int(x0),
                        int(y0),
                        int(x1),
                        int(y1),
                    ]
                )
                kept += 1

    print(f"done. wrote: {meta_csv}")
    print(f"kept={kept} skipped={skipped}")


if __name__ == "__main__":
    main()

