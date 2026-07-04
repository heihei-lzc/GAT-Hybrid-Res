from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from .graph_builder import (
    PatchGraphConfig,
    build_patch_graph,
    filter_mask_keep_elongated,
    filter_mask_remove_bloblike_components,
    filter_mask_remove_small_components,
    patch_probs_to_mask,
)
from .model import build_model

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Detect cracks on one or more images using a trained model.pt checkpoint."
    )
    p.add_argument("--weights", type=str, required=True, help="Path to model.pt from a training run.")
    # Single-image mode (backward compatible)
    p.add_argument("--image", type=str, default="", help="Single input image path.")
    p.add_argument("--out", type=str, default="", help="Single output mask path (binary PNG).")
    p.add_argument("--overlay_out", type=str, default="", help="Optional single overlay RGB path.")
    # Multi-image / folder mode
    p.add_argument(
        "--images",
        type=str,
        nargs="+",
        default=None,
        help="One or more image paths; saves under --out_dir as <stem>_mask.png.",
    )
    p.add_argument(
        "--input_dir",
        type=str,
        default="",
        help="Directory of images (*.jpg/png/...); each file is processed, output under --out_dir.",
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default="",
        help="Output directory for batch mode (--images or --input_dir).",
    )
    p.add_argument(
        "--save_overlay",
        action="store_true",
        default=False,
        help="In batch mode, also write <stem>_overlay.jpg for each image.",
    )
    # Model / graph (0 or empty = from checkpoint)
    p.add_argument("--patch", type=int, default=0)
    p.add_argument(
        "--model",
        type=str,
        default="",
        choices=["", "gcn", "gat", "gcn_hybrid", "gat_hybrid", "gat_hybrid_res"],
    )
    p.add_argument("--hidden", type=int, default=0)
    p.add_argument("--patch_ds", type=int, default=0, help="Hybrid thumbnail size; 0 uses checkpoint.")
    p.add_argument(
        "--connectivity",
        type=int,
        default=None,
        choices=[4, 8],
        help="Patch grid connectivity; omit to use value stored in checkpoint (default 4 for old ckpts).",
    )
    p.add_argument("--threshold", type=float, default=0.5, help="Binary mask threshold on patch probabilities.")
    p.add_argument("--alpha", type=float, default=0.45, help="Overlay alpha for crack (0..1).")
    p.add_argument("--keep_elongated", action="store_true", default=False)
    p.add_argument("--min_aspect", type=float, default=6.0)
    p.add_argument("--min_area", type=int, default=20)
    p.add_argument("--max_area_ratio", type=float, default=0.02)
    p.add_argument(
        "--min_cc_area",
        type=int,
        default=1024,
        help="Remove tiny connected components below this pixel area (always applied).",
    )
    p.add_argument(
        "--cc_connectivity",
        type=int,
        default=4,
        choices=[4, 8],
        help="Connectivity for small-component removal (4 or 8).",
    )
    p.add_argument(
        "--shape_min_aspect",
        type=float,
        default=3,
        help="Shape filter: keep component if aspect >= this (always applied).",
    )
    p.add_argument(
        "--shape_max_fill",
        type=float,
        default=0.35,
        help="Shape filter: keep component if fill_ratio <= this (always applied).",
    )
    p.add_argument("--debug", action="store_true", default=False)
    return p.parse_args()


def _collect_image_paths(args: argparse.Namespace) -> tuple[list[Path], Path | None, Path | None]:
    """Returns (list of input paths, single_mask_out or None, single_overlay_out or None)."""
    out_dir = Path(args.out_dir).resolve() if str(args.out_dir).strip() else None
    paths: list[Path] = []

    if args.images:
        for s in args.images:
            p = Path(s).expanduser().resolve()
            if not p.is_file():
                raise FileNotFoundError(f"not a file: {p}")
            paths.append(p)
        if out_dir is None:
            raise ValueError("batch mode requires --out_dir when using --images")
        return paths, None, None

    if str(args.input_dir).strip():
        d = Path(args.input_dir).expanduser().resolve()
        if not d.is_dir():
            raise NotADirectoryError(f"not a directory: {d}")
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix.lower() in _IMAGE_EXTS:
                paths.append(p)
        if not paths:
            raise FileNotFoundError(f"no images with extensions {_IMAGE_EXTS} in {d}")
        if out_dir is None:
            raise ValueError("batch mode requires --out_dir when using --input_dir")
        return paths, None, None

    if str(args.image).strip():
        ip = Path(args.image).expanduser().resolve()
        if not ip.is_file():
            raise FileNotFoundError(f"not a file: {ip}")
        op = Path(args.out).expanduser().resolve() if str(args.out).strip() else None
        if op is None:
            raise ValueError("single mode requires --out when using --image")
        ov = Path(args.overlay_out).expanduser().resolve() if str(args.overlay_out).strip() else None
        return [ip], op, ov

    raise ValueError("Provide one of: (--image and --out) | --images ... --out_dir | --input_dir ... --out_dir")


def _load_model(args: argparse.Namespace, ckpt: dict, device: torch.device) -> tuple[torch.nn.Module, str, int, int, int, int]:
    model_kind = args.model.strip().lower() or str(ckpt.get("model", "gat"))
    in_dim = int(ckpt["in_dim"])
    hidden = int(args.hidden or ckpt.get("hidden", 64))
    patch = int(args.patch or ckpt.get("patch", 16))
    handcrafted_dim = int(ckpt.get("handcrafted_dim", 17))
    patch_ds = int(args.patch_ds or ckpt.get("patch_ds", 8))
    if args.connectivity is not None:
        connectivity = int(args.connectivity)
    else:
        connectivity = int(ckpt.get("connectivity", 4))

    if "hybrid" in str(model_kind).lower():
        model = build_model(
            model_kind,
            in_dim=in_dim,
            hidden_dim=hidden,
            handcrafted_dim=handcrafted_dim,
            patch_ds=patch_ds,
        ).to(device)
    else:
        model = build_model(model_kind, in_dim=in_dim, hidden_dim=hidden).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, model_kind, patch, patch_ds, connectivity, handcrafted_dim


@torch.no_grad()
def _infer_one(
    model: torch.nn.Module,
    model_kind: str,
    patch: int,
    patch_ds: int,
    connectivity: int,
    image_path: Path,
    mask_out: Path,
    overlay_out: Path | None,
    *,
    device: torch.device,
    threshold: float,
    alpha: float,
    keep_elongated: bool,
    min_aspect: float,
    min_area: int,
    max_area_ratio: float,
    min_cc_area: int,
    cc_connectivity: int,
    shape_min_aspect: float,
    shape_max_fill: float,
    debug: bool,
) -> None:
    img = Image.open(image_path).convert("RGB")
    img_t = T.ToTensor()(img)

    cfg_graph = PatchGraphConfig(
        patch=patch,
        include_patch_pixels=("hybrid" in str(model_kind).lower()),
        patch_pixel_downsample=patch_ds,
        connectivity=connectivity,
    )
    x, edge_index, _, meta = build_patch_graph(img_t, None, cfg_graph)
    x = x.to(device)
    edge_index = edge_index.to(device)

    logits = model(x, edge_index)
    probs = torch.sigmoid(logits).detach().cpu()
    if debug:
        pmin = float(probs.min().item()) if probs.numel() else float("nan")
        pmax = float(probs.max().item()) if probs.numel() else float("nan")
        pmean = float(probs.mean().item()) if probs.numel() else float("nan")
        print(
            f"{image_path.name}: probs min={pmin:.6f} mean={pmean:.6f} max={pmax:.6f} (threshold={float(threshold):.3f})"
        )

    mask = patch_probs_to_mask(probs, meta=meta, patch=patch)
    out = (mask.numpy() >= float(threshold)).astype(np.uint8) * 255
    # Always remove tiny connected components (salt noise).
    # Users can tune strength via --min_cc_area; values <= 1 are clamped.
    out01 = filter_mask_remove_small_components(
        (out > 0).astype(np.uint8),
        min_area=max(4, int(min_cc_area)),
        connectivity=int(cc_connectivity),
    )
    out01 = filter_mask_remove_bloblike_components(
        out01,
        min_area=max(4, int(min_cc_area)),
        min_aspect_ratio=float(shape_min_aspect),
        max_fill_ratio=float(shape_max_fill),
        connectivity=int(cc_connectivity),
    )
    out = (out01 * 255).astype(np.uint8)
    if keep_elongated:
        out01 = filter_mask_keep_elongated(
            (out > 0).astype(np.uint8),
            min_aspect_ratio=float(min_aspect),
            min_area=int(min_area),
            max_area_ratio=float(max_area_ratio),
        )
        out = (out01 * 255).astype(np.uint8)

    mask_out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out, mode="L").save(mask_out)
    print(f"saved: {mask_out}")

    if overlay_out is not None:
        alpha_clamped = max(0.0, min(1.0, float(alpha)))
        base = img.convert("RGBA")
        m = (out > 0).astype(np.uint8)
        overlay = np.zeros((m.shape[0], m.shape[1], 4), dtype=np.uint8)
        overlay[..., 0] = 255
        overlay[..., 3] = (m * int(round(alpha_clamped * 255))).astype(np.uint8)
        blended = Image.alpha_composite(base, Image.fromarray(overlay, mode="RGBA")).convert("RGB")
        overlay_out.parent.mkdir(parents=True, exist_ok=True)
        blended.save(overlay_out)
        print(f"saved: {overlay_out}")


@torch.no_grad()
def main() -> None:
    args = _parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.weights, map_location="cpu")
    model, model_kind, patch, patch_ds, connectivity, _ = _load_model(args, ckpt, device)

    paths, single_mask, single_overlay = _collect_image_paths(args)
    out_dir = Path(args.out_dir).resolve() if str(args.out_dir).strip() else None

    thr = float(args.threshold)
    alpha = float(args.alpha)

    if len(paths) == 1 and single_mask is not None:
        _infer_one(
            model,
            model_kind,
            patch,
            patch_ds,
            connectivity,
            paths[0],
            single_mask,
            single_overlay,
            device=device,
            threshold=thr,
            alpha=alpha,
            keep_elongated=bool(args.keep_elongated),
            min_aspect=float(args.min_aspect),
            min_area=int(args.min_area),
            max_area_ratio=float(args.max_area_ratio),
            min_cc_area=int(args.min_cc_area),
            cc_connectivity=int(args.cc_connectivity),
            shape_min_aspect=float(args.shape_min_aspect),
            shape_max_fill=float(args.shape_max_fill),
            debug=bool(args.debug),
        )
        return

    assert out_dir is not None
    for ip in paths:
        stem = ip.stem
        mask_path = out_dir / f"{stem}_mask.png"
        overlay_path = (out_dir / f"{stem}_overlay.jpg") if bool(args.save_overlay) else None
        _infer_one(
            model,
            model_kind,
            patch,
            patch_ds,
            connectivity,
            ip,
            mask_path,
            overlay_path,
            device=device,
            threshold=thr,
            alpha=alpha,
            keep_elongated=bool(args.keep_elongated),
            min_aspect=float(args.min_aspect),
            min_area=int(args.min_area),
            max_area_ratio=float(args.max_area_ratio),
            min_cc_area=int(args.min_cc_area),
            cc_connectivity=int(args.cc_connectivity),
            shape_min_aspect=float(args.shape_min_aspect),
            shape_max_fill=float(args.shape_max_fill),
            debug=bool(args.debug),
        )


if __name__ == "__main__":
    main()
