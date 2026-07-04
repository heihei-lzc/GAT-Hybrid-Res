from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision import models, transforms as T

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
    p = argparse.ArgumentParser(description="One-shot crack detection + whole-image crack-type classification.")
    p.add_argument("--image", type=str, default="", help="Single input image path.")
    p.add_argument("--images", type=str, nargs="+", default=None, help="One or more image paths.")
    p.add_argument("--input_dir", type=str, default="", help="Directory of images to process.")
    p.add_argument("--out_dir", type=str, required=True, help="Output directory.")

    # Detection
    p.add_argument("--det_weights", type=str, required=True, help="Detection weights: runs/.../model.pt")
    p.add_argument("--threshold", type=float, default=0.5, help="Detection threshold on patch probabilities.")
    p.add_argument("--alpha", type=float, default=0.45, help="Overlay alpha for crack (0..1).")
    p.add_argument("--connectivity", type=int, default=None, choices=[4, 8], help="Override patch graph connectivity.")
    p.add_argument("--keep_elongated", action="store_true", default=False)
    p.add_argument("--min_aspect", type=float, default=6.0)
    p.add_argument("--min_area", type=int, default=20)
    p.add_argument("--max_area_ratio", type=float, default=0.02)

    # Noise filtering (same meaning as infer.py)
    p.add_argument("--min_cc_area", type=int, default=1024, help="Remove tiny connected components below this pixel area.")
    p.add_argument("--cc_connectivity", type=int, default=4, choices=[4, 8], help="Connectivity for component filtering.")
    p.add_argument("--shape_min_aspect", type=float, default=3.0)
    p.add_argument("--shape_max_fill", type=float, default=0.35)

    # Classification
    p.add_argument("--cls_weights", type=str, required=True, help="Classification weights: runs_cls/.../model_cls.pt")
    return p.parse_args()


def _build_cls_model(arch: str, *, in_channels: int) -> torch.nn.Module:
    arch = str(arch).lower().strip()
    if arch == "resnet18":
        m = models.resnet18(weights=None)
        if int(in_channels) != 3:
            conv1 = m.conv1
            m.conv1 = torch.nn.Conv2d(
                int(in_channels),
                int(conv1.out_channels),
                kernel_size=conv1.kernel_size,
                stride=conv1.stride,
                padding=conv1.padding,
                bias=False,
            )
        m.fc = torch.nn.Linear(int(m.fc.in_features), 4)
        return m
    if arch == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights=None)
        if int(in_channels) != 3:
            conv0 = m.features[0][0]
            m.features[0][0] = torch.nn.Conv2d(
                int(in_channels),
                int(conv0.out_channels),
                kernel_size=conv0.kernel_size,
                stride=conv0.stride,
                padding=conv0.padding,
                bias=False,
            )
        m.classifier[-1] = torch.nn.Linear(int(m.classifier[-1].in_features), 4)
        return m
    raise ValueError("unsupported arch")


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    # Prefer Chinese-capable fonts on Windows.
    for name in ["msyh.ttc", "msyhbd.ttc", "simhei.ttf", "simsun.ttc", "arial.ttf"]:
        try:
            return ImageFont.truetype(name, int(size))
        except Exception:
            continue
    return ImageFont.load_default()


def _collect_image_paths(args: argparse.Namespace) -> list[Path]:
    paths: list[Path] = []
    if args.images:
        for s in args.images:
            p = Path(s).expanduser().resolve()
            if not p.is_file():
                raise FileNotFoundError(f"not a file: {p}")
            paths.append(p)
        return paths

    if str(args.input_dir).strip():
        d = Path(args.input_dir).expanduser().resolve()
        if not d.is_dir():
            raise NotADirectoryError(f"not a directory: {d}")
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix.lower() in _IMAGE_EXTS:
                paths.append(p)
        if not paths:
            raise FileNotFoundError(f"no images with extensions {_IMAGE_EXTS} in {d}")
        return paths

    if str(args.image).strip():
        p = Path(args.image).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"not a file: {p}")
        return [p]

    raise ValueError("Provide one of: --image | --images ... | --input_dir ...")


@torch.no_grad()
def main() -> None:
    args = _parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = _collect_image_paths(args)

    # ---------- Detection ----------
    det_ckpt = torch.load(args.det_weights, map_location="cpu")
    model_kind = str(det_ckpt.get("model", "gat"))
    in_dim = int(det_ckpt["in_dim"])
    hidden = int(det_ckpt.get("hidden", 64))
    patch = int(det_ckpt.get("patch", 16))
    handcrafted_dim = int(det_ckpt.get("handcrafted_dim", 17))
    patch_ds = int(det_ckpt.get("patch_ds", 8))
    conn = int(args.connectivity) if args.connectivity is not None else int(det_ckpt.get("connectivity", 4))

    if "hybrid" in model_kind.lower():
        det_model = build_model(
            model_kind,
            in_dim=in_dim,
            hidden_dim=hidden,
            handcrafted_dim=handcrafted_dim,
            patch_ds=patch_ds,
        ).to(device)
    else:
        det_model = build_model(model_kind, in_dim=in_dim, hidden_dim=hidden).to(device)
    det_model.load_state_dict(det_ckpt["state_dict"], strict=True)
    det_model.eval()

    # ---------- Classification ----------
    cls_ckpt = torch.load(args.cls_weights, map_location="cpu")
    arch = str(cls_ckpt.get("arch", "mobilenet_v3_small"))
    image_size = int(cls_ckpt.get("image_size", 224))
    in_channels = int(cls_ckpt.get("in_channels", 3))
    id2name = cls_ckpt.get("id2name", {0: "横向", 1: "纵向", 2: "斜向", 3: "网状"})

    cls_model = _build_cls_model(arch, in_channels=in_channels).to(device)
    cls_model.load_state_dict(cls_ckpt["state_dict"], strict=True)
    cls_model.eval()

    tf_img = T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    tf_mask = T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),
        ]
    )

    font = _load_font(22)
    alpha = max(0.0, min(1.0, float(args.alpha)))

    for ip in paths:
        img = Image.open(ip).convert("RGB")
        img_t = T.ToTensor()(img)
        cfg_graph = PatchGraphConfig(
            patch=patch,
            include_patch_pixels=("hybrid" in model_kind.lower()),
            patch_pixel_downsample=patch_ds,
            connectivity=conn,
        )
        x, edge_index, _, meta = build_patch_graph(img_t, None, cfg_graph)
        logits = det_model(x.to(device), edge_index.to(device))
        probs = torch.sigmoid(logits).detach().cpu()

        mask = patch_probs_to_mask(probs, meta=meta, patch=patch)
        out = (mask.numpy() >= float(args.threshold)).astype(np.uint8) * 255

        out01 = filter_mask_remove_small_components(
            (out > 0).astype(np.uint8),
            min_area=max(4, int(args.min_cc_area)),
            connectivity=int(args.cc_connectivity),
        )
        out01 = filter_mask_remove_bloblike_components(
            out01,
            min_area=max(4, int(args.min_cc_area)),
            min_aspect_ratio=float(args.shape_min_aspect),
            max_fill_ratio=float(args.shape_max_fill),
            connectivity=int(args.cc_connectivity),
        )
        if bool(args.keep_elongated):
            out01 = filter_mask_keep_elongated(
                out01,
                min_aspect_ratio=float(args.min_aspect),
                min_area=int(args.min_area),
                max_area_ratio=float(args.max_area_ratio),
            )
        out = (out01 * 255).astype(np.uint8)

        stem = ip.stem
        mask_path = out_dir / f"{stem}_mask.png"
        overlay_path = out_dir / f"{stem}_overlay.jpg"
        Image.fromarray(out, mode="L").save(mask_path)

        base = img.convert("RGBA")
        m = (out > 0).astype(np.uint8)
        overlay = np.zeros((m.shape[0], m.shape[1], 4), dtype=np.uint8)
        overlay[..., 0] = 255
        overlay[..., 3] = (m * int(round(alpha * 255))).astype(np.uint8)
        blended = Image.alpha_composite(base, Image.fromarray(overlay, mode="RGBA")).convert("RGB")

        x3 = tf_img(img)
        if int(in_channels) == 4:
            m_img = Image.open(mask_path).convert("L")
            m1 = tf_mask(m_img)
            x_in = torch.cat([x3, m1], dim=0).unsqueeze(0).to(device)
        else:
            x_in = x3.unsqueeze(0).to(device)

        logits_c = cls_model(x_in)
        probs_c = torch.softmax(logits_c, dim=-1)[0].detach().cpu()
        pred = int(probs_c.argmax().item())
        conf = float(probs_c[pred].item())
        pred_name = id2name.get(pred, str(pred))

        # Put result text at top-left on the detection overlay image.
        final_overlay = blended.convert("RGBA")
        draw = ImageDraw.Draw(final_overlay)
        text = f"类型：{pred+1}.{pred_name}  置信度：{conf:.3f}"
        pad = 10
        bbox = draw.textbbox((pad, pad), text, font=font)
        x0, y0, x1, y1 = bbox
        bg = Image.new("RGBA", (x1 - x0 + 16, y1 - y0 + 16), (255, 255, 255, 180))
        final_overlay.alpha_composite(bg, dest=(pad - 8, pad - 8))
        draw = ImageDraw.Draw(final_overlay)
        draw.text((pad, pad), text, fill=(0, 0, 0, 255), font=font)
        final_overlay.convert("RGB").save(overlay_path, quality=95)

        summary_path = out_dir / f"{stem}_result.txt"
        summary_path.write_text(
            f"det_mask={mask_path}\n"
            f"det_overlay={overlay_path}\n"
            f"pred_type_id={pred+1}\n"
            f"pred_name={pred_name}\n"
            f"conf={conf:.6f}\n",
            encoding="utf-8",
        )

        print(f"{ip.name}: pred_type_id={pred+1} pred_name={pred_name} conf={conf:.4f}")
        print(f"  saved: {mask_path}")
        print(f"  saved: {overlay_path}")
        print(f"  saved: {summary_path}")


if __name__ == "__main__":
    main()

