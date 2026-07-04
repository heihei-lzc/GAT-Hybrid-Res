"""
In-process inference for the Web UI: avoids spawning a new Python interpreter per job
(re-importing torch + reloading weights), with small LRU caches for detection / det+cls models.
"""

from __future__ import annotations

import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision import transforms as T

from src.graph_builder import (
    PatchGraphConfig,
    build_patch_graph,
    filter_mask_keep_elongated,
    filter_mask_remove_bloblike_components,
    filter_mask_remove_small_components,
    patch_probs_to_mask,
)
from src.infer import _infer_one, _load_model
from src.model import build_model
from src.predict_det_cls import _build_cls_model, _load_font

INFER_LOCK = threading.RLock()
_MAX_CACHE = 2

_det_cache: OrderedDict[tuple, tuple] = OrderedDict()
_detcls_cache: OrderedDict[tuple, "DetClsBundle"] = OrderedDict()


def _mtime_ns(p: Path) -> int:
    return int(p.stat().st_mtime_ns)


def _cache_touch(od: OrderedDict, key: tuple, value) -> None:
    od[key] = value
    od.move_to_end(key)
    while len(od) > _MAX_CACHE:
        od.popitem(last=False)


@dataclass
class DetClsBundle:
    det_model: torch.nn.Module
    cls_model: torch.nn.Module
    model_kind: str
    patch: int
    patch_ds: int
    conn: int
    tf_img: T.Compose
    tf_mask: T.Compose
    in_channels: int
    id2name: dict
    font: Any
    device: torch.device


def _det_cache_key(weights: Path, connectivity: int | None, device: torch.device) -> tuple:
    return (str(weights.resolve()), _mtime_ns(weights), connectivity, str(device))


def _get_det_bundle(
    weights: Path,
    connectivity: int | None,
    device: torch.device,
    log: Callable[[str], None],
) -> tuple[torch.nn.Module, str, int, int, int]:
    key = _det_cache_key(weights, connectivity, device)
    with INFER_LOCK:
        if key in _det_cache:
            _det_cache.move_to_end(key)
            log(f"[cache] 复用检测模型 {weights.name}\n")
            t = _det_cache[key]
            return t[0], t[1], t[2], t[3], t[4]

    log(f"[cache] 加载检测模型 {weights.name} …\n")
    try:
        ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(weights, map_location="cpu")
    args_ns = SimpleNamespace(model="", hidden=0, patch=0, patch_ds=0, connectivity=connectivity)
    model, model_kind, patch, patch_ds, conn_res, _ = _load_model(args_ns, ckpt, device)
    bundle = (model, model_kind, patch, patch_ds, conn_res)
    with INFER_LOCK:
        _cache_touch(_det_cache, key, bundle)
    return bundle


def _detcls_cache_key(
    det_w: Path,
    cls_w: Path,
    connectivity: int | None,
    device: torch.device,
) -> tuple:
    return (
        str(det_w.resolve()),
        _mtime_ns(det_w),
        str(cls_w.resolve()),
        _mtime_ns(cls_w),
        connectivity,
        str(device),
    )


def _get_detcls_bundle(
    det_weights: Path,
    cls_weights: Path,
    connectivity: int | None,
    device: torch.device,
    log: Callable[[str], None],
) -> DetClsBundle:
    key = _detcls_cache_key(det_weights, cls_weights, connectivity, device)
    with INFER_LOCK:
        if key in _detcls_cache:
            _detcls_cache.move_to_end(key)
            log(f"[cache] 复用检测+分类模型\n")
            return _detcls_cache[key]

    log(f"[cache] 加载检测+分类模型 …\n")
    try:
        det_ckpt = torch.load(det_weights, map_location="cpu", weights_only=False)
    except TypeError:
        det_ckpt = torch.load(det_weights, map_location="cpu")
    model_kind = str(det_ckpt.get("model", "gat"))
    in_dim = int(det_ckpt["in_dim"])
    hidden = int(det_ckpt.get("hidden", 64))
    patch = int(det_ckpt.get("patch", 16))
    handcrafted_dim = int(det_ckpt.get("handcrafted_dim", 17))
    patch_ds = int(det_ckpt.get("patch_ds", 8))
    conn = int(connectivity) if connectivity is not None else int(det_ckpt.get("connectivity", 4))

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

    try:
        cls_ckpt = torch.load(cls_weights, map_location="cpu", weights_only=False)
    except TypeError:
        cls_ckpt = torch.load(cls_weights, map_location="cpu")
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

    b = DetClsBundle(
        det_model=det_model,
        cls_model=cls_model,
        model_kind=model_kind,
        patch=patch,
        patch_ds=patch_ds,
        conn=conn,
        tf_img=tf_img,
        tf_mask=tf_mask,
        in_channels=in_channels,
        id2name=id2name if isinstance(id2name, dict) else {0: "横向", 1: "纵向", 2: "斜向", 3: "网状"},
        font=font,
        device=device,
    )
    with INFER_LOCK:
        _cache_touch(_detcls_cache, key, b)
    return b


def run_detection(
    *,
    weights: Path,
    image_paths: list[Path],
    out_dir: Path,
    save_overlay: bool,
    threshold: float,
    connectivity: int | None,
    log: Callable[[str], None],
    progress: Callable[[int, int], None],
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    total = max(1, len(image_paths))

    with INFER_LOCK:
        model, model_kind, patch, patch_ds, conn_res = _get_det_bundle(weights, connectivity, device, log)

        thr = float(threshold)
        alpha = 0.45
        for i, ip in enumerate(image_paths):
            stem = ip.stem
            mask_path = out_dir / f"{stem}_mask.png"
            overlay_path = (out_dir / f"{stem}_overlay.jpg") if save_overlay else None
            _infer_one(
                model,
                model_kind,
                patch,
                patch_ds,
                conn_res,
                ip,
                mask_path,
                overlay_path,
                device=device,
                threshold=thr,
                alpha=alpha,
                keep_elongated=False,
                min_aspect=6.0,
                min_area=20,
                max_area_ratio=0.02,
                min_cc_area=1024,
                cc_connectivity=4,
                shape_min_aspect=3.0,
                shape_max_fill=0.35,
                debug=False,
            )
            log(f"saved: {mask_path}\n")
            if overlay_path is not None:
                log(f"saved: {overlay_path}\n")
            progress(i + 1, total)


def run_det_cls(
    *,
    det_weights: Path,
    cls_weights: Path,
    image_paths: list[Path],
    out_dir: Path,
    threshold: float,
    connectivity: int | None,
    log: Callable[[str], None],
    progress: Callable[[int, int], None],
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    total = max(1, len(image_paths))

    args = SimpleNamespace(
        threshold=float(threshold),
        alpha=0.45,
        connectivity=connectivity,
        keep_elongated=False,
        min_aspect=6.0,
        min_area=20,
        max_area_ratio=0.02,
        min_cc_area=1024,
        cc_connectivity=4,
        shape_min_aspect=3.0,
        shape_max_fill=0.35,
    )

    with INFER_LOCK:
        b = _get_detcls_bundle(det_weights, cls_weights, connectivity, device, log)
        alpha = max(0.0, min(1.0, float(args.alpha)))

        for i, ip in enumerate(image_paths):
            img = Image.open(ip).convert("RGB")
            img_t = T.ToTensor()(img)
            cfg_graph = PatchGraphConfig(
                patch=b.patch,
                include_patch_pixels=("hybrid" in b.model_kind.lower()),
                patch_pixel_downsample=b.patch_ds,
                connectivity=b.conn,
            )
            x, edge_index, _, meta = build_patch_graph(img_t, None, cfg_graph)
            logits = b.det_model(x.to(b.device), edge_index.to(b.device))
            probs = torch.sigmoid(logits).detach().cpu()

            mask = patch_probs_to_mask(probs, meta=meta, patch=b.patch)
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

            x3 = b.tf_img(img)
            if int(b.in_channels) == 4:
                m_img = Image.open(mask_path).convert("L")
                m1 = b.tf_mask(m_img)
                x_in = torch.cat([x3, m1], dim=0).unsqueeze(0).to(b.device)
            else:
                x_in = x3.unsqueeze(0).to(b.device)

            logits_c = b.cls_model(x_in)
            probs_c = torch.softmax(logits_c, dim=-1)[0].detach().cpu()
            pred = int(probs_c.argmax().item())
            conf = float(probs_c[pred].item())
            pred_name = b.id2name.get(pred, str(pred))

            final_overlay = blended.convert("RGBA")
            draw = ImageDraw.Draw(final_overlay)
            text = f"类型：{pred+1}.{pred_name}  置信度：{conf:.3f}"
            pad = 10
            bbox = draw.textbbox((pad, pad), text, font=b.font)
            x0, y0, x1, y1 = bbox
            bg = Image.new("RGBA", (x1 - x0 + 16, y1 - y0 + 16), (255, 255, 255, 180))
            final_overlay.alpha_composite(bg, dest=(pad - 8, pad - 8))
            draw = ImageDraw.Draw(final_overlay)
            draw.text((pad, pad), text, fill=(0, 0, 0, 255), font=b.font)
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

            log(f"{ip.name}: pred_type_id={pred+1} pred_name={pred_name} conf={conf:.4f}\n")
            log(f"  saved: {mask_path}\n")
            log(f"  saved: {overlay_path}\n")
            log(f"  saved: {summary_path}\n")
            progress(i + 1, total)
