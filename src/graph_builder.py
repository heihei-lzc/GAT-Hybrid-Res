from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class PatchGraphConfig:
    patch: int = 16
    crack_ratio_threshold: float = 0.05  # patch 内裂缝像素占比超过该阈值 => 节点为裂缝
    include_patch_pixels: bool = False
    patch_pixel_downsample: int = 8  # per-patch grayscale thumbnail size (d x d)
    soft_labels: bool = False  # if True: y = crack pixel ratio in patch (0..1), else hard 0/1 threshold
    connectivity: int = 4  # 4-neighbor or 8-neighbor grid graph


def _to_numpy_u8_rgb(img: Tensor) -> np.ndarray:
    """
    img: torch.Tensor, shape [3,H,W], float in [0,1] or uint8
    returns: np.uint8, shape [H,W,3]
    """
    if img.dtype != torch.uint8:
        img = (img.clamp(0, 1) * 255.0).to(torch.uint8)
    img = img.permute(1, 2, 0).contiguous()
    return img.cpu().numpy()


def _to_numpy_u8_mask(mask: Tensor) -> np.ndarray:
    """
    mask: torch.Tensor, shape [1,H,W] or [H,W], values 0/1 or 0/255
    returns: np.uint8, shape [H,W], values 0/1
    """
    if mask.ndim == 3:
        mask = mask[0]
    m = mask.detach().cpu()
    if m.dtype != torch.uint8:
        m = (m > 0.5).to(torch.uint8)
    else:
        m = (m > 0).to(torch.uint8)
    return m.numpy()


def build_patch_graph(
    image_chw: Tensor,
    mask: Tensor | None,
    cfg: PatchGraphConfig,
) -> tuple[Tensor, Tensor, Tensor | None, tuple[int, int, int, int]]:
    """
    将图像构建成 patch 网格图：
    - 节点：patch
    - 边：4 邻接
    - 特征：颜色均值/方差 + 梯度统计（对裂缝这种细长结构通常有效）

    Returns:
      x: [num_nodes, num_features]
      edge_index: [2, num_edges]
      y: [num_nodes] float (0/1) or None
      meta: (H, W, Hp, Wp) 其中 Hp/Wp 是 padding 后尺寸
    """
    assert image_chw.ndim == 3 and image_chw.shape[0] == 3, "image must be [3,H,W]"
    p = int(cfg.patch)
    assert p > 0
    conn = int(cfg.connectivity)
    if conn not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    ds = int(cfg.patch_pixel_downsample)
    if bool(cfg.include_patch_pixels):
        if ds <= 0:
            raise ValueError("patch_pixel_downsample must be > 0 when include_patch_pixels=True")

    img = _to_numpy_u8_rgb(image_chw)
    H, W, _ = img.shape
    Hp = int(np.ceil(H / p) * p)
    Wp = int(np.ceil(W / p) * p)

    if Hp != H or Wp != W:
        # Avoid "black padding" artifacts near right/bottom borders:
        # replicate edge pixels so gradients/statistics remain consistent.
        pad_h = int(Hp - H)
        pad_w = int(Wp - W)
        img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")

    # 灰度用于梯度统计
    gray = (0.2989 * img[..., 0] + 0.5870 * img[..., 1] + 0.1140 * img[..., 2]).astype(np.float32)
    # 简单 Sobel-ish 梯度（不依赖 opencv）
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    grad_mag = np.sqrt(gx * gx + gy * gy)
    # 方向（-pi, pi]
    grad_ang = np.arctan2(gy, gx).astype(np.float32)

    nH = Hp // p
    nW = Wp // p
    num_nodes = nH * nW

    feats: list[list[float]] = []
    labels: list[float] = []

    mask_np = None
    if mask is not None:
        mask_np = _to_numpy_u8_mask(mask)
        if mask_np.shape != (H, W):
            raise ValueError(f"mask shape {mask_np.shape} must match image {(H, W)}")
        if Hp != H or Wp != W:
            m2 = np.zeros((Hp, Wp), dtype=np.uint8)
            m2[:H, :W] = mask_np
            mask_np = m2

    for i in range(nH):
        for j in range(nW):
            y0, y1 = i * p, (i + 1) * p
            x0, x1 = j * p, (j + 1) * p
            patch = img[y0:y1, x0:x1, :].astype(np.float32) / 255.0
            patch_gray = gray[y0:y1, x0:x1]
            patch_grad = grad_mag[y0:y1, x0:x1]
            patch_ang = grad_ang[y0:y1, x0:x1]

            mean_rgb = patch.reshape(-1, 3).mean(axis=0)
            std_rgb = patch.reshape(-1, 3).std(axis=0)

            # 梯度与纹理统计（裂缝通常高频/高梯度）
            g_mean = float(patch_grad.mean())
            g_std = float(patch_grad.std())
            g_p95 = float(np.percentile(patch_grad, 95))
            # 边缘密度（超过阈值的像素比例）
            edge_density = float((patch_grad > 20.0).mean())
            # 灰度方差（纹理强度）
            v_gray = float(patch_gray.var())

            # 方向直方图（4 bins），对细长裂缝更敏感
            # bins: [-pi,-pi/2), [-pi/2,0), [0,pi/2), [pi/2,pi]
            bins = [-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi]
            h4, _ = np.histogram(patch_ang.reshape(-1), bins=bins)
            h4 = h4.astype(np.float32)
            h4 = (h4 / (h4.sum() + 1e-6)).tolist()

            # 位置编码（归一化 patch 中心坐标）
            cx = (j + 0.5) / float(nW)
            cy = (i + 0.5) / float(nH)

            row = [
                float(mean_rgb[0]),
                float(mean_rgb[1]),
                float(mean_rgb[2]),
                float(std_rgb[0]),
                float(std_rgb[1]),
                float(std_rgb[2]),
                g_mean,
                g_std,
                g_p95,
                v_gray,
                edge_density,
                float(h4[0]),
                float(h4[1]),
                float(h4[2]),
                float(h4[3]),
                float(cx),
                float(cy),
            ]

            if bool(cfg.include_patch_pixels):
                # Build a tiny grayscale thumbnail by average pooling into ds x ds bins.
                # This lets the downstream model learn a CNN feature extractor.
                pg = patch_gray.astype(np.float32)
                # Normalize to roughly [0,1]
                pg = np.clip(pg / 255.0, 0.0, 1.0)
                thumb = np.zeros((ds, ds), dtype=np.float32)
                for yy in range(ds):
                    y0b = int(round(yy * p / ds))
                    y1b = int(round((yy + 1) * p / ds))
                    y1b = max(y1b, y0b + 1)
                    y1b = min(y1b, p)
                    for xx in range(ds):
                        x0b = int(round(xx * p / ds))
                        x1b = int(round((xx + 1) * p / ds))
                        x1b = max(x1b, x0b + 1)
                        x1b = min(x1b, p)
                        block = pg[y0b:y1b, x0b:x1b]
                        thumb[yy, xx] = float(block.mean()) if block.size else 0.0
                row.extend(thumb.reshape(-1).tolist())

            feats.append(row)

            if mask_np is not None:
                m_patch = mask_np[y0:y1, x0:x1]
                ratio = float(m_patch.mean())
                if bool(cfg.soft_labels):
                    labels.append(float(np.clip(ratio, 0.0, 1.0)))
                else:
                    labels.append(1.0 if ratio >= cfg.crack_ratio_threshold else 0.0)

    x = torch.tensor(np.asarray(feats, dtype=np.float32))
    y = torch.tensor(np.asarray(labels, dtype=np.float32)) if mask_np is not None else None

    # Grid edges (undirected as two directed edges)
    edges = []
    def nid(ii: int, jj: int) -> int:
        return ii * nW + jj

    for ii in range(nH):
        for jj in range(nW):
            u = nid(ii, jj)
            if jj + 1 < nW:
                v = nid(ii, jj + 1)
                edges.append((u, v))
                edges.append((v, u))
            if ii + 1 < nH:
                v = nid(ii + 1, jj)
                edges.append((u, v))
                edges.append((v, u))
            if conn == 8:
                # diagonals
                if (ii + 1 < nH) and (jj + 1 < nW):
                    v = nid(ii + 1, jj + 1)
                    edges.append((u, v))
                    edges.append((v, u))
                if (ii + 1 < nH) and (jj - 1 >= 0):
                    v = nid(ii + 1, jj - 1)
                    edges.append((u, v))
                    edges.append((v, u))

    edge_index = torch.tensor(np.asarray(edges, dtype=np.int64)).t().contiguous()
    return x, edge_index, y, (H, W, Hp, Wp)


def patch_probs_to_mask(
    probs: Tensor,
    meta: tuple[int, int, int, int],
    patch: int,
) -> Tensor:
    """
    probs: [num_nodes] sigmoid probabilities
    returns: mask [H,W] float in [0,1]
    """
    H, W, Hp, Wp = meta
    p = int(patch)
    nH = Hp // p
    nW = Wp // p
    if probs.numel() != nH * nW:
        raise ValueError("probs size mismatch with meta/patch")

    grid = probs.reshape(nH, nW)
    # nearest upsample by repeat
    mask = grid.repeat_interleave(p, dim=0).repeat_interleave(p, dim=1)
    mask = mask[:H, :W]
    return mask


def filter_mask_keep_elongated(
    mask_u8: np.ndarray,
    *,
    min_aspect_ratio: float = 6.0,
    min_area: int = 20,
    max_area_ratio: float = 0.02,
) -> np.ndarray:
    """
    Keep only elongated connected components in a binary mask.
    - mask_u8: [H,W] uint8 (0/1 or 0/255)
    returns: [H,W] uint8 0/1
    """
    m = (mask_u8 > 0).astype(np.uint8)
    H, W = int(m.shape[0]), int(m.shape[1])
    max_area = int(round(float(max_area_ratio) * float(H * W)))
    max_area = max(1, max_area)

    visited = np.zeros_like(m, dtype=np.uint8)
    out = np.zeros_like(m, dtype=np.uint8)

    def neighbors(y: int, x: int):
        if x > 0:
            yield y, x - 1
        if x + 1 < W:
            yield y, x + 1
        if y > 0:
            yield y - 1, x
        if y + 1 < H:
            yield y + 1, x

    for y0 in range(H):
        for x0 in range(W):
            if m[y0, x0] == 0 or visited[y0, x0] != 0:
                continue
            # BFS for one component
            stack = [(y0, x0)]
            visited[y0, x0] = 1
            coords = []
            minx = maxx = x0
            miny = maxy = y0
            while stack:
                y, x = stack.pop()
                coords.append((y, x))
                if x < minx:
                    minx = x
                if x > maxx:
                    maxx = x
                if y < miny:
                    miny = y
                if y > maxy:
                    maxy = y
                for ny, nx in neighbors(y, x):
                    if m[ny, nx] != 0 and visited[ny, nx] == 0:
                        visited[ny, nx] = 1
                        stack.append((ny, nx))

            area = len(coords)
            if area < int(min_area) or area > max_area:
                continue
            bw = float(maxx - minx + 1)
            bh = float(maxy - miny + 1)
            if bw <= 0 or bh <= 0:
                continue
            aspect = max(bw / bh, bh / bw)
            if aspect < float(min_aspect_ratio):
                continue
            for y, x in coords:
                out[y, x] = 1

    return out


def filter_mask_remove_small_components(
    mask_u8: np.ndarray,
    *,
    min_area: int = 20,
    connectivity: int = 4,
) -> np.ndarray:
    """
    Remove tiny connected components (salt noise) from a binary mask.
    - mask_u8: [H,W] uint8 (0/1 or 0/255)
    returns: [H,W] uint8 0/1
    """
    m = (mask_u8 > 0).astype(np.uint8)
    H, W = int(m.shape[0]), int(m.shape[1])
    min_area = int(min_area)
    if min_area <= 1:
        return m

    conn = int(connectivity)
    if conn not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")

    visited = np.zeros_like(m, dtype=np.uint8)
    out = np.zeros_like(m, dtype=np.uint8)

    def neighbors4(y: int, x: int):
        if x > 0:
            yield y, x - 1
        if x + 1 < W:
            yield y, x + 1
        if y > 0:
            yield y - 1, x
        if y + 1 < H:
            yield y + 1, x

    def neighbors8(y: int, x: int):
        yield from neighbors4(y, x)
        if y > 0 and x > 0:
            yield y - 1, x - 1
        if y > 0 and x + 1 < W:
            yield y - 1, x + 1
        if y + 1 < H and x > 0:
            yield y + 1, x - 1
        if y + 1 < H and x + 1 < W:
            yield y + 1, x + 1

    nb = neighbors8 if conn == 8 else neighbors4

    for y0 in range(H):
        for x0 in range(W):
            if m[y0, x0] == 0 or visited[y0, x0] != 0:
                continue
            stack = [(y0, x0)]
            visited[y0, x0] = 1
            coords = []
            while stack:
                y, x = stack.pop()
                coords.append((y, x))
                for ny, nx in nb(y, x):
                    if m[ny, nx] != 0 and visited[ny, nx] == 0:
                        visited[ny, nx] = 1
                        stack.append((ny, nx))

            if len(coords) < min_area:
                continue
            for y, x in coords:
                out[y, x] = 1

    return out

def filter_mask_remove_bloblike_components(
    mask_u8: np.ndarray,
    *,
    min_area: int = 300,
    min_aspect_ratio: float = 3.0,
    max_fill_ratio: float = 0.35,
    connectivity: int = 4,
) -> np.ndarray:
    """
    Remove blob-like components (typical false positives) based on simple shape cues.

    Heuristic:
    - For each connected component, compute bbox aspect ratio and fill ratio:
        aspect = max(bw/bh, bh/bw)
        fill = area / (bw*bh)
    - Keep component if:
        area >= min_area AND (aspect >= min_aspect_ratio OR fill <= max_fill_ratio)

    This is designed to suppress compact "paint-like" blobs while keeping thin cracks.
    - mask_u8: [H,W] uint8 (0/1 or 0/255)
    returns: [H,W] uint8 0/1
    """
    m = (mask_u8 > 0).astype(np.uint8)
    H, W = int(m.shape[0]), int(m.shape[1])
    min_area = int(min_area)
    if min_area <= 1:
        min_area = 2

    conn = int(connectivity)
    if conn not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")

    visited = np.zeros_like(m, dtype=np.uint8)
    out = np.zeros_like(m, dtype=np.uint8)

    def neighbors4(y: int, x: int):
        if x > 0:
            yield y, x - 1
        if x + 1 < W:
            yield y, x + 1
        if y > 0:
            yield y - 1, x
        if y + 1 < H:
            yield y + 1, x

    def neighbors8(y: int, x: int):
        yield from neighbors4(y, x)
        if y > 0 and x > 0:
            yield y - 1, x - 1
        if y > 0 and x + 1 < W:
            yield y - 1, x + 1
        if y + 1 < H and x > 0:
            yield y + 1, x - 1
        if y + 1 < H and x + 1 < W:
            yield y + 1, x + 1

    nb = neighbors8 if conn == 8 else neighbors4

    for y0 in range(H):
        for x0 in range(W):
            if m[y0, x0] == 0 or visited[y0, x0] != 0:
                continue
            stack = [(y0, x0)]
            visited[y0, x0] = 1
            coords = []
            minx = maxx = x0
            miny = maxy = y0
            while stack:
                y, x = stack.pop()
                coords.append((y, x))
                if x < minx:
                    minx = x
                if x > maxx:
                    maxx = x
                if y < miny:
                    miny = y
                if y > maxy:
                    maxy = y
                for ny, nx in nb(y, x):
                    if m[ny, nx] != 0 and visited[ny, nx] == 0:
                        visited[ny, nx] = 1
                        stack.append((ny, nx))

            area = int(len(coords))
            if area < min_area:
                continue
            bw = float(maxx - minx + 1)
            bh = float(maxy - miny + 1)
            if bw <= 0.0 or bh <= 0.0:
                continue
            aspect = max(bw / bh, bh / bw)
            fill = float(area) / float(bw * bh)

            if not (aspect >= float(min_aspect_ratio) or fill <= float(max_fill_ratio)):
                continue
            for y, x in coords:
                out[y, x] = 1

    return out


