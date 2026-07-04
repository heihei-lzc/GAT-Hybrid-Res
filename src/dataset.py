from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch import Tensor
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torchvision import transforms as T
from tqdm import tqdm

from .graph_builder import PatchGraphConfig, build_patch_graph


@dataclass(frozen=True)
class DatasetConfig:
    data_dir: str
    split: str  # train / val / test (labelme)
    patch: int = 16
    crack_ratio_threshold: float = 0.05
    cache: bool = True
    cache_dir: str = "cache"
    val_ratio: float = 0.2
    seed: int = 42
    # Optional: filter out noisy shapes in LabelMe polygons.
    # Typical cracks are thin and elongated. Small dots and large blobs are often noise.
    filter_shapes: bool = False
    min_aspect_ratio: float = 0.0  # keep if max(w/h, h/w) >= this; 0 disables
    min_area_ratio: float = 0.0  # keep if (poly_area / image_area) >= this; 0 disables
    max_area_ratio: float = 1.0  # keep if (poly_area / image_area) <= this; 1 disables
    # Hybrid node features: append per-patch grayscale thumbnail pixels (ds*ds)
    include_patch_pixels: bool = False
    patch_pixel_downsample: int = 8
    soft_labels: bool = False
    connectivity: int = 4  # 4 or 8 neighbors on patch grid


class CrackPatchGraphDataset(Dataset):
    def __init__(self, cfg: DatasetConfig):
        self.cfg = cfg
        self.root_dir = Path(cfg.data_dir)
        self.cache_root = Path(cfg.cache_dir)

        if not self.root_dir.exists():
            raise FileNotFoundError(f"missing data dir: {self.root_dir}")

        self.tf_img = T.Compose([T.ToTensor()])
        self.tf_mask = T.Compose([T.ToTensor()])

        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        # LabelMe flat layout (your dataset now):
        # data_dir/*.jpg
        # data_dir/*.json  (LabelMe)
        img_paths_all = sorted([p for p in self.root_dir.glob("*") if p.is_file() and p.suffix.lower() in exts])
        json_paths = {p.stem: p for p in self.root_dir.glob("*.json") if p.is_file()}

        pairs: list[tuple[Path, Path]] = []
        for ip in img_paths_all:
            jp = json_paths.get(ip.stem)
            if jp is not None:
                pairs.append((ip, jp))

        if not pairs:
            raise FileNotFoundError(f"no (image,json) pairs found in {self.root_dir}")

        # Deterministic split for quick sanity training on only-labeled subset
        # (If you later add more jsons, it remains stable with the same seed.)
        g = torch.Generator().manual_seed(int(self.cfg.seed))
        idx = torch.randperm(len(pairs), generator=g).tolist()
        n_val = int(round(len(pairs) * float(self.cfg.val_ratio)))
        n_val = max(1, min(len(pairs) - 1, n_val)) if len(pairs) >= 2 else 0
        val_set = set(idx[:n_val])

        if self.cfg.split == "train":
            self.pairs = [pairs[i] for i in idx if i not in val_set]
        elif self.cfg.split == "val":
            self.pairs = [pairs[i] for i in idx if i in val_set]
        elif self.cfg.split == "test":
            self.pairs = pairs
        else:
            raise ValueError("split must be one of: train, val, test")

        self.cfg_graph = PatchGraphConfig(
            patch=self.cfg.patch,
            crack_ratio_threshold=self.cfg.crack_ratio_threshold,
            include_patch_pixels=bool(self.cfg.include_patch_pixels),
            patch_pixel_downsample=int(self.cfg.patch_pixel_downsample),
            soft_labels=bool(self.cfg.soft_labels),
            connectivity=int(self.cfg.connectivity),
        )

        # Precompute + cache graphs to avoid rebuilding every epoch.
        self._data_list: list[Data] | None = None
        if self.cfg.cache:
            self._maybe_load_or_build_cache()

    def _cache_path(self) -> Path:
        pix_tag = ""
        if bool(self.cfg.include_patch_pixels):
            pix_tag = f"_px{int(self.cfg.patch_pixel_downsample)}"
        soft_tag = "_soft" if bool(self.cfg.soft_labels) else ""
        stem = (
            f"labelme_{self.cfg.split}_n{len(self.pairs)}_p{int(self.cfg.patch)}_t{self.cfg.crack_ratio_threshold:.4f}"
            f"_vr{float(self.cfg.val_ratio):.3f}_s{int(self.cfg.seed)}{pix_tag}{soft_tag}_imglab4.pt"
        )
        return self.cache_root / stem

    def _maybe_load_or_build_cache(self) -> None:
        self.cache_root.mkdir(parents=True, exist_ok=True)
        cp = self._cache_path()
        if cp.exists():
            obj = torch.load(cp, map_location="cpu")
            self._data_list = obj["data_list"]
            return

        data_list: list[Data] = []
        for ip, jp in tqdm(self.pairs, desc=f"caching {self.cfg.split}", leave=False):
            data_list.append(self._build_one(ip, jp))
        self._data_list = data_list
        torch.save({"data_list": data_list}, cp)

    @staticmethod
    def _parse_labelme_type_1_4(raw) -> int:
        """LabelMe polygon label 字段：1–4 分别对应四类裂缝；非法值回退为 1。"""
        try:
            v = int(float(str(raw).strip()))
            if 1 <= v <= 4:
                return v
        except (ValueError, TypeError, AttributeError):
            pass
        return 1

    def _read_labelme(self, json_path: Path) -> dict:
        obj = json.loads(json_path.read_text(encoding="utf-8", errors="ignore"))
        if not isinstance(obj, dict) or "shapes" not in obj:
            raise ValueError(f"invalid labelme json: {json_path}")
        return obj

    @staticmethod
    def _poly_area(poly: list[tuple[float, float]]) -> float:
        # Shoelace formula; returns absolute area in pixel^2
        if len(poly) < 3:
            return 0.0
        s = 0.0
        for (x0, y0), (x1, y1) in zip(poly, poly[1:] + [poly[0]]):
            s += x0 * y1 - x1 * y0
        return abs(s) * 0.5

    def _keep_poly(self, poly: list[tuple[float, float]], image_w: int, image_h: int) -> bool:
        if not self.cfg.filter_shapes:
            return True
        if len(poly) < 3:
            return False

        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        w = float(max(xs) - min(xs))
        h = float(max(ys) - min(ys))
        if w <= 1e-6 or h <= 1e-6:
            return False

        aspect = max(w / h, h / w)
        if float(self.cfg.min_aspect_ratio) > 0.0 and aspect < float(self.cfg.min_aspect_ratio):
            return False

        area = self._poly_area(poly)
        img_area = float(max(1, int(image_w) * int(image_h)))
        area_ratio = area / img_area
        if float(self.cfg.min_area_ratio) > 0.0 and area_ratio < float(self.cfg.min_area_ratio):
            return False
        if float(self.cfg.max_area_ratio) < 1.0 and area_ratio > float(self.cfg.max_area_ratio):
            return False

        if not math.isfinite(aspect) or not math.isfinite(area_ratio):
            return False
        return True

    @staticmethod
    def _dominant_image_crack_label_1_4(polys: list[tuple[list[tuple[float, float]], int]]) -> int:
        """整图裂缝类型 1–4：对保留后的各多边形按其 label 累加面积，取面积和最大的一类（与分类数据集「按面积主导」一致）。"""
        areas = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
        for poly, tid in polys:
            a = CrackPatchGraphDataset._poly_area(poly)
            if tid in areas:
                areas[tid] += float(a)
        best_t = 1
        best_a = -1.0
        for t, a in areas.items():
            if a > best_a:
                best_a = a
                best_t = int(t)
        if best_a <= 0.0:
            return 1
        return int(best_t)

    def _build_one(self, ip: Path, jp: Path) -> Data:
        img = Image.open(ip).convert("RGB")
        img_t: Tensor = self.tf_img(img)  # [3,H,W] float [0,1]

        w, h = img.size
        obj = self._read_labelme(jp)
        shapes = obj.get("shapes", [])

        mask = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(mask)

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
            if self._keep_poly(poly, image_w=w, image_h=h):
                tid = self._parse_labelme_type_1_4(sh.get("label", "1"))
                polys.append((poly, tid))

        img_crack_label = self._dominant_image_crack_label_1_4(polys) if polys else 1

        for poly, _tid in polys:
            draw.polygon(poly, fill=255)

        mask_t: Tensor = self.tf_mask(mask)  # [1,H,W] float in [0,1]

        x, edge_index, y, meta = build_patch_graph(img_t, mask_t, self.cfg_graph)
        assert y is not None

        data = Data(x=x, edge_index=edge_index, y=y)
        data.image_crack_label = torch.tensor([int(img_crack_label)], dtype=torch.long)
        data.image_path = str(ip)
        data.labelme_json = str(jp)
        data.meta = meta  # (H,W,Hp,Wp)
        data.patch = int(self.cfg.patch)
        return data

    def __len__(self) -> int:
        if self._data_list is not None:
            return len(self._data_list)
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Data:
        if self._data_list is not None:
            # PyG Data.to(...) is in-place; returning a clone prevents accidental
            # device mutations of the cached dataset items (e.g. during visualization).
            return self._data_list[idx].clone()
        ip, jp = self.pairs[idx]
        return self._build_one(ip, jp)

