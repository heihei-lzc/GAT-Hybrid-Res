from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T
from tqdm import tqdm


_ID2NAME = {0: "横向", 1: "纵向", 2: "斜向", 3: "网状"}


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """
    Prefer Chinese-capable fonts on Windows to avoid tofu/garbled text.
    Falls back to PIL default if no ttf/ttc font is available.
    """
    candidates = [
        # Windows common Chinese fonts
        "msyh.ttc",  # Microsoft YaHei
        "msyhbd.ttc",
        "simhei.ttf",  # SimHei
        "simsun.ttc",  # SimSun
        "arial.ttf",
    ]
    for name in candidates:
        try:
            return ImageFont.truetype(name, int(size))
        except Exception:
            continue
    return ImageFont.load_default()


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train an independent crack-type classifier on crops built from LabelMe.")
    p.add_argument("--cls_data_dir", type=str, required=True, help="Folder produced by build_cls_dataset.py")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=0)

    p.add_argument("--arch", type=str, default="mobilenet_v3_small", choices=["mobilenet_v3_small", "resnet18"])
    p.add_argument("--image_size", type=int, default=160)
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--class_weight", type=str, default="auto", choices=["auto", "none"], help="Use inverse-freq class weights.")
    p.add_argument(
        "--use_mask",
        action="store_true",
        default=True,
        help="If labels.csv provides rel_mask, use RGB+Mask as 4-channel input.",
    )
    p.add_argument("--no-use_mask", dest="use_mask", action="store_false")

    # Evaluation / early stopping / visuals
    p.add_argument("--monitor", type=str, default="macro_f1", choices=["macro_f1", "acc", "loss"])
    p.add_argument("--early_stop", action="store_true", default=True)
    p.add_argument("--no-early_stop", dest="early_stop", action="store_false")
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--min_delta", type=float, default=1e-4)
    p.add_argument("--vis_every", type=int, default=1, help="Save validation visualizations every N epochs (0 disables).")
    p.add_argument("--vis_num", type=int, default=16, help="How many validation samples to visualize.")
    return p.parse_args()


@dataclass(frozen=True)
class _Row:
    rel_image: str
    rel_mask: str
    type_id: int
    split: str


def _read_rows(root: Path) -> list[_Row]:
    p = root / "labels.csv"
    if not p.is_file():
        raise FileNotFoundError(f"missing labels.csv: {p}")
    rows: list[_Row] = []
    with p.open("r", newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for d in r:
            rows.append(
                _Row(
                    rel_image=str(d["rel_image"]),
                    rel_mask=str(d.get("rel_mask", "")),
                    type_id=int(d["type_id"]),
                    split=str(d["split"]),
                )
            )
    if not rows:
        raise FileNotFoundError(f"empty labels.csv: {p}")
    return rows


class CrackTypeCropDataset(Dataset):
    def __init__(self, root: Path, rows: list[_Row], *, split: str, tf_img: T.Compose, tf_mask: T.Compose, use_mask: bool):
        self.root = Path(root)
        self.rows = [r for r in rows if r.split == split]
        if not self.rows:
            raise FileNotFoundError(f"no rows for split={split}")
        self.tf_img = tf_img
        self.tf_mask = tf_mask
        self.use_mask = bool(use_mask)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        img = Image.open(self.root / r.rel_image).convert("RGB")
        x = self.tf_img(img)
        if self.use_mask and str(r.rel_mask).strip():
            m = Image.open(self.root / r.rel_mask).convert("L")
            mt = self.tf_mask(m)  # [1,H,W] in [0,1]
            x = torch.cat([x, mt], dim=0)  # [4,H,W]
        y = int(r.type_id)
        return x, y

    def get_paths(self, idx: int) -> tuple[Path, Path | None]:
        r = self.rows[idx]
        ip = (self.root / r.rel_image).resolve()
        mp = (self.root / r.rel_mask).resolve() if str(r.rel_mask).strip() else None
        return ip, mp


def _build_model(arch: str, num_classes: int = 4, *, in_channels: int = 3) -> nn.Module:
    arch = str(arch).lower().strip()
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        if int(in_channels) != 3:
            conv1 = m.conv1
            m.conv1 = nn.Conv2d(
                int(in_channels),
                int(conv1.out_channels),
                kernel_size=conv1.kernel_size,
                stride=conv1.stride,
                padding=conv1.padding,
                bias=False,
            )
            with torch.no_grad():
                m.conv1.weight.zero_()
                m.conv1.weight[:, :3] = conv1.weight
                if int(in_channels) > 3:
                    # initialize extra channels as mean of RGB weights
                    mean_w = conv1.weight.mean(dim=1, keepdim=True)
                    for c in range(3, int(in_channels)):
                        m.conv1.weight[:, c : c + 1] = mean_w
        m.fc = nn.Linear(int(m.fc.in_features), int(num_classes))
        return m
    if arch == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        if int(in_channels) != 3:
            # first layer is a Conv2d inside features[0][0]
            conv0 = m.features[0][0]
            m.features[0][0] = nn.Conv2d(
                int(in_channels),
                int(conv0.out_channels),
                kernel_size=conv0.kernel_size,
                stride=conv0.stride,
                padding=conv0.padding,
                bias=False,
            )
            with torch.no_grad():
                m.features[0][0].weight.zero_()
                m.features[0][0].weight[:, :3] = conv0.weight
                if int(in_channels) > 3:
                    mean_w = conv0.weight.mean(dim=1, keepdim=True)
                    for c in range(3, int(in_channels)):
                        m.features[0][0].weight[:, c : c + 1] = mean_w
        m.classifier[-1] = nn.Linear(int(m.classifier[-1].in_features), int(num_classes))
        return m
    raise ValueError("unsupported arch")


@torch.no_grad()
def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    n = 0

    # Confusion for macro/weighted metrics
    C = 4
    cm = np.zeros((C, C), dtype=np.int64)
    loss_fn = nn.CrossEntropyLoss()

    for x, y in loader:
        x = x.to(device)
        y = torch.tensor(y, dtype=torch.long, device=device)
        logits = model(x)
        loss = loss_fn(logits, y)
        pred = logits.argmax(dim=1)
        correct += int((pred == y).sum().item())
        total += int(y.numel())
        loss_sum += float(loss.item()) * int(y.numel())
        n += int(y.numel())

        py = pred.detach().cpu().numpy()
        ty = y.detach().cpu().numpy()
        for a, b in zip(ty.tolist(), py.tolist()):
            cm[int(a), int(b)] += 1

    acc = float(correct) / float(max(1, total))

    per_class = []
    supports = cm.sum(axis=1).astype(np.float64)
    for c in range(C):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - cm[c, c])
        fn = float(cm[c, :].sum() - cm[c, c])
        prec = tp / (tp + fp + 1e-9)
        rec = tp / (tp + fn + 1e-9)
        f1 = 2 * prec * rec / (prec + rec + 1e-9)
        per_class.append({"precision": prec, "recall": rec, "f1": f1, "support": float(supports[c])})

    macro_f1 = float(np.mean([d["f1"] for d in per_class])) if per_class else float("nan")
    weighted_f1 = float(
        np.sum([d["f1"] * d["support"] for d in per_class]) / float(np.sum(supports) + 1e-9)
    )
    macro_prec = float(np.mean([d["precision"] for d in per_class])) if per_class else float("nan")
    macro_rec = float(np.mean([d["recall"] for d in per_class])) if per_class else float("nan")

    return {
        "loss": loss_sum / max(1, n),
        "acc": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "per_class": per_class,
        "cm": cm.tolist(),
    }


def _best_improved(cur: dict, best: dict | None, *, monitor: str, min_delta: float) -> bool:
    if best is None:
        return True
    key = str(monitor).lower()
    if key == "loss":
        return float(cur["loss"]) < float(best["loss"]) - float(min_delta)
    if key == "acc":
        return float(cur["acc"]) > float(best["acc"]) + float(min_delta)
    return float(cur["macro_f1"]) > float(best["macro_f1"]) + float(min_delta)


def _metric_key(monitor: str) -> str:
    m = str(monitor).lower()
    if m in ("loss", "acc", "macro_f1"):
        return m
    return "macro_f1"


def _draw_confusion_matrix_png(
    cm: np.ndarray,
    out_path: Path,
    *,
    id2name: dict[int, str],
    title: str,
) -> None:
    cm = np.asarray(cm, dtype=np.int64)
    C = int(cm.shape[0])
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError("cm must be a square matrix")

    # Layout
    cell = 110
    left = 260
    top = 140
    right_pad = 40
    bottom_pad = 40
    w = left + cell * C + right_pad
    h = top + cell * C + bottom_pad
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)

    font_t = _load_font(30)
    font = _load_font(20)
    font_s = _load_font(16)
    font_b = _load_font(24)

    # Title / subtitle
    d.text((20, 16), title, fill=(0, 0, 0), font=font_t)
    d.text((20, 56), "行=GT(真实)  列=Pred(预测)  单元格=数量/行内占比", fill=(60, 60, 60), font=font)

    # Row-normalized percentages (avoid division by zero)
    row_sum = cm.sum(axis=1, keepdims=True).astype(np.float64)
    row_sum[row_sum <= 0] = 1.0
    cm_pct = cm.astype(np.float64) / row_sum  # 0..1 by row
    vmax = float(cm_pct.max()) if cm_pct.size else 1.0
    vmax = max(1e-9, vmax)

    # Axis labels
    for i in range(C):
        name = str(id2name.get(i, str(i)))
        # column label
        d.text((left + i * cell + 10, top - 34), f"{i+1}.{name}", fill=(0, 0, 0), font=font)
        # row label + support
        support = int(cm[i, :].sum())
        d.text((20, top + i * cell + 36), f"{i+1}.{name}", fill=(0, 0, 0), font=font)
        d.text((20, top + i * cell + 66), f"n={support}", fill=(90, 90, 90), font=font_s)

    # Helper colormap (soft blue)
    def color(t: float) -> tuple[int, int, int]:
        t = float(max(0.0, min(1.0, t)))
        base = np.array([245, 248, 255], dtype=np.float64)
        hi = np.array([30, 95, 230], dtype=np.float64)
        rgb = base * (1.0 - t) + hi * t
        return int(rgb[0]), int(rgb[1]), int(rgb[2])

    # Cells with counts + percentages
    for r in range(C):
        for c in range(C):
            pct = float(cm_pct[r, c])
            t = pct / vmax
            x0 = left + c * cell
            y0 = top + r * cell
            x1 = x0 + cell
            y1 = y0 + cell

            fill = color(t)
            # emphasize diagonal
            border = (0, 0, 0) if r == c else (200, 200, 200)
            bw = 4 if r == c else 1
            d.rectangle([x0, y0, x1, y1], fill=fill, outline=border, width=bw)

            v = int(cm[r, c])
            txt1 = f"{v}"
            txt2 = f"{pct*100:.1f}%"
            # Text color based on darkness
            text_col = (255, 255, 255) if t > 0.55 else (0, 0, 0)
            d.text((x0 + 12, y0 + 30), txt1, fill=text_col, font=font_b)
            d.text((x0 + 12, y0 + 64), txt2, fill=text_col, font=font_s)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


@torch.no_grad()
def _save_val_visuals(
    model: nn.Module,
    dataset: CrackTypeCropDataset,
    *,
    device: torch.device,
    out_dir: Path,
    epoch: int,
    limit: int,
    id2name: dict[int, str],
    in_channels: int,
    image_size: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    limit = max(0, int(limit))
    if limit <= 0:
        return

    tf_img = T.Compose(
        [
            T.Resize((int(image_size), int(image_size))),
        ]
    )
    tf_mask = T.Compose(
        [
            T.Resize((int(image_size), int(image_size))),
        ]
    )

    font = _load_font(18)

    model.eval()
    for i in range(min(limit, len(dataset))):
        ip, mp = dataset.get_paths(i)
        img = Image.open(ip).convert("RGB")
        img_r = tf_img(img)
        x = dataset[i][0].unsqueeze(0).to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()
        pred = int(probs.argmax())
        conf = float(probs[pred])
        gt = int(dataset[i][1])

        canvas = img_r.convert("RGB").copy()
        draw = ImageDraw.Draw(canvas)
        gt_name = str(id2name.get(gt, str(gt)))
        pr_name = str(id2name.get(pred, str(pred)))
        ok = pred == gt
        color = (0, 150, 0) if ok else (200, 0, 0)
        draw.rectangle([0, 0, canvas.size[0], 28], fill=(255, 255, 255))
        draw.text(
            (6, 4),
            f"GT={gt+1}:{gt_name}  Pred={pred+1}:{pr_name}  conf={conf:.2f}",
            fill=color,
            font=font,
        )

        if int(in_channels) == 4 and mp is not None:
            m = Image.open(mp).convert("L")
            m_r = tf_mask(m)
            # show mask as red overlay
            m_np = (np.asarray(m_r, dtype=np.uint8) > 0).astype(np.uint8)
            ov = Image.new("RGBA", canvas.size, (255, 0, 0, 0))
            ov_np = np.array(ov, dtype=np.uint8)
            ov_np[..., 3] = (m_np * 80).astype(np.uint8)
            ov = Image.fromarray(ov_np, mode="RGBA")
            canvas = Image.alpha_composite(canvas.convert("RGBA"), ov).convert("RGB")

        canvas.save(out_dir / f"epoch{epoch:03d}_val{i:03d}.jpg", quality=90)


def main() -> None:
    args = _parse_args()
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    root = Path(args.cls_data_dir).expanduser().resolve()
    rows = _read_rows(root)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    sz = int(args.image_size)
    tf_train_img = T.Compose(
        [
            T.Resize((sz, sz)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.2),
            T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    tf_val_img = T.Compose(
        [
            T.Resize((sz, sz)),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    tf_mask = T.Compose(
        [
            T.Resize((sz, sz)),
            T.ToTensor(),  # [1,H,W] in [0,1]
        ]
    )

    # Enable mask only if requested and rel_mask is present
    has_mask = any(bool(str(r.rel_mask).strip()) for r in rows)
    use_mask = bool(args.use_mask) and bool(has_mask)
    in_channels = 4 if use_mask else 3

    ds_train = CrackTypeCropDataset(root, rows, split="train", tf_img=tf_train_img, tf_mask=tf_mask, use_mask=use_mask)
    ds_val = CrackTypeCropDataset(root, rows, split="val", tf_img=tf_val_img, tf_mask=tf_mask, use_mask=use_mask)

    train_loader = DataLoader(ds_train, batch_size=int(args.batch_size), shuffle=True, num_workers=int(args.num_workers))
    val_loader = DataLoader(ds_val, batch_size=int(args.batch_size), shuffle=False, num_workers=int(args.num_workers))

    model = _build_model(args.arch, num_classes=4, in_channels=in_channels).to(device)

    # Class weights
    weight_t = None
    if str(args.class_weight).lower() == "auto":
        cnt = np.zeros((4,), dtype=np.int64)
        for _x, y in DataLoader(ds_train, batch_size=256, shuffle=False, num_workers=0):
            yy = np.asarray(y, dtype=np.int64).reshape(-1)
            for c in range(4):
                cnt[c] += int((yy == c).sum())
        cnt = np.maximum(cnt, 1)
        inv = (cnt.sum() / cnt).astype(np.float32)
        inv = inv / inv.mean()
        weight_t = torch.tensor(inv, dtype=torch.float32, device=device)

    loss_fn = nn.CrossEntropyLoss(weight=weight_t)
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))

    run_dir = Path("runs_cls") / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "label_map.json").write_text(json.dumps(_ID2NAME, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "metrics.jsonl").write_text("", encoding="utf-8")
    (run_dir / "vis").mkdir(parents=True, exist_ok=True)

    best_metrics: dict | None = None
    bad_epochs = 0
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{int(args.epochs)}", leave=False)
        loss_sum = 0.0
        n = 0
        for x, y in pbar:
            x = x.to(device)
            y = torch.tensor(y, dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(x)
                loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += float(loss.item()) * int(y.numel())
            n += int(y.numel())
            pbar.set_postfix(loss=loss_sum / max(1, n))

        m = _evaluate(model, val_loader, device=device)
        line = (
            f"[{epoch:03d}] val_loss={m['loss']:.4f} acc={m['acc']:.4f} "
            f"macro_f1={m['macro_f1']:.4f} weighted_f1={m['weighted_f1']:.4f}"
        )
        print(line)
        (run_dir / "metrics.jsonl").open("a", encoding="utf-8").write(json.dumps({"epoch": epoch, **m}) + "\n")

        if int(args.vis_every) > 0 and (epoch % int(args.vis_every) == 0):
            _save_val_visuals(
                model=model,
                dataset=ds_val,
                device=device,
                out_dir=run_dir / "vis",
                epoch=epoch,
                limit=int(args.vis_num),
                id2name=_ID2NAME,
                in_channels=in_channels,
                image_size=int(args.image_size),
            )

        improved = _best_improved(m, best_metrics, monitor=str(args.monitor), min_delta=float(args.min_delta))
        if improved:
            best_metrics = m
            bad_epochs = 0
            ckpt = {
                "arch": str(args.arch),
                "image_size": int(args.image_size),
                "in_channels": int(in_channels),
                "state_dict": model.state_dict(),
                "id2name": _ID2NAME,
            }
            torch.save(ckpt, run_dir / "model_cls.pt")
            (run_dir / "val_confusion.json").write_text(json.dumps({"cm": m["cm"]}, indent=2), encoding="utf-8")
            _draw_confusion_matrix_png(
                np.asarray(m["cm"], dtype=np.int64),
                run_dir / "confusion_matrix.png",
                id2name=_ID2NAME,
                title=f"混淆矩阵（最佳 { _metric_key(args.monitor) } @ epoch {epoch}）",
            )
        else:
            bad_epochs += 1

        if bool(args.early_stop) and bad_epochs >= int(args.patience):
            print(
                f"early stop: no improvement on val_{_metric_key(args.monitor)} "
                f"for {bad_epochs} epochs (patience={int(args.patience)}, min_delta={float(args.min_delta)})."
            )
            break

    best_val = float(best_metrics.get(str(args.monitor).lower(), best_metrics.get("macro_f1", float("nan")))) if best_metrics else float("nan")
    print(f"done. best_{_metric_key(args.monitor)}={best_val:.4f}. saved: {run_dir / 'model_cls.pt'}")


if __name__ == "__main__":
    main()

