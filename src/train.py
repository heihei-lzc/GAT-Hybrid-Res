from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch_geometric.loader import DataLoader
from tqdm import tqdm
from PIL import Image

from .dataset import CrackPatchGraphDataset, DatasetConfig
from .det_metrics_plot import save_val_per_class_artifacts, update_val_history_and_plots
from .graph_builder import filter_mask_keep_elongated, patch_probs_to_mask
from .model import build_model


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--optimizer", type=str, default="adam", choices=["adam", "adamw"])
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--scheduler", type=str, default="none", choices=["none", "cosine", "plateau"])
    p.add_argument("--min_lr", type=float, default=1e-6, help="Min LR for cosine scheduler.")
    p.add_argument("--patch", type=int, default=16)
    p.add_argument("--crack_ratio_threshold", type=float, default=0.05)
    p.add_argument("--model", type=str, default="gat_hybrid", choices=["gcn", "gat", "gcn_hybrid", "gat_hybrid", "gat_hybrid_res"])
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--cache", action="store_true", default=True)
    p.add_argument("--no-cache", dest="cache", action="store_false")
    p.add_argument("--val_ratio", type=float, default=0.2)
    p.add_argument("--connectivity", type=int, default=4, choices=[4, 8], help="Patch grid graph connectivity (4 or 8).")
    p.add_argument("--vis_every", type=int, default=1)
    p.add_argument("--vis_num", type=int, default=6)
    p.add_argument("--vis_threshold", type=float, default=0.5, help="Threshold for visualization of predicted mask.")
    p.add_argument("--eval_threshold", type=float, default=0.5, help="Threshold for evaluation metrics (precision/recall/f1).")
    p.add_argument("--sweep_thresholds", action="store_true", default=False, help="Sweep multiple thresholds and report best F1 (evaluation only).")
    p.add_argument("--sweep_min", type=float, default=0.05, help="Min threshold when sweeping.")
    p.add_argument("--sweep_max", type=float, default=0.95, help="Max threshold when sweeping.")
    p.add_argument("--sweep_steps", type=int, default=19, help="Number of thresholds to evaluate when sweeping.")
    p.add_argument("--auto_pos_weight", action="store_true", default=True)
    p.add_argument("--no-auto_pos_weight", dest="auto_pos_weight", action="store_false")
    p.add_argument("--pos_weight", type=float, default=1.0)
    p.add_argument("--patch_ds", type=int, default=8, help="Per-patch thumbnail size (ds x ds) for hybrid models.")
    p.add_argument("--amp", action="store_true", default=True, help="Use CUDA AMP mixed precision when available.")
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--grad_accum", type=int, default=1, help="Gradient accumulation steps (>=1).")
    p.add_argument("--grad_clip_norm", type=float, default=1.0, help="Clip grad norm (0 disables). Helps avoid NaNs.")
    p.add_argument("--skip_nan", action="store_true", default=True, help="Skip NaN/Inf batches during training.")
    p.add_argument("--no-skip_nan", dest="skip_nan", action="store_false")

    # Soft labels + loss
    p.add_argument("--soft_labels", action="store_true", default=True)
    p.add_argument("--no-soft_labels", dest="soft_labels", action="store_false")
    p.add_argument("--loss", type=str, default="focal", choices=["bce", "focal"])
    p.add_argument("--focal_gamma", type=float, default=2.0)

    # Optional: filter noisy LabelMe shapes (keep only thin/elongated cracks)
    p.add_argument("--filter_shapes", action="store_true", default=False)
    p.add_argument("--no-filter_shapes", dest="filter_shapes", action="store_false")
    p.add_argument("--min_aspect_ratio", type=float, default=6.0, help="Keep polygon if max(w/h,h/w) >= this.")
    p.add_argument("--min_area_ratio", type=float, default=0.0, help="Keep polygon if (area/image_area) >= this.")
    p.add_argument("--max_area_ratio", type=float, default=0.02, help="Keep polygon if (area/image_area) <= this.")

    # Early stopping on validation metric plateau:
    p.add_argument("--early_stop", action="store_true", default=True)
    p.add_argument("--no-early_stop", dest="early_stop", action="store_false")
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--min_delta", type=float, default=1e-4)
    p.add_argument("--monitor", type=str, default="f1", choices=["f1", "loss"])

    # Optional postprocess for visualization only (doesn't affect training)
    p.add_argument("--vis_keep_elongated", action="store_true", default=False)
    p.add_argument("--vis_min_aspect", type=float, default=6.0)
    p.add_argument("--vis_min_area", type=int, default=20)
    p.add_argument("--vis_max_area_ratio", type=float, default=0.02)
    return p.parse_args()


_CRACK_TYPE_NAMES = ("横向", "纵向", "斜向", "网状")


def _finalize_stratified_by_image_label(
    tp: list[int], fp: list[int], fn: list[int], tn: list[int]
) -> dict[str, dict[str, float | str | int]]:
    """按整图主导 LabelMe 类型 1–4 分层；每层内仍是裂缝/背景二分类的混淆矩阵，再算 P/R/F1（非多类分类）。"""
    out: dict[str, dict[str, float | str | int]] = {}
    eps = 1e-9
    for k in range(4):
        tpi, fpi, fni, tni = tp[k], fp[k], fn[k], tn[k]
        sup_all = tpi + fpi + fni + tni
        sup_pos = tpi + fni
        if sup_all <= 0:
            out[str(k)] = {
                "name": _CRACK_TYPE_NAMES[k],
                "label_me": k + 1,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "support_patches": 0,
                "support_pos_patches": 0,
            }
        else:
            prec = tpi / (tpi + fpi + eps)
            rec = tpi / (tpi + fni + eps) if sup_pos > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec + eps) if (prec + rec) > 0 else 0.0
            out[str(k)] = {
                "name": _CRACK_TYPE_NAMES[k],
                "label_me": k + 1,
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "support_patches": int(sup_all),
                "support_pos_patches": int(sup_pos),
            }
    return out


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, loss_fn: nn.Module, threshold: float = 0.5) -> dict:
    model.eval()
    total_loss = 0.0
    total_nodes = 0
    tp = fp = fn = tn = 0
    stp = [0, 0, 0, 0]
    sfp = [0, 0, 0, 0]
    sfn = [0, 0, 0, 0]
    stn = [0, 0, 0, 0]
    has_image_label = False

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index)
        y = batch.y.float()
        loss = loss_fn(logits, y)
        total_loss += float(loss.item()) * int(y.numel())
        total_nodes += int(y.numel())

        probs = torch.sigmoid(logits)
        thr = float(threshold)
        pred = (probs >= thr).to(torch.int64)
        gt = (y >= 0.5).to(torch.int64)

        tp += int(((pred == 1) & (gt == 1)).sum().item())
        fp += int(((pred == 1) & (gt == 0)).sum().item())
        fn += int(((pred == 0) & (gt == 1)).sum().item())
        tn += int(((pred == 0) & (gt == 0)).sum().item())

        img_lab = getattr(batch, "image_crack_label", None)
        if img_lab is not None and hasattr(batch, "batch") and batch.batch is not None:
            has_image_label = True
            gl = img_lab.long().view(-1)
            bi = batch.batch.long()
            node_lab = gl[bi]
            for k in range(4):
                mk = node_lab == (k + 1)
                stp[k] += int(((pred == 1) & (gt == 1) & mk).sum().item())
                sfp[k] += int(((pred == 1) & (gt == 0) & mk).sum().item())
                sfn[k] += int(((pred == 0) & (gt == 1) & mk).sum().item())
                stn[k] += int(((pred == 0) & (gt == 0) & mk).sum().item())

    eps = 1e-9
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    per_crack_type: dict[str, dict[str, float | str | int]] = {}
    if has_image_label:
        per_crack_type = _finalize_stratified_by_image_label(stp, sfp, sfn, stn)
    return {
        "loss": total_loss / max(1, total_nodes),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "per_crack_type": per_crack_type,
    }


@torch.no_grad()
def evaluate_sweep(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_fn: nn.Module,
    t_min: float,
    t_max: float,
    steps: int,
) -> dict:
    steps = int(steps)
    steps = 2 if steps < 2 else steps
    t_min = float(t_min)
    t_max = float(t_max)
    if t_max < t_min:
        t_min, t_max = t_max, t_min
    thresholds = np.linspace(t_min, t_max, steps).tolist()

    best = None
    for t in thresholds:
        m = evaluate(model, loader, device, loss_fn=loss_fn, threshold=float(t))
        m["threshold"] = float(t)
        if best is None or float(m["f1"]) > float(best["f1"]):
            best = m
    assert best is not None
    return best


class FocalLossWithLogits(nn.Module):
    def __init__(self, gamma: float = 2.0, pos_weight: Tensor | None = None, reduction: str = "mean"):
        super().__init__()
        self.gamma = float(gamma)
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else torch.tensor([]))
        self.reduction = str(reduction)

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        # targets can be soft in [0,1]
        t = targets.float()
        pw = self.pos_weight if self.pos_weight.numel() else None
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, t, pos_weight=pw, reduction="none")
        p = torch.sigmoid(logits)
        pt = t * p + (1.0 - t) * (1.0 - p)
        loss = bce * ((1.0 - pt).clamp_min(1e-6) ** self.gamma)
        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "none":
            return loss
        return loss.mean()


@torch.no_grad()
def _save_val_visuals(
    model: nn.Module,
    dataset: CrackPatchGraphDataset,
    device: torch.device,
    out_dir: Path,
    epoch: int,
    threshold: float = 0.5,
    limit: int = 6,
    keep_elongated: bool = False,
    keep_min_aspect: float = 6.0,
    keep_min_area: int = 20,
    keep_max_area_ratio: float = 0.02,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    limit = max(0, int(limit))
    if limit <= 0:
        return

    for i in range(min(limit, len(dataset))):
        # Avoid mutating cached dataset items onto GPU.
        data = dataset[i].clone().to(device)
        logits = model(data.x, data.edge_index)
        probs = torch.sigmoid(logits).detach().cpu()

        H, W, Hp, Wp = data.meta
        patch = int(data.patch)
        pred_mask = patch_probs_to_mask(probs, meta=(int(H), int(W), int(Hp), int(Wp)), patch=patch)
        gt_mask = patch_probs_to_mask(data.y.detach().cpu(), meta=(int(H), int(W), int(Hp), int(Wp)), patch=patch)

        base = Image.open(str(data.image_path)).convert("RGBA")
        pred_bin = (pred_mask.numpy() >= float(threshold)).astype(np.uint8)
        gt_bin = (gt_mask.numpy() >= 0.5).astype(np.uint8)
        if bool(keep_elongated):
            pred_bin = filter_mask_keep_elongated(
                pred_bin,
                min_aspect_ratio=float(keep_min_aspect),
                min_area=int(keep_min_area),
                max_area_ratio=float(keep_max_area_ratio),
            )

        # Red = pred, Green = GT, Yellow = overlap
        overlay = np.zeros((pred_bin.shape[0], pred_bin.shape[1], 4), dtype=np.uint8)
        overlay[..., 0] = (pred_bin * 255).astype(np.uint8)
        overlay[..., 1] = (gt_bin * 255).astype(np.uint8)
        overlay[..., 3] = ((np.clip(pred_bin + gt_bin, 0, 1) * 140) + 50).astype(np.uint8)

        ov_img = Image.fromarray(overlay, mode="RGBA")
        blended = Image.alpha_composite(base, ov_img).convert("RGB")
        blended.save(out_dir / f"epoch{epoch:03d}_val{i:02d}.jpg")


def main() -> None:
    args = _parse_args()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp) and (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    grad_accum = max(1, int(args.grad_accum))
    grad_clip = float(args.grad_clip_norm)

    train_ds = CrackPatchGraphDataset(
        DatasetConfig(
            data_dir=args.data_dir,
            split="train",
            patch=args.patch,
            crack_ratio_threshold=args.crack_ratio_threshold,
            cache=bool(args.cache),
            val_ratio=float(args.val_ratio),
            seed=int(args.seed),
            filter_shapes=bool(args.filter_shapes),
            min_aspect_ratio=float(args.min_aspect_ratio),
            min_area_ratio=float(args.min_area_ratio),
            max_area_ratio=float(args.max_area_ratio),
            include_patch_pixels=("hybrid" in str(args.model).lower()),
            patch_pixel_downsample=int(args.patch_ds),
            soft_labels=bool(args.soft_labels),
            connectivity=int(args.connectivity),
        )
    )
    val_ds = CrackPatchGraphDataset(
        DatasetConfig(
            data_dir=args.data_dir,
            split="val",
            patch=args.patch,
            crack_ratio_threshold=args.crack_ratio_threshold,
            cache=bool(args.cache),
            val_ratio=float(args.val_ratio),
            seed=int(args.seed),
            filter_shapes=bool(args.filter_shapes),
            min_aspect_ratio=float(args.min_aspect_ratio),
            min_area_ratio=float(args.min_area_ratio),
            max_area_ratio=float(args.max_area_ratio),
            include_patch_pixels=("hybrid" in str(args.model).lower()),
            patch_pixel_downsample=int(args.patch_ds),
            soft_labels=bool(args.soft_labels),
            connectivity=int(args.connectivity),
        )
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=int(args.num_workers),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=int(args.num_workers),
    )

    in_dim = int(train_ds[0].x.shape[1])
    handcrafted_dim = 17
    if "hybrid" in str(args.model).lower():
        model = build_model(args.model, in_dim=in_dim, hidden_dim=args.hidden, handcrafted_dim=handcrafted_dim, patch_ds=int(args.patch_ds)).to(device)
    else:
        model = build_model(args.model, in_dim=in_dim, hidden_dim=args.hidden).to(device)

    wd = float(args.weight_decay)
    if str(args.optimizer).lower() == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=wd)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=float(args.lr), weight_decay=wd)

    sched = None
    sched_kind = str(args.scheduler).lower()
    if sched_kind == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(args.epochs), eta_min=float(args.min_lr))
    elif sched_kind == "plateau":
        # Reduce on plateau of validation objective.
        # If monitor is f1, we maximize it -> mode="max", else val loss -> mode="min".
        mode = "max" if str(args.monitor).lower() == "f1" else "min"
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode=mode, factor=0.5, patience=3, min_lr=float(args.min_lr))
    pos_weight = float(args.pos_weight)
    if bool(args.auto_pos_weight):
        # Estimate imbalance from train split (node-level). This greatly helps recall on thin cracks.
        pos = 0
        total = 0
        for i in range(len(train_ds)):
            y = train_ds[i].y
            pos += int((y >= 0.5).sum().item())
            total += int(y.numel())
        neg = max(1, total - pos)
        pos = max(1, pos)
        pos_weight = float(neg / pos)
        # avoid extreme blow-up on tiny datasets
        pos_weight = float(min(50.0, max(1.0, pos_weight)))
    pw_t = torch.tensor([pos_weight], device=device)
    if str(args.loss).lower() == "focal":
        loss_fn = FocalLossWithLogits(gamma=float(args.focal_gamma), pos_weight=pw_t)
    else:
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw_t)

    run_dir = Path("runs") / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "vis").mkdir(parents=True, exist_ok=True)
    (run_dir / "train_info.json").write_text(
        json.dumps({"pos_weight": pos_weight, "patch": int(args.patch), "crack_ratio_threshold": float(args.crack_ratio_threshold)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"using pos_weight={pos_weight:.3f}")

    best_f1 = -1.0
    best_loss = float("inf")
    bad_epochs = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False)
        total_loss = 0.0
        total_nodes = 0
        skipped = 0

        opt.zero_grad(set_to_none=True)
        for step, batch in enumerate(pbar, start=1):
            batch = batch.to(device)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(batch.x, batch.edge_index)
                y = batch.y.float()
                loss = loss_fn(logits, y) / float(grad_accum)
            if bool(args.skip_nan) and (not torch.isfinite(loss).all()):
                skipped += 1
                opt.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()

            if step % grad_accum == 0:
                if grad_clip > 0:
                    # clip after unscale for AMP correctness
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

            if torch.isfinite(loss).all():
                total_loss += float(loss.item()) * float(grad_accum) * int(y.numel())
                total_nodes += int(y.numel())
            pbar.set_postfix(loss=total_loss / max(1, total_nodes), skipped=skipped)

        if bool(args.sweep_thresholds):
            metrics = evaluate_sweep(
                model,
                val_loader,
                device,
                loss_fn=loss_fn,
                t_min=float(args.sweep_min),
                t_max=float(args.sweep_max),
                steps=int(args.sweep_steps),
            )
        else:
            metrics = evaluate(model, val_loader, device, loss_fn=loss_fn, threshold=float(args.eval_threshold))
        pct = metrics.get("per_crack_type") or {}
        f1_4 = " ".join(
            f"f1_L{i+1}={float(pct.get(str(i), {}).get('f1', 0.0)):.3f}" for i in range(4)
        )
        line = (
            f"[{epoch:03d}] train_loss={total_loss/max(1,total_nodes):.4f} "
            f"val_loss={metrics['loss']:.4f} f1={metrics['f1']:.4f} "
            f"p={metrics['precision']:.4f} r={metrics['recall']:.4f}"
        )
        if pct:
            line += " " + f1_4
        if "threshold" in metrics:
            line += f" thr={metrics['threshold']:.3f}"
        else:
            line += f" thr={float(args.eval_threshold):.3f}"
        print(line)
        # Persist per-epoch metrics + render curves (P/R/F1: overall + L1..L4).
        update_val_history_and_plots(run_dir, metrics, epoch)

        if int(args.vis_every) > 0 and (epoch % int(args.vis_every) == 0):
            _save_val_visuals(
                model=model,
                dataset=val_ds,
                device=device,
                out_dir=run_dir / "vis",
                epoch=epoch,
                threshold=float(args.vis_threshold),
                limit=int(args.vis_num),
                keep_elongated=bool(args.vis_keep_elongated),
                keep_min_aspect=float(args.vis_min_aspect),
                keep_min_area=int(args.vis_min_area),
                keep_max_area_ratio=float(args.vis_max_area_ratio),
            )

        # Step LR scheduler (after validation)
        if sched is not None:
            if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
                key = "f1" if str(args.monitor).lower() == "f1" else "loss"
                sched.step(float(metrics[key]))
            else:
                sched.step()

        improved = False
        if args.monitor == "f1":
            if float(metrics["f1"]) > best_f1 + float(args.min_delta):
                best_f1 = float(metrics["f1"])
                improved = True
        else:
            if float(metrics["loss"]) < best_loss - float(args.min_delta):
                best_loss = float(metrics["loss"])
                improved = True

        if improved:
            ckpt = {
                "model": args.model,
                "in_dim": in_dim,
                "hidden": args.hidden,
                "patch": args.patch,
                "handcrafted_dim": handcrafted_dim,
                "patch_ds": int(args.patch_ds),
                "connectivity": int(args.connectivity),
                "state_dict": model.state_dict(),
            }
            torch.save(ckpt, run_dir / "model.pt")
            save_val_per_class_artifacts(run_dir, metrics, epoch)
            bad_epochs = 0
        else:
            bad_epochs += 1

        if args.early_stop and bad_epochs >= int(args.patience):
            print(
                f"early stop: no improvement on val_{args.monitor} "
                f"for {bad_epochs} epochs (patience={args.patience}, min_delta={args.min_delta})."
            )
            break

    print(f"done. best_f1={best_f1:.4f}. saved: {run_dir / 'model.pt'}")


if __name__ == "__main__":
    main()

