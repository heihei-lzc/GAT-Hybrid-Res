"""Validation metrics export for crack detection training (binary + four LabelMe types 1–4)."""

from __future__ import annotations

import json
import os
import platform
from pathlib import Path
from typing import Any

import numpy as np

_mpl_cjk_configured = False


def _configure_matplotlib_cjk() -> None:
    """避免 Windows 默认字体缺中文导致方框 / UserWarning。"""
    global _mpl_cjk_configured
    if _mpl_cjk_configured:
        return
    import matplotlib as mpl
    from matplotlib import font_manager

    candidates: list[Path] = []
    if platform.system() == "Windows":
        fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        candidates = [
            fonts / "msyh.ttc",
            fonts / "msyhbd.ttc",
            fonts / "simhei.ttf",
            fonts / "simsun.ttc",
        ]
    elif platform.system() == "Darwin":
        candidates = [
            Path("/System/Library/Fonts/PingFang.ttc"),
            Path("/Library/Fonts/Arial Unicode.ttf"),
        ]
    else:
        candidates = [
            Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
            Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
        ]

    for fp in candidates:
        if not fp.is_file():
            continue
        try:
            font_manager.fontManager.addfont(str(fp))
            prop = font_manager.FontProperties(fname=str(fp))
            fam = prop.get_name()
            mpl.rcParams["font.sans-serif"] = [fam, "DejaVu Sans", "Arial", "sans-serif"]
            mpl.rcParams["font.family"] = fam
            mpl.rcParams["axes.unicode_minus"] = False
            _mpl_cjk_configured = True
            return
        except Exception:
            continue

    mpl.rcParams["axes.unicode_minus"] = False
    _mpl_cjk_configured = True


def save_val_per_class_artifacts(run_dir: Path, metrics: dict[str, Any], epoch: int) -> None:
    """Write JSON + bar chart next to model.pt (overwritten each time checkpoint improves)."""
    thr = metrics.get("threshold", metrics.get("eval_threshold"))
    overall = {
        "name": "总体",
        "label_me": None,
        "precision": float(metrics.get("precision", 0.0)),
        "recall": float(metrics.get("recall", 0.0)),
        "f1": float(metrics.get("f1", 0.0)),
    }
    export: dict[str, Any] = {
        "epoch": int(epoch),
        "threshold": float(thr) if thr is not None else None,
        "per_crack_type": metrics.get("per_crack_type") or {},
        "val_loss": float(metrics.get("loss", 0.0)),
        "val_precision_crack": float(metrics.get("precision", 0.0)),
        "val_recall_crack": float(metrics.get("recall", 0.0)),
        "val_f1_crack": float(metrics.get("f1", 0.0)),
    }
    json_path = run_dir / "det_val_per_class_metrics.json"
    json_path.write_text(json.dumps(export, ensure_ascii=False, indent=2), encoding="utf-8")

    pct = metrics.get("per_crack_type") or {}
    if isinstance(pct, dict) and len(pct) >= 4:
        per_all = {"-1": overall, **pct}
        _save_bar_chart_png(
            per_all,
            run_dir / "det_val_per_class_prf.png",
            epoch=int(epoch),
            threshold=export["threshold"],
            subtitle="按整图主导 label 1–4 分层 · 层内仍为裂缝/背景二分类的 P/R/F1",
        )


def update_val_history_and_plots(run_dir: Path, metrics: dict[str, Any], epoch: int) -> None:
    """Append per-epoch metrics to JSONL and (re)render curve PNGs."""
    thr = metrics.get("threshold", metrics.get("eval_threshold"))
    row: dict[str, Any] = {
        "epoch": int(epoch),
        "threshold": float(thr) if thr is not None else None,
        "loss": float(metrics.get("loss", 0.0)),
        "precision": float(metrics.get("precision", 0.0)),
        "recall": float(metrics.get("recall", 0.0)),
        "f1": float(metrics.get("f1", 0.0)),
        "per_crack_type": metrics.get("per_crack_type") or {},
    }

    run_dir.mkdir(parents=True, exist_ok=True)
    hist = run_dir / "det_val_metrics_history.jsonl"
    with hist.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

    _plot_val_metric_curves(hist, run_dir)


def _plot_val_metric_curves(history_jsonl: Path, out_dir: Path) -> None:
    """Render P/R/F1 curves: overall + L1..L4 (if present)."""
    if not history_jsonl.is_file():
        return
    rows: list[dict[str, Any]] = []
    for ln in history_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            obj = json.loads(ln)
            if isinstance(obj, dict) and "epoch" in obj:
                rows.append(obj)
        except Exception:
            continue
    if not rows:
        return
    rows.sort(key=lambda d: int(d.get("epoch", 0)))

    epochs = np.array([int(r.get("epoch", 0)) for r in rows], dtype=np.int32)
    overall = {
        "precision": np.array([float(r.get("precision", 0.0)) for r in rows], dtype=np.float64),
        "recall": np.array([float(r.get("recall", 0.0)) for r in rows], dtype=np.float64),
        "f1": np.array([float(r.get("f1", 0.0)) for r in rows], dtype=np.float64),
    }

    # per_crack_type keys are "0".."3" (label_me 1..4)
    per: dict[str, dict[str, np.ndarray]] = {}
    for i in range(4):
        per[str(i)] = {
            "precision": np.full((len(rows),), np.nan, dtype=np.float64),
            "recall": np.full((len(rows),), np.nan, dtype=np.float64),
            "f1": np.full((len(rows),), np.nan, dtype=np.float64),
        }
    for idx, r in enumerate(rows):
        pct = r.get("per_crack_type") or {}
        if not isinstance(pct, dict):
            continue
        for i in range(4):
            ent = pct.get(str(i), None)
            if not isinstance(ent, dict):
                continue
            for k in ("precision", "recall", "f1"):
                try:
                    per[str(i)][k][idx] = float(ent.get(k, np.nan))
                except Exception:
                    continue

    _plot_one_curve(out_dir / "det_val_curve_precision.png", epochs, overall, per, which="precision", title="验证集精确率 P 曲线")
    _plot_one_curve(out_dir / "det_val_curve_recall.png", epochs, overall, per, which="recall", title="验证集召回率 R 曲线")
    _plot_one_curve(out_dir / "det_val_curve_f1.png", epochs, overall, per, which="f1", title="验证集 F1 曲线")


def _plot_one_curve(
    out_png: Path,
    epochs: np.ndarray,
    overall: dict[str, np.ndarray],
    per: dict[str, dict[str, np.ndarray]],
    *,
    which: str,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    _configure_matplotlib_cjk()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10.2, 4.6), dpi=140)
    ax.plot(epochs, overall[which], label="总体", color="#0ea5e9", linewidth=2.2, marker="o", markersize=3.5)

    colors = ["#22c55e", "#a855f7", "#f59e0b", "#ef4444"]
    labels = ["L1 横向", "L2 纵向", "L3 斜向", "L4 网状"]
    for i in range(4):
        y = per[str(i)][which]
        ax.plot(epochs, y, label=labels[i], color=colors[i], linewidth=1.6, marker="o", markersize=2.8, alpha=0.9)

    ax.set_title(title, fontsize=11)
    ax.set_xlabel("epoch", fontsize=10)
    ax.set_ylabel("score", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.grid(True, which="major", linewidth=0.6, alpha=0.25)
    ax.legend(loc="lower right", fontsize=9, ncols=3)

    # Key point annotations: overall best + last; per-type best (if any finite points)
    def _annotate_point(xv: int, yv: float, color: str) -> None:
        ax.scatter([xv], [yv], s=26, color=color, zorder=5)
        ax.annotate(
            f"{yv:.3f}",
            xy=(xv, yv),
            xytext=(5, 6),
            textcoords="offset points",
            fontsize=8.5,
            color=color,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, lw=0.7, alpha=0.9),
        )

    y_over = overall[which]
    if y_over.size:
        best_idx = int(np.nanargmax(y_over))
        _annotate_point(int(epochs[best_idx]), float(y_over[best_idx]), "#0ea5e9")
        _annotate_point(int(epochs[-1]), float(y_over[-1]), "#075985")
    for i in range(4):
        y = per[str(i)][which]
        if np.isfinite(y).any():
            bi = int(np.nanargmax(y))
            _annotate_point(int(epochs[bi]), float(y[bi]), colors[i])

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

def _save_bar_chart_png(
    per_class: dict[str, Any],
    out_png: Path,
    *,
    epoch: int,
    threshold: float | None,
    subtitle: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    _configure_matplotlib_cjk()
    import matplotlib.pyplot as plt

    def _key_sort(k: str) -> tuple[int, int]:
        # Put "overall" first if present as "-1".
        if str(k) == "-1":
            return (-9999, -1)
        try:
            return (0, int(k))
        except Exception:
            return (1, 0)

    keys = sorted(per_class.keys(), key=_key_sort)
    names: list[str] = []
    for k in keys:
        entry = per_class[k]
        nm = str(entry.get("name", k))
        lm = entry.get("label_me")
        if lm is not None:
            nm = f"{nm}\n(L{lm})"
        names.append(nm)
    ps = [float(per_class[k]["precision"]) for k in keys]
    rs = [float(per_class[k]["recall"]) for k in keys]
    fs = [float(per_class[k]["f1"]) for k in keys]

    x = np.arange(len(names))
    w = 0.22
    fw = 9.5 if len(names) >= 4 else 6.2
    fig, ax = plt.subplots(figsize=(fw, 4.4), dpi=140)
    # 分层时每柱为裂缝正类的 P / R / F1（与 JSON 中 per_crack_type 一致）
    b1 = ax.bar(x - w, ps, width=w, label="精确率 P", color="#38bdf8", edgecolor="#0c4a6e", linewidth=0.6)
    b2 = ax.bar(x, rs, width=w, label="召回率 R", color="#a78bfa", edgecolor="#3b0764", linewidth=0.6)
    b3 = ax.bar(x + w, fs, width=w, label="F1", color="#34d399", edgecolor="#064e3b", linewidth=0.6)
    for bars, col in ((b1, "#0c4a6e"), (b2, "#3b0764"), (b3, "#064e3b")):
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in bars.datavalues], padding=2, fontsize=8, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.axhline(1.0, color="#64748b", linewidth=0.6, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", fontsize=9)
    thr_s = f"{float(threshold):.3f}" if threshold is not None else "—"
    ax.set_title(f"验证集 · {subtitle}\nepoch {epoch} · thr={thr_s}", fontsize=10)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
