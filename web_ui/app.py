from __future__ import annotations

import json
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flask import Flask, abort, jsonify, render_template, request, send_file

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORK_ROOT = Path(__file__).resolve().parent / "work"
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

JOB_LOCK = threading.Lock()
JOBS: dict[str, dict[str, Any]] = {}


def _utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _basename(p: str) -> str:
    try:
        return Path(p).name
    except Exception:
        return p


def _scan_weights(glob_pat: str, root: Path) -> list[str]:
    if not root.is_dir():
        return []
    out: list[str] = []
    for p in sorted(root.glob(glob_pat), key=str):
        if p.is_file():
            out.append(str(p.resolve()))
    return out


def _under_runs_or_runs_cls(resolved: Path, project_root: Path) -> bool:
    """路径已 resolve；位于 project_root 下且落在 runs/ 或 runs_cls/ 内则为 True。"""
    try:
        resolved.relative_to(project_root)
    except ValueError:
        return False
    for sub in ("runs", "runs_cls"):
        base = project_root / sub
        if not base.is_dir():
            continue
        try:
            resolved.relative_to(base.resolve())
            return True
        except ValueError:
            continue
    return False


def _lines_quoted_json_kv(pairs: list[tuple[str, Any]]) -> list[str]:
    """缩进 + JSON 字面量 + 行间逗号（最后一行无逗号），用于 train_info / 分类摘要。"""
    n = len(pairs)
    lines: list[str] = []
    for i, (k, v) in enumerate(pairs):
        tail = "," if i < n - 1 else ""
        lines.append(f'  "{k}": {json.dumps(v, ensure_ascii=False)}{tail}')
    return lines


def _metrics_png_rel_paths(weights_file: Path) -> list[str]:
    """与 model.pt / model_cls.pt 同目录下的评估指标 PNG，路径相对于 PROJECT_ROOT。

    仅扫描该 run 根目录下一层 ``*.png``（训练脚本写入的曲线/柱状图/混淆矩阵等均在根目录），
    避免对 ``vis/`` 等子目录做 ``rglob`` 带来的大量磁盘遍历。
    """
    root = PROJECT_ROOT.resolve()
    try:
        wf = weights_file.expanduser().resolve()
        wf.relative_to(root)
    except ValueError:
        return []
    if not wf.is_file() or not _under_runs_or_runs_cls(wf.parent, root):
        return []
    run_dir = wf.parent
    out: list[str] = []
    if not run_dir.is_dir():
        return out
    for p in sorted(run_dir.glob("*.png")):
        if p.is_file():
            rel = p.relative_to(root)
            out.append(rel.as_posix())
    return out


def _safe_read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _format_det_metrics_text(run_dir: Path) -> str:
    """det_val_per_class_metrics.json、train_info.json → 可读文本。"""
    lines: list[str] = []
    data = _safe_read_json(run_dir / "det_val_per_class_metrics.json")
    if isinstance(data, dict) and data:
        lines.append("【裂缝检测验证指标】")
        lines.append(f"epoch: {data.get('epoch', '—')}")
        lines.append(f"threshold: {data.get('threshold', '—')}")
        vl = data.get("val_loss")
        if vl is not None:
            lines.append(f"val_loss: {float(vl):.6f}")
        vp, vr, vf = (
            data.get("val_precision_crack"),
            data.get("val_recall_crack"),
            data.get("val_f1_crack"),
        )
        if vp is not None and vr is not None and vf is not None:
            lines.append(
                f"整体裂缝类 patch 级 — P={float(vp):.6f}  R={float(vr):.6f}  F1={float(vf):.6f}"
            )
        per = data.get("per_crack_type")
        if isinstance(per, dict) and per:
            lines.append("")
            lines.append("按整图主导裂缝类型分层（二分类 P/R/F1）：")
            for key in sorted(per.keys(), key=lambda k: int(k) if str(k).isdigit() else 0):
                row = per[key]
                if not isinstance(row, dict):
                    continue
                name = row.get("name", key)
                p = row.get("precision")
                r = row.get("recall")
                f1 = row.get("f1")
                sp = row.get("support_patches")
                spp = row.get("support_pos_patches")
                if all(x is not None for x in (p, r, f1)):
                    lines.append(
                        f"  [{name}] label_me={row.get('label_me', '?')}  "
                        f"P={float(p):.6f} R={float(r):.6f} F1={float(f1):.6f}  "
                        f"patches={sp} pos={spp}"
                    )
    ti = _safe_read_json(run_dir / "train_info.json")
    if isinstance(ti, dict) and ti:
        lines.append("")
        lines.append("相关训练参数：")
        lines.extend(_lines_quoted_json_kv(list(ti.items())))

    return "\n".join(lines).strip()


def _format_cls_metrics_text(run_dir: Path) -> str:
    """metrics.jsonl：取「最后一轮 epoch − 10」那一行，仅展示 epoch / loss / acc / macro_f1。"""
    mj = run_dir / "metrics.jsonl"
    if not mj.is_file():
        return ""
    rows: list[dict[str, Any]] = []
    try:
        for ln in mj.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and "epoch" in obj:
                rows.append(obj)
    except OSError:
        return ""
    if not rows:
        return ""
    try:
        last_epoch = int(rows[-1]["epoch"])
    except (TypeError, ValueError):
        return ""
    target_epoch = last_epoch - 10
    if target_epoch < 1:
        target_epoch = 1
    picked: dict[str, Any] | None = None
    for r in rows:
        try:
            if int(r["epoch"]) == target_epoch:
                picked = r
        except (TypeError, ValueError):
            continue
    if picked is None:
        return (
            "【裂缝分类验证指标】\n"
            f"（分类指标：metrics.jsonl 中无 epoch={target_epoch}，最后一轮 epoch={last_epoch}）"
        )
    keys = ("epoch", "loss", "acc", "macro_f1")
    parts: list[tuple[str, Any]] = []
    for k in keys:
        if k not in picked:
            continue
        parts.append((k, picked[k]))
    if not parts:
        return ""
    lines_out = ["【裂缝分类验证指标】", *_lines_quoted_json_kv(parts)]
    return "\n".join(lines_out).strip()


def _metrics_text_for_weights(weights_file: Path, kind: str) -> str:
    root = PROJECT_ROOT.resolve()
    try:
        wf = weights_file.expanduser().resolve()
        wf.relative_to(root)
    except ValueError:
        return ""
    if not wf.is_file() or not _under_runs_or_runs_cls(wf.parent, root):
        return ""
    run_dir = wf.parent
    if kind == "det":
        return _format_det_metrics_text(run_dir)
    if kind == "cls":
        return _format_cls_metrics_text(run_dir)
    return ""


def _write_meta(sid: str, data: dict[str, Any]) -> None:
    path = WORK_ROOT / sid / "meta.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_meta(sid: str) -> dict[str, Any] | None:
    path = WORK_ROOT / sid / "meta.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _run_inference_job(
    sid: str,
    task: str,
    det_p: Path,
    cls_p: Path | None,
    image_paths: list[Path],
    out_dir: Path,
    threshold: float,
    connectivity: int | None,
    meta_base: dict[str, Any],
) -> None:
    from infer_runner import run_det_cls, run_detection

    lines: list[str] = []
    total = max(1, len(image_paths))

    def sync_state(**kwargs: Any) -> None:
        with JOB_LOCK:
            if sid not in JOBS:
                JOBS[sid] = {}
            JOBS[sid].update(kwargs)

    sync_state(
        status="running",
        progress_pct=0,
        current=0,
        total=total,
        log="",
        error="",
    )

    def log(msg: str) -> None:
        lines.append(msg)
        full = "".join(lines)
        sync_state(log=full[-8000:])

    def prog(cur: int, tot: int) -> None:
        full = "".join(lines)
        pct = int(100 * cur / max(tot, 1))
        sync_state(current=cur, total=tot, progress_pct=pct, log=full[-8000:])

    try:
        if task == "det":
            run_detection(
                weights=det_p.resolve(),
                image_paths=image_paths,
                out_dir=out_dir.resolve(),
                save_overlay=True,
                threshold=threshold,
                connectivity=connectivity,
                log=log,
                progress=prog,
            )
        else:
            if cls_p is None:
                raise ValueError("det_cls 需要分类权重")
            run_det_cls(
                det_weights=det_p.resolve(),
                cls_weights=cls_p.resolve(),
                image_paths=image_paths,
                out_dir=out_dir.resolve(),
                threshold=threshold,
                connectivity=connectivity,
                log=log,
                progress=prog,
            )

        full_log = "".join(lines)
        (WORK_ROOT / sid / "run.log").write_text(full_log, encoding="utf-8")

        rel_files: list[str] = []
        if out_dir.is_dir():
            for p in sorted(out_dir.iterdir()):
                if p.is_file():
                    rel_files.append(f"{sid}/out/{p.name}")

        ended = _utc_iso()
        meta = {
            **meta_base,
            "ended_at": ended,
            "status": "done",
            "exit_code": 0,
            "error": "",
            "output_files": rel_files,
        }
        _write_meta(sid, meta)

        with JOB_LOCK:
            JOBS[sid] = {
                "status": "done",
                "progress_pct": 100,
                "current": total,
                "total": total,
                "log": full_log.strip()[-8000:],
                "error": "",
                "files": rel_files,
                "ok": True,
            }
    except Exception as e:
        ended = _utc_iso()
        err_msg = str(e)
        full_log = "".join(lines)
        if full_log.strip():
            try:
                (WORK_ROOT / sid / "run.log").write_text(full_log, encoding="utf-8")
            except OSError:
                pass
        meta = {
            **meta_base,
            "ended_at": ended,
            "status": "error",
            "exit_code": -1,
            "error": err_msg,
            "output_files": [],
        }
        _write_meta(sid, meta)
        with JOB_LOCK:
            JOBS[sid] = {
                "status": "error",
                "progress_pct": min(99, int(JOBS.get(sid, {}).get("progress_pct", 0))),
                "current": int(JOBS.get(sid, {}).get("current", 0)),
                "total": total,
                "log": full_log.strip()[-8000:] if full_log else err_msg,
                "error": err_msg,
                "files": [],
                "ok": False,
            }


def create_app() -> Flask:
    app = Flask(
        __name__,
        static_folder="static",
        template_folder="templates",
    )

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/api/models")
    def api_models():
        det = _scan_weights("**/model.pt", PROJECT_ROOT / "runs")
        cls = _scan_weights("**/model_cls.pt", PROJECT_ROOT / "runs_cls")
        return {"det": det, "cls": cls}

    @app.route("/api/metrics_pngs")
    def api_metrics_pngs():
        det = (request.args.get("det") or "").strip()
        cls = (request.args.get("cls") or "").strip()
        det_pngs: list[str] = []
        cls_pngs: list[str] = []
        det_metrics_text = ""
        cls_metrics_text = ""
        if det or cls:
            with ThreadPoolExecutor(max_workers=4) as ex:
                fut: dict[str, Any] = {}
                if det:
                    dp = Path(det)
                    fut["dp"] = ex.submit(_metrics_png_rel_paths, dp)
                    fut["dt"] = ex.submit(_metrics_text_for_weights, dp, "det")
                if cls:
                    cp = Path(cls)
                    fut["cp"] = ex.submit(_metrics_png_rel_paths, cp)
                    fut["ct"] = ex.submit(_metrics_text_for_weights, cp, "cls")
                if "dp" in fut:
                    det_pngs = fut["dp"].result()
                    det_metrics_text = fut["dt"].result()
                if "cp" in fut:
                    cls_pngs = fut["cp"].result()
                    cls_metrics_text = fut["ct"].result()
        resp = jsonify(
            {
                "det_pngs": det_pngs,
                "cls_pngs": cls_pngs,
                "det_metrics_text": det_metrics_text,
                "cls_metrics_text": cls_metrics_text,
            }
        )
        resp.headers["Cache-Control"] = "private, max-age=120"
        return resp

    @app.route("/metrics_png/<path:rel>")
    def metrics_png(rel: str):
        root = PROJECT_ROOT.resolve()
        target = (root / rel).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            abort(404)
        if target.suffix.lower() != ".png" or not target.is_file():
            abort(404)
        if not _under_runs_or_runs_cls(target, root):
            abort(404)
        return send_file(str(target), as_attachment=False, max_age=300)

    @app.route("/api/jobs/<sid>")
    def api_job_status(sid: str):
        if not re.fullmatch(r"[0-9a-f]{12}", sid):
            abort(404)
        with JOB_LOCK:
            live = JOBS.get(sid)
        if live:
            return {
                "sid": sid,
                "status": live.get("status", "unknown"),
                "progress_pct": int(live.get("progress_pct", 0)),
                "current": int(live.get("current", 0)),
                "total": int(live.get("total", 1)),
                "log": live.get("log", ""),
                "error": live.get("error", ""),
                "ok": bool(live.get("ok", False)),
                "files": live.get("files", []),
                "done": live.get("status") in ("done", "error"),
            }
        meta = _read_meta(sid)
        if not meta:
            abort(404)
        files = list(meta.get("output_files") or [])
        st = meta.get("status", "")
        log_tail = ""
        log_path = WORK_ROOT / sid / "run.log"
        if log_path.is_file():
            raw = log_path.read_text(encoding="utf-8", errors="replace")
            log_tail = raw.strip()[-8000:]
        return {
            "sid": sid,
            "status": st,
            "progress_pct": 100 if st == "done" else 0,
            "current": meta.get("image_count", 0) if st == "done" else 0,
            "total": max(1, int(meta.get("image_count", 1))),
            "log": log_tail,
            "error": meta.get("error", ""),
            "ok": st == "done",
            "files": files,
            "done": st in ("done", "error"),
        }

    @app.route("/results/<path:rel>")
    def results(rel: str):
        target = (WORK_ROOT / rel).resolve()
        try:
            target.relative_to(WORK_ROOT.resolve())
        except ValueError:
            abort(404)
        if not target.is_file():
            abort(404)
        return send_file(str(target), as_attachment=False, max_age=120)

    @app.route("/api/jobs", methods=["POST"])
    def api_jobs_start():
        task = (request.form.get("task") or "det").strip()
        input_mode = (request.form.get("input_mode") or "single").strip()
        threshold = (request.form.get("threshold") or "0.5").strip()
        conn_raw = (request.form.get("connectivity") or "").strip()
        det_weights = (request.form.get("det_weights") or "").strip()
        cls_weights = (request.form.get("cls_weights") or "").strip()

        det_p = Path(det_weights).expanduser()
        if not det_p.is_file():
            return {"ok": False, "error": "检测权重路径无效或文件不存在。"}

        cls_p: Path | None = None
        if task == "det_cls":
            cls_p = Path(cls_weights).expanduser()
            if not cls_p.is_file():
                return {"ok": False, "error": "分类权重路径无效或文件不存在。"}

        sid = uuid.uuid4().hex[:12]
        session_dir = WORK_ROOT / sid
        out_dir = session_dir / "out"
        upload_in = session_dir / "input"
        session_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        single_image: Path | None = None
        image_count = 0

        if input_mode == "single":
            f = request.files.get("file")
            if f is None or not f.filename:
                return {"ok": False, "error": "请上传一张图片。"}
            suf = Path(f.filename).suffix.lower()
            if suf not in _IMAGE_EXTS:
                suf = ".png"
            single_image = upload_in / f"input_{uuid.uuid4().hex}{suf}"
            upload_in.mkdir(parents=True, exist_ok=True)
            f.save(str(single_image))
            image_count = 1
        elif input_mode == "folder_upload":
            files = request.files.getlist("files")
            if not files or not any(getattr(x, "filename", "") for x in files):
                return {"ok": False, "error": "请上传文件夹中的图片。"}
            upload_in.mkdir(parents=True, exist_ok=True)
            n = 0
            for uf in files:
                if not uf.filename:
                    continue
                suf = Path(uf.filename).suffix.lower()
                if suf not in _IMAGE_EXTS:
                    continue
                name = f"{uuid.uuid4().hex}{suf}"
                uf.save(str(upload_in / name))
                n += 1
            image_count = n
            if image_count == 0:
                return {"ok": False, "error": "未保存到有效图片（扩展名需为常见图像格式）。"}
        else:
            return {"ok": False, "error": "不支持的输入方式。"}

        if single_image is not None:
            image_paths = [single_image.resolve()]
        else:
            image_paths = sorted(
                p.resolve()
                for p in upload_in.iterdir()
                if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
            )

        conn_int: int | None = int(conn_raw) if conn_raw in ("4", "8") else None

        meta_base = {
            "sid": sid,
            "started_at": _utc_iso(),
            "task": task,
            "input_mode": input_mode,
            "image_count": image_count,
            "threshold": threshold,
            "connectivity": conn_raw,
            "det_name": _basename(str(det_p)),
            "cls_name": _basename(str(cls_p)) if cls_p else "",
            "det_weights": str(det_p.resolve()),
            "cls_weights": str(cls_p.resolve()) if cls_p else "",
            "status": "running",
        }
        _write_meta(sid, meta_base)

        with JOB_LOCK:
            JOBS[sid] = {
                "status": "queued",
                "progress_pct": 0,
                "current": 0,
                "total": max(1, image_count),
                "log": "",
                "error": "",
                "files": [],
                "ok": False,
            }

        th = threading.Thread(
            target=_run_inference_job,
            args=(
                sid,
                task,
                det_p,
                cls_p,
                image_paths,
                out_dir,
                float(threshold),
                conn_int,
                meta_base,
            ),
            daemon=True,
        )
        th.start()

        return {"ok": True, "job_id": sid}

    return app


app = create_app()

if __name__ == "__main__":
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    app.run(host="127.0.0.1", port=5050, debug=False)
