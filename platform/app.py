from __future__ import annotations

import os
import json
import sys
import traceback
from pathlib import Path
from typing import Any

import gradio as gr
import torch
import torch.nn as nn
from PIL import Image
import torchvision
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_cn_font(size: int = 14):
    """
    PIL 默认字体不含中文，会导致图片上中文乱码/方块。
    这里优先尝试加载 Windows 常见中文字体；失败则回退默认字体。
    """
    try:
        from PIL import ImageFont

        candidates = [
            r"C:\Windows\Fonts\msyh.ttc",  # Microsoft YaHei
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\simhei.ttf",  # SimHei
            r"C:\Windows\Fonts\simsun.ttc",  # SimSun
        ]
        for p in candidates:
            if Path(p).exists():
                try:
                    return ImageFont.truetype(p, size=size)
                except Exception:
                    continue
        return ImageFont.load_default()
    except Exception:
        return None


def _ensure_no_proxy_for_localhost() -> None:
    # Gradio uses httpx to ping the local server on launch; if HTTP(S)_PROXY is set,
    # some environments route 127.0.0.1 through the proxy and fail with WinError 10061.
    for key in ("NO_PROXY", "no_proxy"):
        existing = os.environ.get(key, "")
        parts = [p.strip() for p in existing.split(",") if p.strip()]
        for host in ("127.0.0.1", "localhost"):
            if host not in parts:
                parts.append(host)
        if parts:
            os.environ[key] = ",".join(parts)


def list_checkpoints() -> list[str]:
    outputs_dir = PROJECT_ROOT / "resnet" / "outputs"
    ckpts = sorted(outputs_dir.glob("run_*/best.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [str(p.relative_to(PROJECT_ROOT)) for p in ckpts]


def load_resnet(ckpt_rel: str):
    ckpt_path = PROJECT_ROOT / ckpt_rel
    ckpt = torch.load(ckpt_path, map_location="cpu")
    classes = ckpt["classes"]
    backbone = ckpt.get("backbone", "resnet18")
    img_size = int(ckpt.get("img_size", 224))

    def build_model(backbone_name: str, num_classes: int) -> torch.nn.Module:
        if backbone_name == "resnet18":
            model = torchvision.models.resnet18(weights=None)
        elif backbone_name == "resnet34":
            model = torchvision.models.resnet34(weights=None)
        elif backbone_name == "resnet50":
            model = torchvision.models.resnet50(weights=None)
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(backbone, num_classes=len(classes))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    tf = transforms.Compose(
        [
            transforms.Resize(img_size + 32),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    return model, classes, tf, device


@torch.no_grad()
def predict_single(image: Image.Image, ckpt_rel: str) -> tuple[str, str]:
    if image is None:
        return "请先上传图片", ""
    if not ckpt_rel or "未找到" in ckpt_rel:
        return "未选择有效模型权重", ""
    try:
        model, classes, tf, device = load_resnet(ckpt_rel)
        x = tf(image.convert("RGB")).unsqueeze(0).to(device)
        logits = model(x)
        prob = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy().tolist()
        idx = int(max(range(len(prob)), key=lambda i: prob[i]))
        label = classes[idx]
        score = float(prob[idx])

        top = sorted(
            [(classes[i], float(prob[i])) for i in range(len(classes))],
            key=lambda t: t[1],
            reverse=True,
        )[:5]
        summary = {
            "pred_label": label,
            "score": round(score, 6),
            "top5": [(k, round(v, 6)) for k, v in top],
            "device": str(device),
        }
        return label, json.dumps(summary, ensure_ascii=False, indent=2)
    except Exception:
        err = traceback.format_exc(limit=6)
        return "识别失败（见详细信息）", err


def build_demo() -> gr.Blocks:
    ckpts = list_checkpoints()
    if not ckpts:
        ckpts = ["（未找到 best.pth，请先训练）"]

    with gr.Blocks(title="红细胞可视化识别平台（阶段1：ResNet 单红细胞）") as demo:
        gr.Markdown(
            "## 红细胞可视化识别平台\n"
            "当前阶段：**ResNet 单红细胞形态识别** + **YOLO 多红细胞检测（点标注转bbox）**（可变形能力模块后续接入）"
        )

        with gr.Tab("单红细胞识别（ResNet）"):
            ckpt_dd = gr.Dropdown(choices=ckpts, value=ckpts[0], label="选择模型权重（best.pth）")
            img_in = gr.Image(type="pil", label="上传单个红细胞 segmented 图像")
            btn = gr.Button("开始识别")
            out_label = gr.Textbox(label="预测类别")
            out_json = gr.Code(label="详细结果（JSON）", language="json")
            btn.click(fn=predict_single, inputs=[img_in, ckpt_dd], outputs=[out_label, out_json])

        with gr.Tab("多红细胞检测（YOLO）"):
            gr.Markdown(
                "上传一张血涂片图像，返回检测框与类别与数量统计。\n\n"
                "- **two-stage（推荐）**：YOLO 只负责框出 RBC（单类），再用 ResNet 对每个框做 12 类分类。\n"
                "- 如果你只选择 YOLO 权重、不选择分类权重，则只显示检测框。"
            )

            def list_yolo_weights() -> list[str]:
                outputs_dir = PROJECT_ROOT / "yolo_Multiple" / "outputs"
                ws = sorted(outputs_dir.glob("run_*/train/weights/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
                return [str(p.relative_to(PROJECT_ROOT)) for p in ws]

            def list_yolo_cls_checkpoints() -> list[str]:
                outputs_dir = PROJECT_ROOT / "yolo_Multiple" / "cls_outputs"
                ckpts = sorted(outputs_dir.glob("run_*/best.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
                return [str(p.relative_to(PROJECT_ROOT)) for p in ckpts]

            yolo_ws = list_yolo_weights()
            if not yolo_ws:
                yolo_ws = ["（未找到 best.pt，请先运行 yolo_Multiple/run_train.py 训练）"]

            yolo_w_dd = gr.Dropdown(choices=yolo_ws, value=yolo_ws[0], label="选择 YOLO 权重（best.pt）")
            yolo_cls_ws = list_yolo_cls_checkpoints()
            if not yolo_cls_ws:
                yolo_cls_ws = ["（可选：未找到分类 best.pth；只做检测请忽略）"]
            yolo_cls_dd = gr.Dropdown(choices=yolo_cls_ws, value=yolo_cls_ws[0], label="（可选）选择分类权重（best.pth）")
            with gr.Row():
                yolo_conf = gr.Slider(minimum=0.01, maximum=0.80, value=0.02, step=0.01, label="检测阈值 conf（漏检多就调低）")
                yolo_iou = gr.Slider(minimum=0.10, maximum=0.90, value=0.70, step=0.01, label="NMS 阈值 iou（框重叠多可调低）")
                yolo_max_det = gr.Slider(minimum=50, maximum=2000, value=1200, step=50, label="最大检测框数 max_det")
            cls_min_score = gr.Slider(
                minimum=0.00,
                maximum=0.99,
                value=0.20,
                step=0.01,
                label="（分类）最小置信度 cls_score（用低 conf 提召回后，可用它过滤低质量框）",
            )
            yolo_img_in = gr.Image(type="pil", label="上传多红细胞图像（原始 smear）")
            yolo_btn = gr.Button("开始检测")
            yolo_img_out = gr.Image(type="pil", label="检测可视化结果（带框）")
            yolo_summary_json = gr.Code(label="统计结果（JSON）", language="json")
            yolo_dets_json = gr.Code(label="检测框明细（JSON）", language="json")

            def _load_yolo_cls(ckpt_rel: str):
                ckpt_path = PROJECT_ROOT / ckpt_rel
                ckpt = torch.load(ckpt_path, map_location="cpu")
                classes = ckpt["classes"]
                backbone = ckpt.get("backbone", "resnet18")
                img_size = int(ckpt.get("img_size", 224))
                patch_size_px = int(ckpt.get("patch_size_px", 128))

                def build_model(backbone_name: str, num_classes: int) -> torch.nn.Module:
                    if backbone_name == "resnet18":
                        model = torchvision.models.resnet18(weights=None)
                    elif backbone_name == "resnet34":
                        model = torchvision.models.resnet34(weights=None)
                    elif backbone_name == "resnet50":
                        model = torchvision.models.resnet50(weights=None)
                    else:
                        raise ValueError(f"Unsupported backbone: {backbone_name}")
                    in_features = model.fc.in_features
                    model.fc = nn.Linear(in_features, num_classes)
                    return model

                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model = build_model(backbone, num_classes=len(classes))
                model.load_state_dict(ckpt["model_state_dict"])
                model.to(device).eval()

                tf = transforms.Compose(
                    [
                        transforms.Resize(img_size + 32),
                        transforms.CenterCrop(img_size),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                    ]
                )
                return model, classes, tf, device, patch_size_px

            def yolo_detect(
                image: Image.Image,
                weights_rel: str,
                cls_ckpt_rel: str,
                conf_thres: float,
                iou_thres: float,
                max_det: int,
                cls_min_score_thres: float,
            ) -> tuple[Image.Image | None, str, str]:
                if image is None:
                    return None, "请先上传图片", ""
                if not weights_rel or "未找到" in weights_rel:
                    return None, "未选择有效 YOLO 权重", ""
                try:
                    from ultralytics import YOLO
                except Exception as e:
                    return None, f"ultralytics 未安装或导入失败：{e!r}", ""

                try:
                    w = PROJECT_ROOT / weights_rel
                    model = YOLO(str(w))
                    results = model.predict(
                        image,
                        verbose=False,
                        conf=float(conf_thres),
                        iou=float(iou_thres),
                        max_det=int(max_det),
                    )
                    if not results:
                        summary = {"total_rbc": 0, "by_class": {}}
                        details = {"detections": []}
                        return (
                            image,
                            json.dumps(summary, ensure_ascii=False, indent=2),
                            json.dumps(details, ensure_ascii=False, indent=2),
                        )
                    r0 = results[0]
                    # Optional classifier
                    use_cls = bool(cls_ckpt_rel) and ("未找到" not in cls_ckpt_rel) and ("可选" not in cls_ckpt_rel)
                    cls_model = cls_classes = cls_tf = cls_device = None
                    patch_size_px = 128
                    if use_cls:
                        cls_model, cls_classes, cls_tf, cls_device, patch_size_px = _load_yolo_cls(cls_ckpt_rel)

                    from PIL import ImageDraw, ImageFont
                    out_img = image.convert("RGB").copy()
                    draw = ImageDraw.Draw(out_img)
                    font = _load_cn_font(14) or ImageFont.load_default()

                    dets: list[dict[str, Any]] = []
                    counts: dict[str, int] = {}
                    if r0.boxes is not None:
                        for b in r0.boxes:
                            cls = int(b.cls.item()) if b.cls is not None else -1
                            conf = float(b.conf.item()) if b.conf is not None else 0.0
                            xyxy = [float(x) for x in b.xyxy.squeeze(0).tolist()]
                            x0, y0, x1, y1 = [round(x, 2) for x in xyxy]

                            pred_name = None
                            pred_score = None
                            if use_cls and cls_model is not None:
                                # crop a square patch around bbox center (align with training patch behavior)
                                cx = int((x0 + x1) / 2.0)
                                cy = int((y0 + y1) / 2.0)
                                half = int(patch_size_px // 2)
                                left = max(0, cx - half)
                                top = max(0, cy - half)
                                right = min(out_img.size[0], cx + half)
                                bottom = min(out_img.size[1], cy + half)
                                patch = out_img.crop((left, top, right, bottom))
                                x_t = cls_tf(patch).unsqueeze(0).to(cls_device)
                                with torch.no_grad():
                                    logits = cls_model(x_t)
                                    prob = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().tolist()
                                idx = int(max(range(len(prob)), key=lambda i: prob[i]))
                                pred_name = str(cls_classes[idx])
                                pred_score = float(prob[idx])
                                if pred_score >= float(cls_min_score_thres):
                                    counts[pred_name] = counts.get(pred_name, 0) + 1
                                else:
                                    pred_name = "unknown"
                                    counts[pred_name] = counts.get(pred_name, 0) + 1
                            else:
                                counts["RBC"] = counts.get("RBC", 0) + 1

                            # draw box + label
                            draw.rectangle([x0, y0, x1, y1], outline=(0, 255, 0), width=2)
                            label = f"{pred_name} {pred_score:.2f}" if (pred_name is not None and pred_score is not None) else f"RBC {conf:.2f}"
                            tx, ty = x0, max(0, y0 - 12)
                            draw.text((tx, ty), label, fill=(255, 255, 0), font=font)

                            dets.append(
                                {
                                    "id": len(dets) + 1,
                                    "bbox_xyxy": [x0, y0, x1, y1],
                                    "det_conf": round(conf, 6),
                                    "cls_label": pred_name,
                                    "cls_score": (round(pred_score, 6) if pred_score is not None else None),
                                }
                            )

                    total = int(len(dets))
                    by_class: dict[str, str] = {}
                    if total > 0:
                        for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
                            pct = 100.0 * float(v) / float(total)
                            by_class[str(k)] = f"{int(v)} ({pct:.1f}%)"

                    summary = {
                        "total_rbc": total,
                        "by_class": by_class,
                    }
                    details = {
                        "detections": dets,
                        "models": {"det_weights": weights_rel, "cls_ckpt": (cls_ckpt_rel if use_cls else None)},
                        "det_params": {"conf": float(conf_thres), "iou": float(iou_thres), "max_det": int(max_det)},
                        "cls_params": {"cls_min_score": float(cls_min_score_thres) if use_cls else None},
                    }
                    return (
                        out_img,
                        json.dumps(summary, ensure_ascii=False, indent=2),
                        json.dumps(details, ensure_ascii=False, indent=2),
                    )
                except Exception:
                    return None, "运行失败（见明细）", traceback.format_exc(limit=8)

            yolo_btn.click(
                fn=yolo_detect,
                inputs=[yolo_img_in, yolo_w_dd, yolo_cls_dd, yolo_conf, yolo_iou, yolo_max_det, cls_min_score],
                outputs=[yolo_img_out, yolo_summary_json, yolo_dets_json],
            )

        with gr.Tab("多细胞形变能力检测（YOLOv8）"):
            gr.Markdown(
                "上传一张包含多个红细胞的图像，输出每个细胞的框与两类标签：`rbc_normal` / `rbc_stiff`。\n\n"
                "需要先在 `yolo_shape` 里训练得到 `best.pt`。"
            )

            def list_yolo_shape_weights() -> list[str]:
                outputs_dir = PROJECT_ROOT / "yolo_shape" / "outputs"
                ws = sorted(outputs_dir.glob("run_*/train/weights/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
                return [str(p.relative_to(PROJECT_ROOT)) for p in ws]

            shape_ws = list_yolo_shape_weights()
            if not shape_ws:
                shape_ws = ["（未找到 best.pt，请先运行 yolo_shape/run_train.py 训练）"]

            shape_w_dd = gr.Dropdown(choices=shape_ws, value=shape_ws[0], label="选择形变检测 YOLO 权重（best.pt）")
            shape_img_in = gr.Image(type="pil", label="上传多细胞图像")
            with gr.Row():
                shape_conf = gr.Slider(minimum=0.01, maximum=0.80, value=0.10, step=0.01, label="检测阈值 conf（漏检多就调低）")
                shape_iou = gr.Slider(minimum=0.10, maximum=0.90, value=0.70, step=0.01, label="NMS 阈值 iou")
                shape_max_det = gr.Slider(minimum=50, maximum=2000, value=1200, step=50, label="最大检测框数 max_det")
            shape_btn = gr.Button("开始检测（normal/stiff）")
            shape_img_out = gr.Image(type="pil", label="检测结果（带框与标签）")
            shape_summary_json = gr.Code(label="统计结果（JSON）", language="json")
            shape_json = gr.Code(label="检测框明细（JSON）", language="json")

            def yolo_shape_detect(image: Image.Image, weights_rel: str, conf_thres: float, iou_thres: float, max_det: int):
                if image is None:
                    return None, "请先上传图片"
                if not weights_rel or "未找到" in weights_rel:
                    return None, "未选择有效 YOLO 权重"
                try:
                    from ultralytics import YOLO
                except Exception as e:
                    return None, f"ultralytics 未安装或导入失败：{e!r}"

                try:
                    w = PROJECT_ROOT / weights_rel
                    model = YOLO(str(w))
                    results = model.predict(
                        image,
                        verbose=False,
                        conf=float(conf_thres),
                        iou=float(iou_thres),
                        max_det=int(max_det),
                    )
                    if not results:
                        summary = {"总红细胞数": 0, "各类数量(占比)": {}}
                        details = {"detections": []}
                        return image, json.dumps(summary, ensure_ascii=False, indent=2), json.dumps(details, ensure_ascii=False, indent=2)
                    r0 = results[0]

                    from PIL import ImageDraw, ImageFont

                    out_img = image.convert("RGB").copy()
                    draw = ImageDraw.Draw(out_img)
                    font = _load_cn_font(14) or ImageFont.load_default()

                    dets = []
                    names = getattr(r0, "names", None) or {}
                    # display mapping to Chinese
                    cn = {
                        "rbc_normal": "正常红细胞",
                        "rbc_stiff": "变形能力受损红细胞",
                        "0": "正常红细胞",
                        "1": "变形能力受损红细胞",
                    }
                    counts: dict[str, int] = {}
                    if r0.boxes is not None:
                        for b in r0.boxes:
                            cls_id = int(b.cls.item()) if b.cls is not None else -1
                            conf = float(b.conf.item()) if b.conf is not None else 0.0
                            xyxy = [float(x) for x in b.xyxy.squeeze(0).tolist()]
                            x0, y0, x1, y1 = [round(x, 2) for x in xyxy]
                            raw = str(names.get(cls_id, cls_id))
                            label = cn.get(raw, cn.get(str(cls_id), raw))
                            counts[label] = counts.get(label, 0) + 1
                            draw.rectangle([x0, y0, x1, y1], outline=(255, 0, 0), width=2)
                            draw.text((x0, max(0, y0 - 12)), f"{label} {conf:.2f}", fill=(255, 255, 0), font=font)
                            dets.append({"id": len(dets) + 1, "bbox_xyxy": [x0, y0, x1, y1], "label": label, "conf": round(conf, 6)})

                    total = int(len(dets))
                    by_class: dict[str, str] = {}
                    if total > 0:
                        for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
                            pct = 100.0 * float(v) / float(total)
                            by_class[str(k)] = f"{int(v)} ({pct:.1f}%)"
                    summary = {"总红细胞数": total, "各类数量(占比)": by_class}
                    details = {
                        "num_detections": total,
                        "detections": dets,
                        "det_params": {"conf": float(conf_thres), "iou": float(iou_thres), "max_det": int(max_det)},
                        "weights": weights_rel,
                    }
                    return out_img, json.dumps(summary, ensure_ascii=False, indent=2), json.dumps(details, ensure_ascii=False, indent=2)
                except Exception:
                    return None, "运行失败（见明细）", traceback.format_exc(limit=8)

            shape_btn.click(
                fn=yolo_shape_detect,
                inputs=[shape_img_in, shape_w_dd, shape_conf, shape_iou, shape_max_det],
                outputs=[shape_img_out, shape_summary_json, shape_json],
            )

        with gr.Tab("可变形能力（DPI，可行性验证）"):
            gr.Markdown(
                "上传**单细胞 mask**，输出该细胞的 **DPI**（基于 Normal 参照的形态偏离度指数）。\n\n"
                "- DPI 是**形态学可变形潜力指标**（可行性验证），不是严格的生物力学真值。\n"
                "- 右侧参考表来自你运行 `shape/run_dpi.py` 的全量统计（每类 DPI 分位数范围）。\n"
            )

            def list_shape_runs() -> list[str]:
                outs = PROJECT_ROOT / "shape" / "outputs"
                runs = sorted(outs.glob("run_*/baseline.json"), key=lambda p: p.stat().st_mtime, reverse=True)
                return [str(p.parent.relative_to(PROJECT_ROOT)) for p in runs]

            shape_runs = list_shape_runs()
            if not shape_runs:
                shape_runs = ["（未找到 shape/outputs/run_*/baseline.json，请先运行 shape/run_dpi.py）"]

            with gr.Row():
                run_dd = gr.Dropdown(choices=shape_runs, value=shape_runs[0], label="选择 DPI 基线/参考表（shape 输出 run 目录）")
                hide_overlap = gr.Checkbox(value=True, label="参考表隐藏重叠类（Two/Three Overlapping）")

            dpi_mask_in = gr.Image(type="pil", label="上传单细胞 mask（黑底白细胞）")
            dpi_btn = gr.Button("计算 DPI")
            dpi_out = gr.Textbox(label="DPI（0~1，越大越接近 Normal）")
            dpi_detail = gr.Code(label="DPI 计算明细（JSON，带中文说明）", language="json")
            # 参考表默认要能“进页面就显示”，因此这里用 value 初始化（比后面写 dpi_ref.value 更稳）
            try:
                _initial_ref = _format_reference_table(shape_runs[0], True) if shape_runs and ("未找到" not in shape_runs[0]) else None
            except Exception:
                _initial_ref = None
            dpi_ref = gr.Dataframe(value=_initial_ref, label="各类 DPI 参考范围（分位数）", interactive=False)

            def _load_reference_table(run_rel: str):
                import pandas as pd

                run_dir = PROJECT_ROOT / run_rel
                ref_csv = run_dir / "reference_ranges_by_class.csv"
                if not ref_csv.exists():
                    return None
                return pd.read_csv(ref_csv)

            def _format_reference_table(run_rel: str, hide_overlap_flag: bool):
                import pandas as pd

                df = _load_reference_table(run_rel)
                if df is None or df.empty:
                    return None
                if bool(hide_overlap_flag):
                    df = df[~df["folder"].str.contains("Overlapping", case=False, na=False)]
                # 更适合展示：把分位数范围合成一列
                def cname(row):
                    if isinstance(row.get("class_name"), str) and row["class_name"]:
                        return str(row["class_name"])
                    return str(row["folder"])

                out = pd.DataFrame()
                out["类别"] = df.apply(lambda r: cname(r), axis=1)
                out["数量n"] = df["count"].astype(int)
                out["DPI范围(5%~95%)"] = df.apply(lambda r: f"{float(r['p05']):.3f} ~ {float(r['p95']):.3f}", axis=1)
                out["中位数(p50)"] = df["p50"].astype(float).round(3)
                out["均值(mean)"] = df["mean"].astype(float).round(3)
                # 默认按中位数升序（越低越“差”）
                out = out.sort_values("中位数(p50)", ascending=True).reset_index(drop=True)
                return out

            def _calc_single_dpi(mask_pil: Image.Image, run_rel: str, hide_overlap_flag: bool):
                if mask_pil is None:
                    return "", "请先上传 mask", None
                if not run_rel or "未找到" in run_rel:
                    return "", "未选择有效的 shape run 目录", None

                try:
                    import numpy as np
                    from PIL import Image as PILImage
                    from skimage.measure import label as cc_label
                    import pandas as pd

                    from shape.scripts.mask_features import extract_features_from_mask

                    run_dir = PROJECT_ROOT / run_rel
                    baseline_path = run_dir / "baseline.json"
                    if not baseline_path.exists():
                        return "", f"baseline.json 不存在：{baseline_path}", None

                    baseline = json.loads(baseline_path.read_text(encoding='utf-8'))
                    feats = baseline["dpi_features"]
                    mu_sigma = baseline["baseline"]
                    mapping = baseline.get("mapping") or {}
                    S = float(mapping.get("S", 3.0))
                    P = float(mapping.get("P", 2.0))

                    m = np.array(mask_pil.convert("L"), dtype=np.uint8) > 0
                    n_comp = int(cc_label(m.astype(np.uint8), connectivity=2).max())
                    fdict = extract_features_from_mask(m)
                    if fdict is None:
                        return "", "mask 为空或无法提取特征", None

                    zs = []
                    z_map = {}
                    for f in feats:
                        x = float(fdict[f])
                        mu = float(mu_sigma[f]["mean"])
                        sd = float(mu_sigma[f]["std"])
                        z = (x - mu) / (sd + 1e-8)
                        zs.append(float(z))
                        z_map[f"z_{f}"] = float(z)

                    D = float((np.mean(np.square(zs)) ** 0.5) if zs else 0.0)
                    dpi = float(1.0 / (1.0 + float((D / max(S, 1e-8)) ** P)))

                    detail = {
                        "DPI分数": round(dpi, 6),
                        "偏离度D": round(D, 6),
                        "解释": "DPI 越大表示该 mask 的形态特征越接近 Normal 参照分布（可行性验证指标）。",
                        "连通域数量": n_comp,
                        "备注": ("mask 可能包含多个连通域，DPI 仅基于最大连通域" if n_comp > 1 else ""),
                        "形态特征值": {k: round(float(fdict[k]), 6) for k in fdict.keys()},
                        "标准化偏离(z-score)": {k: round(float(v), 6) for k, v in z_map.items()},
                        "基线来源run目录": str(run_rel),
                        "公式": baseline.get("formula"),
                        "映射参数": {"S": S, "P": P},
                    }

                    ref_df = _format_reference_table(run_rel, hide_overlap_flag)
                    return f"{dpi:.6f}", json.dumps(detail, ensure_ascii=False, indent=2), ref_df
                except Exception:
                    return "", traceback.format_exc(limit=8), None

            def _update_ref(run_rel: str, hide_overlap_flag: bool):
                return _format_reference_table(run_rel, hide_overlap_flag)

            run_dd.change(fn=_update_ref, inputs=[run_dd, hide_overlap], outputs=[dpi_ref])
            hide_overlap.change(fn=_update_ref, inputs=[run_dd, hide_overlap], outputs=[dpi_ref])
            dpi_btn.click(fn=_calc_single_dpi, inputs=[dpi_mask_in, run_dd, hide_overlap], outputs=[dpi_out, dpi_detail, dpi_ref])

        gr.Markdown(
            "### 运行方式\n"
            "- 安装平台依赖：`python -m pip install -r platform/requirements.txt`\n"
            "- 启动平台：`python platform/app.py`\n"
        )

    return demo


if __name__ == "__main__":
    demo = build_demo()
    _ensure_no_proxy_for_localhost()
    demo.launch()

