"""Systematic error analysis script for object detection models (Issue #13 / W04-3).

Runs at the operating point (conf=0.25, batched_nms iou=0.65) on the dev split:
1. Classifies errors into 4 TIDE-style categories:
   - class_confusion (e.g. car vs pickup)
   - localization_error (poor overlap or duplicate box)
   - background_fp (false alarms on roadside objects/shadows)
   - missed_gt_fn (unmatched GT with tags: small_box, occluded, undetected)
2. Extracts top >= 50 worst failure instances.
3. Renders visual verification images (GT=Green, Error=Red/Orange) in error_analysis/dev/
4. Exports structured JSON summary to docs/experiments/EXP-002-error-analysis.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLO

from src.core.geometry import batched_nms, cxcywh_to_xyxy
from src.evaluation.det_error_analysis import (
    aggregate_error_metrics,
    classify_frame_errors,
    select_stratified_top_errors,
)

TARGET_CLASSES = ["car", "motorcycle", "pickup", "truck", "bus"]


def render_error_visualization(
    image_path: Path,
    error_item: dict[str, Any],
    all_frame_preds: list[tuple[int, float, list[float]]],
    all_frame_gts: list[tuple[int, list[float]]],
    output_path: Path,
) -> None:
    """Render and save an annotated image highlighting the specific error."""
    img = cv2.imread(str(image_path))
    if img is None:
        return

    h, w = img.shape[:2]

    # Draw all Ground Truth boxes in GREEN (thin line)
    for cls_id, box in all_frame_gts:
        c_name = TARGET_CLASSES[cls_id] if 0 <= cls_id < len(TARGET_CLASSES) else str(cls_id)
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(
            img,
            f"GT: {c_name}",
            (x1, max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 220, 0),
            1,
            cv2.LINE_AA,
        )

    # Draw all Predictions in LIGHT BLUE
    for cls_id, conf, box in all_frame_preds:
        c_name = TARGET_CLASSES[cls_id] if 0 <= cls_id < len(TARGET_CLASSES) else str(cls_id)
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 200, 0), 1)

    # Highlight the specific ERROR in RED or MAGENTA
    err_type = error_item["error_type"]
    p_box = error_item.get("pred_box")
    g_box = error_item.get("matched_gt_box")

    if p_box is not None:
        px1, py1, px2, py2 = [int(v) for v in p_box]
        cv2.rectangle(img, (px1, py1), (px2, py2), (0, 0, 255), 3)
        p_label = f"ERR: {error_item['pred_class']} ({error_item['pred_score']:.2f})"
        cv2.putText(
            img,
            p_label,
            (px1, min(h - 10, py2 + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    if g_box is not None and err_type == "missed_gt_fn":
        gx1, gy1, gx2, gy2 = [int(v) for v in g_box]
        cv2.rectangle(img, (gx1, gy1), (gx2, gy2), (255, 0, 255), 3)
        g_label = f"MISSED: {error_item['matched_gt_class']}"
        cv2.putText(
            img,
            g_label,
            (gx1, min(h - 10, gy2 + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 255),
            2,
            cv2.LINE_AA,
        )

    # Overlay error category banner at the top of the frame
    subtag = error_item.get("subtag", "")
    banner_text = f"[{err_type.upper()}] {subtag} | severity={error_item['severity_score']:.2f}"
    cv2.rectangle(img, (0, 0), (w, 36), (20, 20, 20), -1)
    cv2.putText(
        img,
        banner_text,
        (16, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), img)


def run_error_analysis(
    model_path: str,
    split_dir: Path,
    conf_thr: float = 0.25,
    nms_iou_thr: float = 0.65,
    imgsz: int = 640,
    device: str = "cuda:0",
    top_k: int = 50,
    visual_dir: Path | None = None,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Execute systematic error analysis on a dataset split."""
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"

    image_files = sorted(
        list(images_dir.glob("*.jpg"))
        + list(images_dir.glob("*.jpeg"))
        + list(images_dir.glob("*.png"))
    )

    if not image_files:
        raise ValueError(f"No evaluation images found in {images_dir}")

    print(f"[*] Running Error Analysis on {len(image_files)} frames from {split_dir}")
    print(f"[*] Model: {model_path} | Operating Point: conf={conf_thr}, nms_iou={nms_iou_thr}")

    model = YOLO(model_path)
    is_coco = len(model.names) == 80 if hasattr(model, "names") else False

    all_errors: list[dict[str, Any]] = []
    frame_preds_cache: dict[str, list[tuple[int, float, list[float]]]] = {}
    frame_gts_cache: dict[str, list[tuple[int, list[float]]]] = {}
    image_paths_dict: dict[str, Path] = {p.stem: p for p in image_files}

    coco_to_native = {2: 0, 3: 1, 7: 3, 5: 4}

    for img_p in tqdm(image_files, desc="Analyzing Frames"):
        img_id = img_p.stem
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        h, w = img.shape[:2]

        # 1. Load Ground Truth
        lbl_p = labels_dir / f"{img_id}.txt"
        gts: list[tuple[int, list[float]]] = []
        if lbl_p.exists():
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    c_id = int(parts[0])
                    norm_box = [float(x) for x in parts[1:5]]
                    xyxy = cxcywh_to_xyxy(np.array(norm_box, dtype=np.float32))
                    px_box = [
                        float(xyxy[0] * w),
                        float(xyxy[1] * h),
                        float(xyxy[2] * w),
                        float(xyxy[3] * h),
                    ]
                    gts.append((c_id, px_box))

        frame_gts_cache[img_id] = gts

        # 2. Run Model Inference at operating point
        results = model.predict(
            source=str(img_p),
            conf=conf_thr,
            iou=0.99,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )

        b_list = []
        s_list = []
        c_list = []

        for box in results[0].boxes:
            raw_c = int(box.cls.item())
            conf_val = float(box.conf.item())
            xyxy_box = box.xyxy[0].cpu().numpy().tolist()

            if is_coco:
                if raw_c in coco_to_native:
                    b_list.append(xyxy_box)
                    s_list.append(conf_val)
                    c_list.append(coco_to_native[raw_c])
            else:
                if 0 <= raw_c < len(TARGET_CLASSES):
                    b_list.append(xyxy_box)
                    s_list.append(conf_val)
                    c_list.append(raw_c)

        preds: list[tuple[int, float, list[float]]] = []
        if b_list:
            b_arr = np.array(b_list, dtype=np.float32)
            s_arr = np.array(s_list, dtype=np.float32)
            c_arr = np.array(c_list, dtype=np.int64)

            keep_idx = batched_nms(b_arr, s_arr, c_arr, iou_thr=nms_iou_thr)
            for idx in keep_idx:
                preds.append((int(c_arr[idx]), float(s_arr[idx]), b_arr[idx].tolist()))

        frame_preds_cache[img_id] = preds

        # 3. Classify Errors in Frame
        p_boxes = (
            np.array([p[2] for p in preds], dtype=np.float32)
            if preds
            else np.zeros((0, 4), dtype=np.float32)
        )
        p_scores = (
            np.array([p[1] for p in preds], dtype=np.float32)
            if preds
            else np.zeros(0, dtype=np.float32)
        )
        p_classes = (
            np.array([p[0] for p in preds], dtype=np.int64)
            if preds
            else np.zeros(0, dtype=np.int64)
        )

        g_boxes = (
            np.array([g[1] for g in gts], dtype=np.float32)
            if gts
            else np.zeros((0, 4), dtype=np.float32)
        )
        g_classes = (
            np.array([g[0] for g in gts], dtype=np.int64)
            if gts
            else np.zeros(0, dtype=np.int64)
        )

        frame_errs = classify_frame_errors(
            image_id=img_id,
            pred_boxes=p_boxes,
            pred_scores=p_scores,
            pred_classes=p_classes,
            gt_boxes=g_boxes,
            gt_classes=g_classes,
            img_shape=(h, w),
            iou_match_thr=0.50,
            iou_bg_thr=0.10,
        )
        all_errors.extend(frame_errs)

    # 4. Aggregate Statistics
    summary = aggregate_error_metrics(all_errors)
    summary["model_path"] = model_path
    summary["split"] = split_dir.name
    summary["num_frames"] = len(image_files)
    summary["operating_point"] = {
        "conf_thr": conf_thr,
        "nms_iou_thr": nms_iou_thr,
        "imgsz": imgsz,
    }

    # 5. Extract stratified top-K worst errors across all 4 TIDE categories
    top_errors = select_stratified_top_errors(all_errors, top_k=top_k)
    summary["top_k_worst_errors"] = top_errors

    # 6. Render visual debugging overlays
    if visual_dir:
        if visual_dir.exists():
            for old_img in visual_dir.glob("*.jpg"):
                old_img.unlink()
        print(f"[*] Rendering top {len(top_errors)} visual error overlays to {visual_dir}...")
        for rank, err in enumerate(top_errors):
            img_id = err["image_id"]
            img_p = image_paths_dict.get(img_id)
            if not img_p:
                continue

            err_tag = err["error_type"]
            out_filename = f"rank{rank+1:02d}_{img_id}_{err_tag}.jpg"
            out_path = visual_dir / out_filename

            render_error_visualization(
                image_path=img_p,
                error_item=err,
                all_frame_preds=frame_preds_cache.get(img_id, []),
                all_frame_gts=frame_gts_cache.get(img_id, []),
                output_path=out_path,
            )

    # 7. Print Terminal Summary
    print("\n" + "=" * 80)
    print(f"       SYSTEMATIC ERROR ANALYSIS REPORT (Split: {split_dir.name.upper()})")
    print("=" * 80)
    print(f"Total Error Events: {summary['total_errors']} across {len(image_files)} frames\n")
    print("Breakdown by Error Category (TIDE Taxonomy):")
    for cat, cnt in summary["category_counts"].items():
        pct = summary["category_percentages"].get(cat, 0.0)
        print(f"  - {cat:<20} : {cnt:>5} ({pct:>5.1f}%)")

    print("\nTop Class Confusion Pairs (Pred -> GT):")
    if summary["top_confusion_pairs"]:
        for cp in summary["top_confusion_pairs"][:5]:
            print(f"  - {cp['pair']:<20} : {cp['count']} occurrences")
    else:
        print("  - None")

    print("\nMissed GT (FN) Subtags:")
    for tag, cnt in summary["fn_subtag_counts"].items():
        print(f"  - {tag:<22} : {cnt} boxes")

    print("=" * 80)

    # 8. Save JSON Report
    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"[+] Error analysis JSON saved to: {output_json}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Systematic Error Analysis for Thai Traffic Vision"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="models/yolo11n_thai_v1.pt",
        help="Path to trained model weights",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed/vehicles"),
        help="Base processed data directory",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="dev",
        help="Split to analyze",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Operating point confidence threshold",
    )
    parser.add_argument(
        "--nms-iou",
        type=float,
        default=0.65,
        help="IoU threshold for batched_nms",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Image input resolution",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Number of worst error instances to export",
    )
    parser.add_argument(
        "--visual-dir",
        type=Path,
        default=Path("data/processed/error_analysis/dev"),
        help="Directory to save visual debugging overlays",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("docs/experiments/EXP-002-error-analysis.json"),
        help="Path to export error analysis JSON",
    )
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    split_path = args.data_dir / args.split

    run_error_analysis(
        model_path=args.model,
        split_dir=split_path,
        conf_thr=args.conf,
        nms_iou_thr=args.nms_iou,
        imgsz=args.imgsz,
        device=device,
        top_k=args.top_k,
        visual_dir=args.visual_dir,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    main()
