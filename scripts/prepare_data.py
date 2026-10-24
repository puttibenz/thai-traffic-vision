"""Data preparation pipeline script for Week 3.

Handles:
1. Scene-level splitting for train, dev, and test.
2. 64-bit DCT pHash deduplication within train split.
3. Cross-split Data Leakage verification.
4. Bounding box sanitization and formatting.
5. Dataset profiling and EDA reporting (Class balance, COCO S/M/L box sizes).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.detection.dataset_utils import (
    TARGET_CLASSES,
    classify_coco_box_size,
    compute_phash,
    extract_scene_id,
    hamming_distance_matrix,
    list_image_files,
    sanitize_yolo_boxes,
    verify_no_leakage,
)


def deduplicate_train_split(
    image_paths: list[Path],
    label_paths: list[Path],
    dedup_threshold: int = 5,
) -> tuple[list[Path], list[Path], np.ndarray, int, dict[str, tuple[int, int]]]:
    """Deduplicate train split images using 64-bit DCT pHash.

    Drops near-consecutive or static frames with Hamming distance <= dedup_threshold.

    Returns:
        kept_images, kept_labels, kept_hashes, num_dropped, img_shapes
    """
    kept_images: list[Path] = []
    kept_labels: list[Path] = []
    kept_hashes: list[np.ndarray] = []
    img_shapes: dict[str, tuple[int, int]] = {}
    dropped_count = 0

    for img_p, lbl_p in zip(image_paths, label_paths):
        img = cv2.imread(str(img_p))
        if img is None:
            dropped_count += 1
            continue

        h = compute_phash(img)
        if len(kept_hashes) > 0:
            existing = np.array(kept_hashes, dtype=np.uint8)
            diffs = hamming_distance_matrix(h[None, :], existing)[0]
            if np.min(diffs) <= dedup_threshold:
                dropped_count += 1
                continue

        kept_images.append(img_p)
        kept_labels.append(lbl_p)
        kept_hashes.append(h)
        img_shapes[img_p.stem] = (img.shape[0], img.shape[1])

    if kept_hashes:
        hashes_arr = np.array(kept_hashes, dtype=np.uint8)
    else:
        hashes_arr = np.zeros((0, 64), dtype=np.uint8)
    return kept_images, kept_labels, hashes_arr, dropped_count, img_shapes


def compute_split_hashes(
    image_paths: list[Path],
) -> tuple[np.ndarray, dict[str, tuple[int, int]]]:
    """Compute pHash for a list of images without dropping and cache dimensions."""
    hashes = []
    img_shapes: dict[str, tuple[int, int]] = {}
    for p in image_paths:
        img = cv2.imread(str(p))
        if img is not None:
            hashes.append(compute_phash(img))
            img_shapes[p.stem] = (img.shape[0], img.shape[1])
    hashes_arr = np.array(hashes, dtype=np.uint8) if hashes else np.zeros((0, 64), dtype=np.uint8)
    return hashes_arr, img_shapes


def analyze_dataset_split(
    label_paths: list[Path],
    image_paths: list[Path],
    img_shapes: dict[str, tuple[int, int]] | None = None,
    default_img_shape: tuple[int, int] = (1080, 1920),
) -> dict:
    """Analyze class imbalance and COCO box size distribution across a split."""
    class_counts = {c: 0 for c in TARGET_CLASSES}
    box_sizes = {"small": 0, "medium": 0, "large": 0}
    total_boxes = 0

    cached_shapes = img_shapes or {}
    if not cached_shapes:
        for p in image_paths:
            img = cv2.imread(str(p))
            if img is not None:
                cached_shapes[p.stem] = (img.shape[0], img.shape[1])

    for lbl_p in label_paths:
        if not lbl_p.exists():
            continue
        h, w = cached_shapes.get(lbl_p.stem, default_img_shape)
        lines = [line.strip() for line in lbl_p.read_text(encoding="utf-8").splitlines()]
        lines = [line for line in lines if line]

        for line in lines:
            parts = line.split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            norm_w = float(parts[3])
            norm_h = float(parts[4])

            if 0 <= cls_id < len(TARGET_CLASSES):
                class_counts[TARGET_CLASSES[cls_id]] += 1
                total_boxes += 1

                area_px = (norm_w * w) * (norm_h * h)
                size_cat = classify_coco_box_size(area_px)
                box_sizes[size_cat] += 1

    class_percentages = {
        cls_name: round((count / total_boxes * 100.0), 2) if total_boxes > 0 else 0.0
        for cls_name, count in class_counts.items()
    }
    box_size_percentages = {
        cat: round((count / total_boxes * 100.0), 2) if total_boxes > 0 else 0.0
        for cat, count in box_sizes.items()
    }

    return {
        "num_images": len(image_paths),
        "total_boxes": total_boxes,
        "class_counts": class_counts,
        "class_percentages": class_percentages,
        "box_sizes": box_sizes,
        "box_size_percentages": box_size_percentages,
    }


def copy_and_sanitize_split(
    image_paths: list[Path],
    label_paths: list[Path],
    dest_dir: Path,
) -> None:
    """Copy images and write sanitized labels to destination split directory."""
    dest_img = dest_dir / "images"
    dest_lbl = dest_dir / "labels"
    dest_img.mkdir(parents=True, exist_ok=True)
    dest_lbl.mkdir(parents=True, exist_ok=True)

    for img_p, lbl_p in zip(image_paths, label_paths):
        shutil.copy2(img_p, dest_img / img_p.name)

        if lbl_p.exists():
            raw_lines = lbl_p.read_text(encoding="utf-8").splitlines()
            boxes = []
            for line in raw_lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    boxes.append([float(p) for p in parts[:5]])

            if boxes:
                sanitized = sanitize_yolo_boxes(np.array(boxes, dtype=np.float32))
                out_lines = [
                    f"{int(b[0])} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}" for b in sanitized
                ]
                (dest_lbl / lbl_p.name).write_text("\n".join(out_lines), encoding="utf-8")
            else:
                (dest_lbl / lbl_p.name).write_text("", encoding="utf-8")
        else:
            (dest_lbl / f"{img_p.stem}.txt").write_text("", encoding="utf-8")


def generate_eda_markdown(stats: dict, output_path: Path) -> None:
    """Format and write EDA report in Markdown."""
    draft_badge = "[ป้ายร่างจากโมเดล (Draft) — ต้องตรวจแก้ด้วยตา 100% ใน CVAT ก่อนใช้วัดผลจริง]"
    lines = [
        "# Dataset Profiling & EDA Report — Week 3",
        "",
        f"- **วันที่สร้าง:** {stats.get('generated_at', '2026-10-22')}",
        "- **สถานะ Data Leakage:** ผ่านการตรวจสอบ (Strictly Disjoint & Verified)",
        f"- **สถานะป้ายกำกับ (`dev`/`test`):** `{stats.get('annotation_status')}` {draft_badge}",
        f"- **จำนวนภาพรวมทั้งหมด:** {stats['overall']['total_images']} เฟรม",
        f"- **จำนวน Bounding Boxes ทั้งหมด:** {stats['overall']['total_boxes']} กล่อง",
        "",
        "---",
        "",
        "## 1. ภาพรวมการแบ่งชุดข้อมูล (Dataset Splits)",
        "",
        "| Split | บทบาท / ฉากที่ใช้ | จำนวนภาพ | จำนวนกล่อง | หมายเหตุ |",
        "|---|---|:---:|:---:|---|",
    ]

    for split_name in ["train", "dev", "test"]:
        s = stats["splits"][split_name]
        scenes_str = ", ".join(s["scenes"]) if s["scenes"] else "*(รอนำเข้าชุดข้อมูลภายนอก)*"
        if split_name == "train":
            notes = (
                f"ตัดภาพซ้ำ pHash ไป {s.get('dropped_duplicates', 0)} ภาพ"
                if s["num_images"] > 0
                else "ว่าง (บล็อกการดึงเฟรมจากฉากประเมินผล `dev`/`test` เพื่อป้องกัน Data Leakage)"
            )
        else:
            notes = f"คงเฟรมสำหรับ Benchmark `{draft_badge}`"
        lines.append(
            f"| **`{split_name}`** | `{scenes_str}` | {s['num_images']} | "
            f"{s['total_boxes']} | {notes} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. การกระจายตัวของคลาสยานพาหนะ 5 คลาส (Class Distribution & Imbalance)",
            "",
            "| คลาส (Class ID) | Train (%) | Dev (%) | Test (%) | รวมทั้งหมด (กล่อง) |",
            "|---|:---:|:---:|:---:|:---:|",
        ]
    )

    for cls_name in TARGET_CLASSES:
        tr = stats["splits"]["train"]["class_counts"][cls_name]
        tr_pct = stats["splits"]["train"]["class_percentages"][cls_name]
        dv = stats["splits"]["dev"]["class_counts"][cls_name]
        dv_pct = stats["splits"]["dev"]["class_percentages"][cls_name]
        ts = stats["splits"]["test"]["class_counts"][cls_name]
        ts_pct = stats["splits"]["test"]["class_percentages"][cls_name]
        tot = tr + dv + ts
        lines.append(
            f"| **`{cls_name}`** | {tr} ({tr_pct}%) | {dv} ({dv_pct}%) | "
            f"{ts} ({ts_pct}%) | **{tot}** |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. การกระจายตัวของขนาด Bounding Box ตามเกณฑ์ COCO",
            "",
            "| ขนาด (COCO Size) | นิยามพื้นที่ | Train (%) | Dev (%) | Test (%) | ผลกระทบต่อโมเดล |",
            "|---|---|:---:|:---:|:---:|---|",
            (
                f"| **Small** | $< 32 \\times 32$ px | "
                f"{stats['splits']['train']['box_size_percentages']['small']}% | "
                f"{stats['splits']['dev']['box_size_percentages']['small']}% | "
                f"{stats['splits']['test']['box_size_percentages']['small']}% | "
                "รถและมอเตอร์ไซค์ที่อยู่ไกลกล้องในมุมสูง (`overview_cctv`) |"
            ),
            (
                f"| **Medium** | $32^2$ ถึง $96^2$ px | "
                f"{stats['splits']['train']['box_size_percentages']['medium']}% | "
                f"{stats['splits']['dev']['box_size_percentages']['medium']}% | "
                f"{stats['splits']['test']['box_size_percentages']['medium']}% | "
                "ยานพาหนะระยะกลางถนน |"
            ),
            (
                f"| **Large** | $\\ge 96 \\times 96$ px | "
                f"{stats['splits']['train']['box_size_percentages']['large']}% | "
                f"{stats['splits']['dev']['box_size_percentages']['large']}% | "
                f"{stats['splits']['test']['box_size_percentages']['large']}% | "
                "รถระยะประชิดหรือมุมซูมอ่านป้าย (`gate_alpr`) |"
            ),
        ]
    )

    # Compute dynamic engineering insights for Week 4
    train_split = stats["splits"]["train"]
    tr_counts = train_split["class_counts"]
    tr_pcts = train_split["class_percentages"]
    tr_pickup = tr_counts.get("pickup", 0)
    tr_pickup_pct = tr_pcts.get("pickup", 0.0)

    # Identify minority class in train (with at least 1 box, or lowest count)
    sorted_classes = sorted(TARGET_CLASSES, key=lambda c: tr_counts.get(c, 0))
    min_cls = sorted_classes[0]
    min_count = tr_counts.get(min_cls, 0)
    min_pct = tr_pcts.get(min_cls, 0.0)

    tr_small = train_split["box_size_percentages"]["small"]
    dv_small = stats["splits"]["dev"]["box_size_percentages"]["small"]
    ts_small = stats["splits"]["test"]["box_size_percentages"]["small"]

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. ข้อสรุปเชิงวิศวกรรมสำหรับ Week 4 (Fine-tuning Strategy)",
            (
                "1. **สถานะป้ายกำกับ (`det_eval_v1_draft`):** ป้ายกำกับใน `dev` และ `test` ปัจจุบันเป็น "
                "`[ป้ายร่างจากโมเดล (Draft) — ต้องตรวจแก้ด้วยตา 100% ใน CVAT ก่อนใช้วัดผลจริง]` "
                "(โดยคลาส `pickup` มาจาก Heuristic Candidate Assistance เพื่อช่วยลดเวลาตีกรอบ)"
            ),
            (
                f"2. **การกระจายตัวของคลาสในชุด Train:** คลาส `pickup` มีทั้งหมด {tr_pickup} กล่อง "
                f"({tr_pickup_pct}%) และคลาสที่มีสัดส่วนน้อยที่สุดใน Train คือ `{min_cls}` "
                f"มี {min_count} กล่อง ({min_pct}%) แนะนำให้พิจารณา Class-weighted Loss "
                "หรือ Augmentation เพิ่มเติมใน Week 4"
            ),
            (
                f"3. **สเกลวัตถุและคำแนะนำค่า `imgsz`:** ชุด Train มีวัตถุขนาดเล็ก (Small) {tr_small}% "
                f"เทียบกับ Dev ({dv_small}%) และ Test ({ts_small}%) "
                "แนะนำให้เริ่ม Fine-tune ที่ `imgsz=640` และหาก VRAM พอให้ทดลอง `imgsz=960`"
            ),
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[+] EDA Markdown report saved to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare dataset, deduplicate, and verify leakage")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data/vehicles.yaml"),
        help="Path to dataset YAML config",
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=Path("data/eval/det_eval_v1_draft"),
        help="Path to expanded det_eval_v1_draft directory containing images and labels",
    )
    parser.add_argument(
        "--external-dir",
        type=Path,
        default=Path("data/raw/external"),
        help="Path to external raw data directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/vehicles"),
        help="Target output directory for processed splits",
    )
    parser.add_argument(
        "--report-md",
        type=Path,
        default=Path("docs/experiments/EDA-week03.md"),
        help="Output path for EDA Markdown report",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=Path("docs/experiments/EDA-week03-results.json"),
        help="Output path for EDA JSON metrics",
    )
    args = parser.parse_args()

    cfg = {}
    if args.config.exists():
        with open(args.config, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

    dedup_thr = cfg.get("phash_dedup_threshold", 5)
    leakage_thr = cfg.get("leakage_phash_threshold", 3)

    eval_dir = args.eval_dir
    if not eval_dir.exists() and Path("data/eval/det_eval").exists():
        eval_dir = Path("data/eval/det_eval")

    print("[*] Starting Data Preparation Pipeline (Week 3)...")

    # 1. Collect candidate files for dev and test from eval_dir using config scene prefixes
    dev_prefixes = cfg.get("split_scenes", {}).get("dev", ["scene_01_cctv"])
    test_prefixes = cfg.get("split_scenes", {}).get("test", ["scene_02_gate"])

    eval_images = list_image_files(eval_dir / "images")
    dev_images = [p for p in eval_images if any(p.stem.startswith(sc) for sc in dev_prefixes)]
    dev_labels = [eval_dir / "labels" / f"{p.stem}.txt" for p in dev_images]

    test_images = [p for p in eval_images if any(p.stem.startswith(sc) for sc in test_prefixes)]
    test_labels = [eval_dir / "labels" / f"{p.stem}.txt" for p in test_images]

    # 2. Collect candidate files for train from external (.jpg, .jpeg, .png)
    train_images = list_image_files(args.external_dir / "images")
    train_labels = [args.external_dir / "labels" / f"{p.stem}.txt" for p in train_images]

    print(
        f"[*] Found candidate frames: Train={len(train_images)}, "
        f"Dev={len(dev_images)}, Test={len(test_images)}"
    )

    # 3. Deduplicate Train split using pHash
    print(f"[*] Deduplicating Train split with pHash (Hamming threshold <= {dedup_thr})...")
    (
        train_kept_imgs,
        train_kept_lbls,
        train_hashes,
        dropped_train,
        train_shapes,
    ) = deduplicate_train_split(train_images, train_labels, dedup_threshold=dedup_thr)
    print(f"[+] Train deduplication complete: Kept={len(train_kept_imgs)}, Dropped={dropped_train}")

    # 4. Compute pHash for Dev and Test (kept intact)
    print("[*] Computing hashes for Dev and Test splits...")
    dev_hashes, dev_shapes = compute_split_hashes(dev_images)
    test_hashes, test_shapes = compute_split_hashes(test_images)

    # 5. Extract scene sets and verify NO DATA LEAKAGE
    split_scenes = {
        "train": {extract_scene_id(p.stem) for p in train_kept_imgs},
        "dev": {extract_scene_id(p.stem) for p in dev_images},
        "test": {extract_scene_id(p.stem) for p in test_images},
    }
    split_hashes = {
        "train": train_hashes,
        "dev": dev_hashes,
        "test": test_hashes,
    }

    print(f"[*] Checking for Data Leakage across scenes: {split_scenes}...")
    verify_no_leakage(split_scenes, split_hashes, min_cross_hamming=leakage_thr)
    print("[+] Zero Data Leakage verified! All splits are strictly disjoint.")

    # 6. Copy and sanitize boxes to destination directories
    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[*] Exporting sanitized dataset to {args.output_dir}...")
    copy_and_sanitize_split(train_kept_imgs, train_kept_lbls, args.output_dir / "train")
    copy_and_sanitize_split(dev_images, dev_labels, args.output_dir / "dev")
    copy_and_sanitize_split(test_images, test_labels, args.output_dir / "test")

    # 7. Analyze statistics & EDA (using cached image shapes, zero redundant I/O)
    print("[*] Analyzing dataset profiles and COCO box size distribution...")
    stats_train = analyze_dataset_split(train_kept_lbls, train_kept_imgs, img_shapes=train_shapes)
    stats_train["scenes"] = sorted(split_scenes["train"])
    stats_train["dropped_duplicates"] = dropped_train

    stats_dev = analyze_dataset_split(dev_labels, dev_images, img_shapes=dev_shapes)
    stats_dev["scenes"] = sorted(split_scenes["dev"])

    stats_test = analyze_dataset_split(test_labels, test_images, img_shapes=test_shapes)
    stats_test["scenes"] = sorted(split_scenes["test"])

    total_imgs = len(train_kept_imgs) + len(dev_images) + len(test_images)
    total_boxes = stats_train["total_boxes"] + stats_dev["total_boxes"] + stats_test["total_boxes"]

    eda_stats = {
        "generated_at": "2026-10-22",
        "annotation_status": (
            "draft_unverified_in_cvat "
            "(requires 100% manual review in CVAT before official evaluation)"
        ),
        "overall": {
            "total_images": total_imgs,
            "total_boxes": total_boxes,
        },
        "splits": {
            "train": stats_train,
            "dev": stats_dev,
            "test": stats_test,
        },
    }

    # 8. Output reports
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report_json, "w", encoding="utf-8") as f:
        json.dump(eda_stats, f, indent=2, ensure_ascii=True)
    print(f"[+] EDA JSON metrics saved to: {args.report_json}")

    generate_eda_markdown(eda_stats, args.report_md)
    print("[+] Data preparation pipeline completed successfully!")


if __name__ == "__main__":
    main()
