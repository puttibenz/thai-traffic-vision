"""Dataset preparation pipeline for Thai License Plate 4-Corner Pose Estimation (Issue #33 / W08-1).

Features:
- Ingests raw Roboflow dataset from C:\\Users\\Samak\\Desktop\\roboflow or data/raw/external_plates/
- Copies raw archive into data/raw/external_plates/ for reproducible tracking
- Sorts frames by sequential frame index (1_mp4-<frame_idx>) and enforces contiguous
  temporal block splitting with safety buffer gaps between train / dev / test (Zero Data Leakage)
- Extracts Vehicle Context Crops around license plates (simulating detector crops in gate_alpr)
- Converts labels into YOLO11n-pose format (1 class: license_plate, 4 keypoints: TL, TR, BR, BL)
- Applies controlled perspective homography jitter on training crops so the pose model learns
  to detect tilted plate corners
- Generates summary statistics and profiles class/box dimensions
"""

from __future__ import annotations

import argparse
import random
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

from src.alpr.rectify import order_points


def parse_frame_idx_from_filename(filename: str) -> int:
    """Extract integer frame index from Roboflow filename like 1_mp4-129_jpg.rf..."""
    match = re.search(r"-(\d+)_", filename)
    if match:
        return int(match.group(1))
    # Fallback to any number sequence in filename
    numbers = re.findall(r"\d+", filename)
    if numbers:
        return int(numbers[0])
    return 0


def collect_unique_roboflow_samples(roboflow_dir: Path) -> list[tuple[int, Path, Path]]:
    """Scan all subdirectories for matching image and label pairs, sorted by frame index.

    Returns:
        List of (frame_idx, image_path, label_path) tuples.
    """
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    img_map: dict[str, Path] = {}
    lbl_map: dict[str, Path] = {}

    for p in roboflow_dir.rglob("*"):
        if p.is_file():
            if p.suffix.lower() in valid_exts:
                img_map[p.stem] = p
            elif p.suffix.lower() == ".txt" and p.name not in (
                "README.dataset.txt",
                "README.roboflow.txt",
                "classes.txt",
            ):
                lbl_map[p.stem] = p

    samples: list[tuple[int, Path, Path]] = []
    seen_stems: set[str] = set()

    for stem, img_path in img_map.items():
        if stem in lbl_map and stem not in seen_stems:
            frame_idx = parse_frame_idx_from_filename(img_path.name)
            samples.append((frame_idx, img_path, lbl_map[stem]))
            seen_stems.add(stem)

    # Sort deterministically by frame index, then by stem
    samples.sort(key=lambda s: (s[0], s[1].name))
    return samples


def split_samples_temporally(
    samples: list[tuple[int, Path, Path]],
    train_ratio: float = 0.70,
    dev_ratio: float = 0.15,
    buffer_gap: int = 5,
) -> dict[str, list[tuple[int, Path, Path]]]:
    """Split samples into train / dev / test using contiguous temporal blocks with buffer gaps.

    Prevents Random Frame Data Leakage by ensuring dev and test frames are completely
    separated in time from train frames.
    """
    total = len(samples)
    if total == 0:
        return {"train": [], "dev": [], "test": []}

    train_end = int(round(total * train_ratio))
    dev_start = min(total, train_end + buffer_gap)
    dev_end = min(total, dev_start + int(round(total * dev_ratio)))
    test_start = min(total, dev_end + buffer_gap)

    train_samples = samples[:train_end]
    dev_samples = samples[dev_start:dev_end]
    test_samples = samples[test_start:]

    print(f"[*] Temporal split with {buffer_gap}-frame buffer gap:")
    print(f"    - Train : {len(train_samples)} samples (indices 0..{train_end - 1})")
    print(f"    - Dev   : {len(dev_samples)} samples (indices {dev_start}..{dev_end - 1})")
    print(f"    - Test  : {len(test_samples)} samples (indices {test_start}..{total - 1})")
    discarded = total - len(train_samples) - len(dev_samples) - len(test_samples)
    print(f"    - Discarded buffer gap frames: {discarded}")

    return {"train": train_samples, "dev": dev_samples, "test": test_samples}


def generate_vehicle_context_crops(
    img: np.ndarray,
    plate_boxes: list[tuple[float, float, float, float]],
    split_name: str,
    base_stem: str,
    rng: random.Random,
    apply_perspective_aug: bool = True,
) -> list[tuple[np.ndarray, list[list[float]]]]:
    """Extract vehicle-context crops around plates and compute 4-corner keypoints.

    Returns:
        List of (crop_image, yolo_pose_lines) tuples.
    """
    h_img, w_img = img.shape[:2]
    results: list[tuple[np.ndarray, list[list[float]]]] = []

    for p_idx, (cx_n, cy_n, w_n, h_n) in enumerate(plate_boxes):
        pw_px = w_n * w_img
        ph_px = h_n * h_img
        px_center = cx_n * w_img
        py_center = cy_n * h_img

        if pw_px < 6.0 or ph_px < 4.0:
            continue

        # Scale factor so plate occupies ~20% to 40% of crop width
        scale_w = rng.uniform(2.2, 3.5)
        scale_h = rng.uniform(2.5, 4.0)

        crop_w = int(round(pw_px * scale_w))
        crop_h = int(round(ph_px * scale_h))

        # Add slight center jitter
        jitter_x = rng.uniform(-0.15, 0.15) * crop_w
        jitter_y = rng.uniform(-0.10, 0.10) * crop_h

        cx1 = int(round(max(0, px_center + jitter_x - crop_w / 2.0)))
        cy1 = int(round(max(0, py_center + jitter_y - crop_h / 2.0)))
        cx2 = int(round(min(w_img, cx1 + crop_w)))
        cy2 = int(round(min(h_img, cy1 + crop_h)))

        # Ensure the plate is fully inside the crop
        p_x1 = px_center - pw_px / 2.0
        p_y1 = py_center - ph_px / 2.0
        p_x2 = px_center + pw_px / 2.0
        p_y2 = py_center + ph_px / 2.0

        cx1 = int(round(min(cx1, p_x1)))
        cy1 = int(round(min(cy1, p_y1)))
        cx2 = int(round(max(cx2, p_x2)))
        cy2 = int(round(max(cy2, p_y2)))

        cx1 = max(0, cx1)
        cy1 = max(0, cy1)
        cx2 = min(w_img, cx2)
        cy2 = min(h_img, cy2)

        actual_cw = cx2 - cx1
        actual_ch = cy2 - cy1
        if actual_cw < 20 or actual_ch < 15:
            continue

        crop = img[cy1:cy2, cx1:cx2].copy()

        # Plate corners relative to crop [TL, TR, BR, BL]
        rel_tl = [p_x1 - cx1, p_y1 - cy1]
        rel_tr = [p_x2 - cx1, p_y1 - cy1]
        rel_br = [p_x2 - cx1, p_y2 - cy1]
        rel_bl = [p_x1 - cx1, p_y2 - cy1]
        corners = np.array([rel_tl, rel_tr, rel_br, rel_bl], dtype=np.float32)

        # Apply controlled perspective homography jitter for training data
        if apply_perspective_aug and split_name == "train" and rng.random() < 0.60:
            # Jitter corners by up to ±15% of plate width/height
            jitter_corners = corners.copy()
            jitter_scale = 0.15
            for k in range(4):
                jitter_corners[k, 0] += rng.uniform(-jitter_scale, jitter_scale) * pw_px
                jitter_corners[k, 1] += rng.uniform(-jitter_scale, jitter_scale) * ph_px

            # Ensure jittered corners stay strictly within the crop bounds before warping
            jitter_corners[:, 0] = np.clip(jitter_corners[:, 0], 1.0, float(actual_cw - 2))
            jitter_corners[:, 1] = np.clip(jitter_corners[:, 1], 1.0, float(actual_ch - 2))

            # Compute homography from original corners to jittered corners
            try:
                h_mat = cv2.getPerspectiveTransform(corners, jitter_corners)
                crop = cv2.warpPerspective(
                    crop,
                    h_mat,
                    (actual_cw, actual_ch),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                corners = jitter_corners
            except Exception:
                pass

        # Re-order corners clockwise
        corners = order_points(corners)

        # Compute tight bounding box around the 4 corners
        min_x = max(0.0, float(np.min(corners[:, 0])))
        min_y = max(0.0, float(np.min(corners[:, 1])))
        max_x = min(float(actual_cw), float(np.max(corners[:, 0])))
        max_y = min(float(actual_ch), float(np.max(corners[:, 1])))

        box_w = max_x - min_x
        box_h = max_y - min_y
        box_cx = min_x + box_w / 2.0
        box_cy = min_y + box_h / 2.0

        if box_w <= 2.0 or box_h <= 2.0:
            continue

        # Normalize to [0, 1]
        norm_cx = box_cx / actual_cw
        norm_cy = box_cy / actual_ch
        norm_w = box_w / actual_cw
        norm_h = box_h / actual_ch

        # Keypoints: [x_n, y_n, 2] where 2 = visible and labeled
        kpts_norm = []
        for k in range(4):
            kx = np.clip(corners[k, 0] / actual_cw, 0.0, 1.0)
            ky = np.clip(corners[k, 1] / actual_ch, 0.0, 1.0)
            kpts_norm.extend([float(kx), float(ky), 2.0])

        line = [0.0, norm_cx, norm_cy, norm_w, norm_h, *kpts_norm]
        results.append((crop, [line]))

    return results


def process_dataset(
    roboflow_dir: Path,
    output_dir: Path,
    raw_external_dir: Path,
    seed: int = 42,
) -> dict[str, int]:
    """Execute complete dataset ingestion, temporal splitting, and crop extraction."""
    rng = random.Random(seed)
    np.random.seed(seed)

    print(f"[*] Ingesting Roboflow dataset from: {roboflow_dir}")
    samples = collect_unique_roboflow_samples(roboflow_dir)
    print(f"[+] Found {len(samples)} unique annotated frames.")

    # Archive copy into data/raw/external_plates/ if not already present
    if not (raw_external_dir / "images").exists():
        raw_external_dir.mkdir(parents=True, exist_ok=True)
        print(f"[*] Copying raw external dataset to: {raw_external_dir}")
        for _, img_p, lbl_p in samples:
            out_img = raw_external_dir / "images" / img_p.name
            out_lbl = raw_external_dir / "labels" / lbl_p.name
            out_img.parent.mkdir(parents=True, exist_ok=True)
            out_lbl.parent.mkdir(parents=True, exist_ok=True)
            if not out_img.exists():
                shutil.copy2(img_p, out_img)
            if not out_lbl.exists():
                shutil.copy2(lbl_p, out_lbl)

    # Split samples
    splits = split_samples_temporally(samples)

    # Clean and prepare output directories
    if output_dir.exists():
        shutil.rmtree(output_dir)

    counts: dict[str, int] = {}

    for split_name, split_list in splits.items():
        img_out_dir = output_dir / split_name / "images"
        lbl_out_dir = output_dir / split_name / "labels"
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        crop_count = 0
        for f_idx, img_p, lbl_p in split_list:
            img = cv2.imread(str(img_p))
            if img is None:
                continue

            lines = lbl_p.read_text(encoding="utf-8").splitlines()
            plate_boxes: list[tuple[float, float, float, float]] = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    plate_boxes.append(
                        (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
                    )

            if not plate_boxes:
                continue

            crops = generate_vehicle_context_crops(
                img=img,
                plate_boxes=plate_boxes,
                split_name=split_name,
                base_stem=img_p.stem,
                rng=rng,
                apply_perspective_aug=(split_name == "train"),
            )

            for c_idx, (crop_img, pose_lines) in enumerate(crops):
                stem = f"{split_name}_f{f_idx:04d}_c{c_idx:02d}_{img_p.stem[:12]}"
                cv2.imwrite(str(img_out_dir / f"{stem}.jpg"), crop_img)

                formatted_lines = []
                for pl in pose_lines:
                    cls_id = int(pl[0])
                    coords = " ".join(f"{v:.6f}" for v in pl[1:5])
                    kpts = " ".join(
                        f"{v:.6f}" if (idx % 3 != 2) else f"{int(v)}"
                        for idx, v in enumerate(pl[5:])
                    )
                    formatted_lines.append(f"{cls_id} {coords} {kpts}")

                (lbl_out_dir / f"{stem}.txt").write_text(
                    "\n".join(formatted_lines), encoding="utf-8"
                )
                crop_count += 1

        counts[split_name] = crop_count
        print(f"[+] Generated {crop_count} vehicle context crops for {split_name} split.")

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare YOLO-Pose Thai license plate dataset")
    parser.add_argument(
        "--roboflow-dir",
        type=Path,
        default=Path(r"C:\Users\Samak\Desktop\roboflow"),
        help="Path to Roboflow dataset",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/plates_pose"),
        help="Destination directory for processed YOLO-Pose dataset",
    )
    parser.add_argument(
        "--raw-external-dir",
        type=Path,
        default=Path("data/raw/external_plates"),
        help="Local private storage for raw external dataset",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    roboflow_dir = args.roboflow_dir
    if not roboflow_dir.exists():
        if args.raw_external_dir.exists():
            print(f"[!] {roboflow_dir} not found. Falling back to {args.raw_external_dir}")
            roboflow_dir = args.raw_external_dir
        else:
            raise FileNotFoundError(f"Roboflow directory not found: {roboflow_dir}")

    counts = process_dataset(
        roboflow_dir=roboflow_dir,
        output_dir=args.output_dir,
        raw_external_dir=args.raw_external_dir,
        seed=args.seed,
    )
    print("\n[+] Dataset preparation complete:")
    for split, count in counts.items():
        print(f"    - {split:5s}: {count} crops")


if __name__ == "__main__":
    main()
