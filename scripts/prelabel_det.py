"""Script to sample video frames and generate draft bounding boxes using YOLO11x.

This script implements model-assisted pre-labeling for Week 1 (det_eval v0)
and Week 3 (det_eval v1 with expanded 480 frames + pickup draft assistance).
It extracts evenly spaced frames from raw video scenes and uses YOLO11x (COCO pretrained)
plus pickup-heuristic assistance to generate draft annotations in standard YOLO format.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import torch
from tqdm import tqdm
from ultralytics import YOLO

from src.detection.dataset_utils import (
    COCO_TO_TARGET,
    TARGET_CLASSES,
    infer_pickup_candidate,
)


def sample_frame_indices(total_frames: int, num_samples: int) -> list[int]:
    """Calculate evenly distributed frame indices across the video duration."""
    if total_frames <= num_samples:
        return list(range(total_frames))
    step = total_frames / (num_samples + 1)
    return [int(step * (i + 1)) for i in range(num_samples)]


def process_scene(
    scene_dir: Path,
    output_dir: Path,
    model: YOLO,
    num_samples: int,
    conf_threshold: float,
    device: str,
    assist_pickup: bool = True,
) -> tuple[int, dict[str, int]]:
    """Extract frames and generate draft labels for a single scene."""
    video_files = list(scene_dir.glob("*.mp4")) + list(scene_dir.glob("*.avi"))
    if not video_files:
        print(f"[-] No video found in {scene_dir}")
        return 0, {}

    video_path = video_files[0]
    scene_id = scene_dir.name
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"[-] Failed to open video: {video_path}")
        return 0, {}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"[*] Processing {scene_id}: {total_frames} frames ({fps:.1f} fps)")

    target_indices = set(sample_frame_indices(total_frames, num_samples))
    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    # Clean existing old frames for this specific scene to prevent index mixing
    old_images = list(images_dir.glob(f"{scene_id}_frame_*.jpg"))
    for old_img in old_images:
        old_img.unlink(missing_ok=True)
        (labels_dir / f"{old_img.stem}.txt").unlink(missing_ok=True)
    if old_images:
        print(f"[*] Cleared {len(old_images)} outdated frames for {scene_id} before re-sampling.")

    extracted_count = 0
    class_counts: dict[str, int] = {cls_name: 0 for cls_name in TARGET_CLASSES}

    frame_idx = 0
    pbar = tqdm(total=len(target_indices), desc=f"  {scene_id}")

    while cap.isOpened() and len(target_indices) > 0:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx in target_indices:
            target_indices.remove(frame_idx)
            frame_name = f"{scene_id}_frame_{frame_idx:05d}"
            image_path = images_dir / f"{frame_name}.jpg"
            label_path = labels_dir / f"{frame_name}.txt"

            # 1. Save frame as image
            cv2.imwrite(str(image_path), frame)
            h_px, w_px = frame.shape[:2]
            img_aspect = float(w_px) / max(float(h_px), 1.0)

            # 2. Run inference with YOLO11x
            results = model.predict(
                source=frame,
                conf=conf_threshold,
                device=device,
                classes=list(COCO_TO_TARGET.keys()),
                verbose=False,
            )

            # 3. Write labels in YOLO normalized format: <class_id> <x_center> <y_center> <w> <h>
            lines = []
            for box in results[0].boxes:
                coco_cls = int(box.cls.item())
                if coco_cls not in COCO_TO_TARGET:
                    continue

                target_cls = COCO_TO_TARGET[coco_cls]
                conf = float(box.conf.item())
                xywhn = box.xywhn[0].tolist()
                cx, cy, w, h = xywhn[0], xywhn[1], xywhn[2], xywhn[3]

                if assist_pickup and target_cls in (0, 3):
                    target_cls = infer_pickup_candidate(
                        target_cls, w, h, conf, img_aspect=img_aspect
                    )

                class_counts[TARGET_CLASSES[target_cls]] += 1
                lines.append(f"{target_cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

            label_path.write_text("\n".join(lines), encoding="utf-8")
            extracted_count += 1
            pbar.update(1)

        frame_idx += 1

    cap.release()
    pbar.close()
    return extracted_count, class_counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract video frames and generate draft annotations (Pre-labeling)"
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Path to directory containing scene folders with videos",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/eval/det_eval_v1_draft"),
        help="Output directory for draft det_eval set (default: data/eval/det_eval_v1_draft)",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=240,
        help="Number of evenly spaced frames to extract per scene (default: 240)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for YOLO draft boxes (default: 0.25)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11x.pt",
        help="YOLO model checkpoint for pre-labeling (default: yolo11x.pt)",
    )
    parser.add_argument(
        "--assist-pickup",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable heuristic candidate assistance for pickup class (default: True)",
    )
    parser.add_argument(
        "--scenes",
        nargs="*",
        default=None,
        help="Specific scene directory names to process (default: all scenes in raw-dir)",
    )
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[*] Loading model {args.model} on {device}...")
    model = YOLO(args.model)

    if args.scenes:
        scene_dirs = [args.raw_dir / s for s in args.scenes if (args.raw_dir / s).is_dir()]
    else:
        # Exclude 'external' if present inside raw-dir
        scene_dirs = [
            p
            for p in sorted(args.raw_dir.iterdir())
            if p.is_dir() and not p.name.startswith("external")
        ]

    if not scene_dirs:
        print(f"[-] No valid scene folders found in {args.raw_dir}")
        return

    print(f"[*] Found {len(scene_dirs)} scene(s) to process in {args.raw_dir}")
    total_extracted = 0
    total_class_counts: dict[str, int] = {cls_name: 0 for cls_name in TARGET_CLASSES}

    for scene_dir in scene_dirs:
        count, counts = process_scene(
            scene_dir=scene_dir,
            output_dir=args.output_dir,
            model=model,
            num_samples=args.num_samples,
            conf_threshold=args.conf,
            device=device,
            assist_pickup=args.assist_pickup,
        )
        total_extracted += count
        for cls_name, c in counts.items():
            total_class_counts[cls_name] += c

    # Write classes.txt for annotation tools (CVAT / Label Studio)
    classes_file = args.output_dir / "classes.txt"
    classes_file.write_text("\n".join(TARGET_CLASSES), encoding="utf-8")

    print("\n" + "=" * 50)
    print("[+] Pre-labeling completed!")
    print(f"[+] Total frames extracted: {total_extracted}")
    print(f"[+] Output directory: {args.output_dir}")
    print("[+] Draft bounding box counts:")
    for cls_name, count in total_class_counts.items():
        note = " (✅ มีป้ายร่างช่วยแล้ว ตรวจแก้ใน CVAT)" if cls_name == "pickup" else ""
        print(f"    - {cls_name:<12}: {count:>5} boxes{note}")
    print(f"[+] Classes file saved at: {classes_file}")
    print("=" * 50)


if __name__ == "__main__":
    main()
