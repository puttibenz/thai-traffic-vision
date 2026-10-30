"""Script to ingest and adapt external datasets (Roboflow Universe or non-eval video scenes).

Converts annotations to the project's 5-class standard (DEC-002/DEC-004)
and outputs clean source data into `data/raw/external/`.
Strictly enforces Scene-level split: refuses to extract training data from any
scene reserved for `dev` or `test` in `configs/data/vehicles.yaml`.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from src.detection.dataset_utils import (
    COCO_TO_TARGET,
    TARGET_CLASSES,
    VALID_IMAGE_EXTENSIONS,
    filter_non_eval_scene_dirs,
    infer_pickup_candidate,
    map_external_class_name,
    sanitize_yolo_boxes,
)


def load_reserved_eval_scenes(config_path: Path) -> set[str]:
    """Load reserved dev/test scene names from vehicles.yaml."""
    if not config_path.exists():
        return {"scene_01_cctv", "scene_02_gate"}
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    split_scenes = cfg.get("split_scenes", {})
    reserved: set[str] = set()
    for split_name in ("dev", "test"):
        for sc in split_scenes.get(split_name, []):
            reserved.add(str(sc))
    return reserved


def ingest_roboflow_dataset(
    roboflow_dir: Path,
    output_dir: Path,
    clean_output: bool = True,
    curate_balanced: bool = True,
    max_curated_samples: int = 1500,
) -> int:
    """Ingest a standard Roboflow YOLO dataset export into data/raw/external."""
    yaml_files = list(roboflow_dir.glob("*.yaml")) + list(roboflow_dir.glob("*.yml"))
    if not yaml_files:
        print(f"[-] No data.yaml found in {roboflow_dir}")
        return 0

    with open(yaml_files[0], encoding="utf-8") as f:
        meta = yaml.safe_load(f)

    raw_names = meta.get("names", [])
    if isinstance(raw_names, dict):
        raw_names = [raw_names[k] for k in sorted(raw_names.keys())]

    print(f"[*] Found {len(raw_names)} classes in external dataset: {raw_names}")
    id_mapping: dict[int, int] = {}
    for idx, name in enumerate(raw_names):
        mapped = map_external_class_name(str(name))
        if mapped is not None:
            id_mapping[idx] = mapped
            print(f"    - Mapped '{name}' (idx {idx}) -> {TARGET_CLASSES[mapped]} (ID {mapped})")
        else:
            print(f"    - Ignored '{name}' (idx {idx})")

    if clean_output and output_dir.exists():
        shutil.rmtree(output_dir)

    out_images = output_dir / "images"
    out_labels = output_dir / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)
    (output_dir / ".gitkeep").touch(exist_ok=True)

    img_files = [
        p for p in sorted(roboflow_dir.rglob("*")) if p.suffix.lower() in VALID_IMAGE_EXTENSIONS
    ]

    selected_files = img_files
    if curate_balanced and len(img_files) > max_curated_samples:
        print(f"[*] Applying Targeted Curation to select up to {max_curated_samples} frames...")
        bus_files: list[Path] = []
        truck_files: list[Path] = []
        other_files: list[Path] = []

        for img_p in img_files:
            lbl_p = img_p.parent.parent / "labels" / f"{img_p.stem}.txt"
            if not lbl_p.exists():
                lbl_p = img_p.with_suffix(".txt")
            if not lbl_p.exists():
                continue

            raw_lines = lbl_p.read_text(encoding="utf-8").splitlines()
            target_ids = {
                id_mapping[int(line.split()[0])]
                for line in raw_lines
                if line.strip() and int(line.split()[0]) in id_mapping
            }
            if 4 in target_ids:  # bus (highest priority)
                bus_files.append(img_p)
            elif 3 in target_ids or 2 in target_ids:  # truck or pickup
                truck_files.append(img_p)
            elif target_ids:
                other_files.append(img_p)

        chosen: list[Path] = list(bus_files)
        rem = max_curated_samples - len(chosen)
        if rem > 0 and truck_files:
            chosen.extend(truck_files[:rem])
        rem = max_curated_samples - len(chosen)
        if rem > 0 and other_files:
            chosen.extend(other_files[:rem])

        selected_files = chosen
        truck_count = len(truck_files[: max(0, max_curated_samples - len(bus_files))])
        print(
            f"[+] Curation selected {len(selected_files)} frames "
            f"(Bus: {len(bus_files)}, Truck/Pickup: {truck_count})"
        )

    total_converted = 0
    for img_path in selected_files:
        lbl_path = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            lbl_path = img_path.with_suffix(".txt")
        if not lbl_path.exists():
            continue

        raw_lines = lbl_path.read_text(encoding="utf-8").splitlines()
        mapped_boxes: list[list[float]] = []

        for line in raw_lines:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            src_cls = int(parts[0])
            if src_cls in id_mapping:
                target_cls = id_mapping[src_cls]
                coords = [float(p) for p in parts[1:5]]
                mapped_boxes.append([float(target_cls), coords[0], coords[1], coords[2], coords[3]])

        if mapped_boxes:
            sanitized = sanitize_yolo_boxes(np.array(mapped_boxes, dtype=np.float32))
            if len(sanitized) > 0:
                dest_stem = f"ext_roboflow_{img_path.stem}"
                shutil.copy2(img_path, out_images / f"{dest_stem}{img_path.suffix.lower()}")
                lines_out = [
                    f"{int(b[0])} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}" for b in sanitized
                ]
                (out_labels / f"{dest_stem}.txt").write_text("\n".join(lines_out), encoding="utf-8")
                total_converted += 1

    print(f"[+] Successfully ingested {total_converted} images from Roboflow dataset.")
    return total_converted


def extract_non_eval_train_scenes(
    raw_dir: Path,
    output_dir: Path,
    reserved_eval_scenes: set[str],
    num_samples_per_scene: int = 150,
    model_name: str = "yolo11x.pt",
    clean_output: bool = True,
) -> int:
    """Extract and pre-label training frames ONLY from non-eval video scenes.

    Raises ValueError if only reserved eval scenes (e.g. scene_01_cctv, scene_02_gate) exist.
    """
    candidate_dirs = [
        p
        for p in sorted(raw_dir.iterdir())
        if p.is_dir() and not p.name.startswith("external") and list(p.glob("*.mp4"))
    ]
    allowed_dirs = filter_non_eval_scene_dirs(candidate_dirs, reserved_eval_scenes)
    if not allowed_dirs:
        print(f"[-] No non-eval video scenes found in {raw_dir}.")
        return 0

    if clean_output and output_dir.exists():
        shutil.rmtree(output_dir)

    out_images = output_dir / "images"
    out_labels = output_dir / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)
    (output_dir / ".gitkeep").touch(exist_ok=True)

    model = YOLO(model_name)
    total_extracted = 0

    for scene_dir in allowed_dirs:
        scene_id = scene_dir.name
        video_path = sorted(scene_dir.glob("*.mp4"))[0]
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, total_frames // (num_samples_per_scene + 1))

        for i in range(num_samples_per_scene):
            frame_idx = (i + 1) * step
            if frame_idx >= total_frames:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue

            h, w = frame.shape[:2]
            aspect = float(w) / max(float(h), 1.0)
            results = model.predict(
                source=frame,
                conf=0.25,
                classes=list(COCO_TO_TARGET.keys()),
                verbose=False,
            )

            boxes: list[list[float]] = []
            for box in results[0].boxes:
                coco_cls = int(box.cls.item())
                if coco_cls not in COCO_TO_TARGET:
                    continue
                target_cls = COCO_TO_TARGET[coco_cls]
                conf = float(box.conf.item())
                xywhn = box.xywhn[0].tolist()
                if target_cls in (0, 3):
                    target_cls = infer_pickup_candidate(
                        target_cls, xywhn[2], xywhn[3], conf, img_aspect=aspect
                    )
                boxes.append([float(target_cls), xywhn[0], xywhn[1], xywhn[2], xywhn[3]])

            sanitized = sanitize_yolo_boxes(np.array(boxes, dtype=np.float32)) if boxes else []
            stem = f"{scene_id}_frame_{frame_idx:05d}"
            cv2.imwrite(str(out_images / f"{stem}.jpg"), frame)
            lines = [f"{int(b[0])} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}" for b in sanitized]
            (out_labels / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            total_extracted += 1

        cap.release()

    print(f"[+] Extracted {total_extracted} draft training frames from non-eval scenes.")
    return total_extracted


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest external Roboflow dataset or non-eval training scenes"
    )
    parser.add_argument(
        "--roboflow-dir",
        type=Path,
        default=None,
        help="Path to unzipped Roboflow dataset directory (containing data.yaml)",
    )
    parser.add_argument(
        "--train-scenes-dir",
        type=Path,
        default=None,
        help="Path to directory with non-eval video scenes (blocks dev/test scenes)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data/vehicles.yaml"),
        help="Path to vehicles.yaml to check reserved dev/test scenes",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw/external"),
        help="Target output directory for adapted external dataset (default: data/raw/external)",
    )
    parser.add_argument(
        "--clean",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Clean target output directory before ingestion (default: True)",
    )
    parser.add_argument(
        "--curate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply targeted curation to balance minority classes (default: True)",
    )
    parser.add_argument(
        "--max-curated-samples",
        type=int,
        default=1500,
        help="Maximum curated samples to extract (default: 1500)",
    )
    args = parser.parse_args()

    reserved = load_reserved_eval_scenes(args.config)

    if args.roboflow_dir and args.roboflow_dir.exists():
        ingest_roboflow_dataset(
            args.roboflow_dir,
            args.output_dir,
            clean_output=args.clean,
            curate_balanced=args.curate,
            max_curated_samples=args.max_curated_samples,
        )
    elif args.train_scenes_dir and args.train_scenes_dir.exists():
        extract_non_eval_train_scenes(
            args.train_scenes_dir, args.output_dir, reserved, clean_output=args.clean
        )
    else:
        print(
            "[!] Specify --roboflow-dir <path> (Roboflow YOLO export) or "
            "--train-scenes-dir <path> (non-eval video scenes)."
        )


if __name__ == "__main__":
    main()
