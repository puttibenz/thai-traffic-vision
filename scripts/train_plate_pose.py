"""Training pipeline script for fine-tuning YOLO11n-pose on Thai license plates (Issue #37 / W08-5).

Supports:
- YOLO11n-pose fine-tuning on configs/data/plates_pose.yaml
- Reproducibility tracking: Seed 42, AMP, Weights SHA-256
- Augmentation control (fliplr=0.5 with flip_idx=[1, 0, 3, 2], mosaic=0.5, scale=0.3)
- Experiment logging to MLflow (ThaiTraffic-ALPR) and weights export to models/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import mlflow
import torch
import yaml
from ultralytics import YOLO


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 checksum of a file."""
    if not file_path.exists():
        return ""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_dvc_data_hash(dvc_lock_path: Path = Path("dvc.lock")) -> str:
    """Extract processed dataset MD5 hash from dvc.lock for reproducibility tracking."""
    if not dvc_lock_path.exists():
        return "unversioned"

    try:
        with open(dvc_lock_path, encoding="utf-8") as f:
            lock_data = yaml.safe_load(f)

        stages = lock_data.get("stages", {})
        prep_stage = stages.get("prepare_plate_pose", {})
        for out in prep_stage.get("outs", []):
            if "plates_pose" in out.get("path", ""):
                return str(out.get("md5", "unknown"))
    except Exception as e:
        print(f"[!] Warning: Could not read DVC hash from {dvc_lock_path}: {e}")

    return "unknown"


def train_plate_pose(
    model_name: str = "yolo11n-pose.pt",
    data_cfg: Path = Path("configs/data/plates_pose.yaml"),
    epochs: int = 50,
    patience: int = 15,
    batch_size: int = 16,
    imgsz: int = 640,
    seed: int = 42,
    device: str | int = 0,
    run_name: str = "yolo11n_plate_pose_v1",
    project_dir: Path = Path("runs/pose"),
    mosaic: float = 0.5,
    close_mosaic: int = 10,
    scale: float = 0.3,
    export_weights: Path | None = Path("models/yolo11n_plate_pose_v1.pt"),
) -> dict[str, Any]:
    """Train YOLO11-pose on Thai license plates and log run to MLflow."""
    data_hash = get_dvc_data_hash()
    print(f"[*] Starting YOLO11-pose fine-tuning: {model_name} on {data_cfg}")
    print(f"[*] DVC Data Hash: {data_hash} | Seed: {seed} | Device: {device} | Epochs: {epochs}")

    model = YOLO(model_name)

    results = model.train(
        data=str(data_cfg),
        epochs=epochs,
        patience=patience,
        batch=batch_size,
        imgsz=imgsz,
        seed=seed,
        device=device,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        amp=True,
        cos_lr=True,
        mosaic=mosaic,
        close_mosaic=close_mosaic,
        scale=scale,
        verbose=True,
        plots=True,
    )

    if hasattr(model, "trainer") and model.trainer:
        save_dir = Path(model.trainer.save_dir)
    else:
        save_dir = project_dir / run_name

    best_pt = save_dir / "weights" / "best.pt"
    best_sha256 = compute_file_sha256(best_pt) if best_pt.exists() else ""
    print(f"[+] Training finished. Best weights: {best_pt} (SHA-256: {best_sha256[:12]}...)")

    exported_path_str = ""
    if export_weights and best_pt.exists():
        export_weights.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, export_weights)
        exported_path_str = str(export_weights)
        print(f"[+] Exported best weights to: {export_weights}")

    # Track to MLflow
    mlflow.set_experiment("ThaiTraffic-ALPR")
    with mlflow.start_run(run_name=f"train-{run_name}"):
        mlflow.log_param("base_model", model_name)
        mlflow.log_param("data_cfg", str(data_cfg))
        mlflow.log_param("dvc_data_hash", data_hash)
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("patience", patience)
        mlflow.log_param("batch_size", batch_size)
        mlflow.log_param("imgsz", imgsz)
        mlflow.log_param("seed", seed)
        mlflow.log_param("mosaic", mosaic)
        mlflow.log_param("close_mosaic", close_mosaic)
        mlflow.log_param("scale", scale)
        mlflow.log_param("weights_sha256", best_sha256)

        if hasattr(results, "results_dict") and isinstance(results.results_dict, dict):
            for k, v in results.results_dict.items():
                if isinstance(v, int | float):
                    clean_k = k.replace("(", "_").replace(")", "").replace("/", "_")
                    mlflow.log_metric(f"pose_{clean_k}", float(v))

    summary = {
        "run_name": run_name,
        "base_model": model_name,
        "best_weights": str(best_pt),
        "exported_weights": exported_path_str,
        "weights_sha256": best_sha256,
        "dvc_data_hash": data_hash,
        "epochs_trained": epochs,
        "hyperparameters": {
            "batch_size": batch_size,
            "imgsz": imgsz,
            "seed": seed,
            "mosaic": mosaic,
            "close_mosaic": close_mosaic,
            "scale": scale,
        },
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO11n-pose on Thai license plates")
    parser.add_argument("--model", type=str, default="yolo11n-pose.pt", help="Base model weights")
    parser.add_argument(
        "--data", type=Path, default=Path("configs/data/plates_pose.yaml"), help="Data config"
    )
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--device", type=str, default="0" if torch.cuda.is_available() else "cpu", help="Device"
    )
    parser.add_argument("--name", type=str, default="yolo11n_plate_pose_v1", help="Run name")
    parser.add_argument("--project", type=Path, default=Path("runs/pose"), help="Save directory")
    parser.add_argument(
        "--export-weights",
        type=Path,
        default=Path("models/yolo11n_plate_pose_v1.pt"),
        help="Export target",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Summary JSON output")
    args = parser.parse_args()

    summary = train_plate_pose(
        model_name=args.model,
        data_cfg=args.data,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch,
        imgsz=args.imgsz,
        seed=args.seed,
        device=args.device,
        run_name=args.name,
        project_dir=args.project,
        export_weights=args.export_weights,
    )

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"[+] Saved training summary JSON to: {args.output_json}")


if __name__ == "__main__":
    main()
