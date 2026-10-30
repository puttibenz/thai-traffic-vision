"""Training pipeline script for fine-tuning YOLO11 models on Thai traffic data (Issue #11).

Supports:
- YOLO11n and YOLO11s fine-tuning on configs/data/vehicles.yaml
- Reproducibility tracking: Seed 42, AMP, DVC data hash, Weights SHA-256
- Augmentation parameterization (mosaic, close_mosaic, scale, cls, copy_paste, imgsz)
- Experiment logging to MLflow and weights export to models/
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
        prep_stage = stages.get("prepare_det", {})
        for out in prep_stage.get("outs", []):
            if "data/processed/vehicles" in out.get("path", ""):
                return str(out.get("md5", "unknown"))
    except Exception as e:
        print(f"[!] Warning: Could not read DVC hash from {dvc_lock_path}: {e}")

    return "unknown"


def train_model(
    model_name: str,
    data_cfg: Path,
    epochs: int = 50,
    patience: int = 15,
    batch_size: int = 16,
    imgsz: int = 640,
    seed: int = 42,
    device: str | int = 0,
    run_name: str = "yolo11n_thai_v1",
    project_dir: Path = Path("runs/train"),
    mosaic: float = 1.0,
    close_mosaic: int = 10,
    scale: float = 0.5,
    cls_gain: float = 0.5,
    copy_paste: float = 0.0,
    workers: int = 2,
    export_weights: Path | None = None,
) -> dict[str, Any]:
    """Train YOLO11 model with Ultralytics and track metadata via MLflow.

    Returns:
        Dictionary containing run summary and weights paths.
    """
    data_hash = get_dvc_data_hash()
    print(f"[*] Starting YOLO fine-tuning: {model_name} on {data_cfg}")
    print(f"[*] DVC Data Hash: {data_hash} | Seed: {seed} | Device: {device}")

    # Initialize model
    model = YOLO(model_name)

    # Train model with Ultralytics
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
        cls=cls_gain,
        copy_paste=copy_paste,
        workers=workers,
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

    # Export weights if requested
    exported_path_str = ""
    if export_weights and best_pt.exists():
        export_weights.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, export_weights)
        exported_path_str = str(export_weights)
        print(f"[+] Exported best weights to: {export_weights}")

    # Track to MLflow
    mlflow.set_experiment("ThaiTraffic-Detection")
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
        mlflow.log_param("cls_gain", cls_gain)
        mlflow.log_param("copy_paste", copy_paste)
        mlflow.log_param("weights_sha256", best_sha256)

        # Log final metrics if available
        if hasattr(results, "results_dict") and isinstance(results.results_dict, dict):
            for k, v in results.results_dict.items():
                if isinstance(v, (int, float)):
                    clean_k = k.replace("(", "_").replace(")", "").replace("/", "_")
                    mlflow.log_metric(f"yolo_{clean_k}", float(v))

    summary = {
        "run_name": run_name,
        "base_model": model_name,
        "dvc_data_hash": data_hash,
        "best_weights": str(best_pt),
        "exported_weights": exported_path_str,
        "weights_sha256": best_sha256,
        "epochs_trained": epochs,
        "hyperparameters": {
            "batch_size": batch_size,
            "imgsz": imgsz,
            "seed": seed,
            "mosaic": mosaic,
            "close_mosaic": close_mosaic,
            "scale": scale,
            "cls_gain": cls_gain,
            "copy_paste": copy_paste,
        },
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO11 for Thai Traffic Vision")
    parser.add_argument(
        "--model", type=str, default="yolo11n.pt", help="Base model weights or architecture"
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("configs/data/vehicles.yaml"),
        help="Path to data YAML config",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--device",
        type=str,
        default="0" if torch.cuda.is_available() else "cpu",
        help="CUDA device or cpu",
    )
    parser.add_argument("--name", type=str, default="yolo11n_thai_v1", help="Experiment run name")
    parser.add_argument(
        "--project", type=Path, default=Path("runs/train"), help="Project save directory"
    )
    parser.add_argument("--mosaic", type=float, default=1.0, help="Mosaic augmentation probability")
    parser.add_argument(
        "--close-mosaic", type=int, default=10, help="Disable mosaic for final N epochs"
    )
    parser.add_argument("--scale", type=float, default=0.5, help="Image scale gain (+/- gain)")
    parser.add_argument("--cls", type=float, default=0.5, help="Class loss gain")
    parser.add_argument(
        "--copy-paste", type=float, default=0.0, help="Segment copy-paste probability"
    )
    parser.add_argument(
        "--workers", type=int, default=2, help="Number of dataloader worker processes (default: 2)"
    )
    parser.add_argument(
        "--export-weights", type=Path, default=None, help="Destination to export best.pt"
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output path for training summary JSON",
    )
    args = parser.parse_args()

    summary = train_model(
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
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        scale=args.scale,
        cls_gain=args.cls,
        copy_paste=args.copy_paste,
        workers=args.workers,
        export_weights=args.export_weights,
    )

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"[+] Saved training summary JSON to: {args.output_json}")


if __name__ == "__main__":
    main()
