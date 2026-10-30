"""Curriculum training pipeline for Thai ALPR CRNN model (Issue #49 / W10-4).

Trains CRNN on top-band license plate images using Connectionist Temporal Classification.
Curriculum Strategy:
- Stage 1 (Pre-training): Train on synthetic Thai license plate images to learn glyphs & alignment.
- Stage 2 (Fine-tuning with Replay): Fine-tune on real Thai license plates mixed with synth samples
  to adapt to real-world camera artifacts without catastrophic forgetting.
- Validation: Evaluates Plate CER and Exact Match on real 'dev' split crops after every epoch.
- Checkpointing: Saves the model with lowest dev CER to models/crnn_thai_v1.pt.
- MLflow Tracking: Logs loss, validation CER, and exact match to experiment ThaiTraffic-ALPR.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
from pathlib import Path
from typing import Any

import cv2
import mlflow
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.alpr.crnn import CRNN, preprocess_plate_band
from src.alpr.ctc import ctc_greedy_decode, encode_text_batch
from src.alpr.synth import THAI_PLATE_CHARSET
from src.evaluation.ocr_eval import compute_cer, normalize_plate_text


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 checksum of a file."""
    if not file_path.exists():
        return ""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def read_image_safe(path: Path | str) -> np.ndarray | None:
    """Safely read an image file, robust against Windows Unicode path encoding."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        data = np.fromfile(str(p), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


class PlateBandDataset(Dataset):
    """PyTorch Dataset for license plate top-band images and labels."""

    def __init__(
        self,
        samples: list[dict[str, str]],
        augment: bool = False,
    ) -> None:
        """Initialize dataset.

        Args:
            samples: List of dicts containing 'image_path' and 'plate_number'.
            augment: If True, applies random photometric and spatial augmentations.
        """
        self.samples = samples
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def _apply_augmentations(self, img: np.ndarray) -> np.ndarray:
        """Apply realistic traffic scene augmentations suitable for text strips."""
        h, w = img.shape[:2]

        # 1. Random Brightness & Contrast variation
        if random.random() < 0.6:
            alpha = random.uniform(0.65, 1.35)  # contrast
            beta = random.uniform(-35, 35)      # brightness
            img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

        # 2. Random Stroke Dilation / Erosion (simulating camera optical blur / exposure)
        if random.random() < 0.35:
            k = random.choice([2, 3])
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
            # On dark text on light background: erode expands dark text, dilate thins it
            if random.random() < 0.5:
                img = cv2.erode(img, kernel, iterations=1)
            else:
                img = cv2.dilate(img, kernel, iterations=1)

        # 3. Random Blur (Gaussian or Motion blur)
        if random.random() < 0.4:
            if random.random() < 0.5:
                # Horizontal motion blur
                ksize = random.choice([3, 5])
                kernel = np.zeros((ksize, ksize), dtype=np.float32)
                kernel[ksize // 2, :] = 1.0 / ksize
                img = cv2.filter2D(img, -1, kernel)
            else:
                ksize = random.choice([3, 5])
                img = cv2.GaussianBlur(img, (ksize, ksize), 0)

        # 4. Random Local Contrast Enhancement (CLAHE)
        if random.random() < 0.30:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
            clahe = cv2.createCLAHE(clipLimit=random.uniform(1.5, 3.0), tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            img = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR) if img.ndim == 3 else enhanced

        # 5. Random Translation (+/- 2 pixels x, +/- 1 pixel y)
        if random.random() < 0.45:
            dx = random.randint(-2, 2)
            dy = random.randint(-1, 1)
            m = np.float32([[1, 0, dx], [0, 1, dy]])
            img = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)

        # 6. Additive Gaussian Noise
        if random.random() < 0.30:
            sigma = random.uniform(5.0, 15.0)
            noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
            noisy = img.astype(np.float32) + noise
            img = np.clip(noisy, 0, 255).astype(np.uint8)

        # 7. Random Cutout / Occlusion (simulating screw hole or dirt spot)
        if random.random() < 0.25:
            ch, cw = img.shape[:2]
            x0 = random.randint(0, max(0, cw - 12))
            y0 = random.randint(0, max(0, ch - 8))
            bw = random.randint(4, 10)
            bh = random.randint(4, 8)
            color = random.randint(70, 160)
            img[y0:y0 + bh, x0:x0 + bw] = color

        return img

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.samples[idx]
        img_p = Path(rec["image_path"])
        raw_text = rec["plate_number"]
        norm_text = normalize_plate_text(raw_text)

        img = read_image_safe(img_p)
        if img is None:
            # Fallback to black image if file is missing/corrupted
            img = np.zeros((48, 160, 3), dtype=np.uint8)

        if self.augment:
            img = self._apply_augmentations(img)

        # Preprocess using contract function -> (1, 1, 48, 160) -> squeeze(0) -> (1, 48, 160)
        img_tensor = preprocess_plate_band(img, target_size=(160, 48)).squeeze(0)

        return {
            "image": img_tensor,
            "text": norm_text,
        }


def collate_crnn_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate batch items into tensors ready for CRNN and CTCLoss."""
    images = torch.stack([item["image"] for item in batch], dim=0)
    texts = [item["text"] for item in batch]

    # Filter out any sample that has empty string after normalization
    valid_indices = [i for i, t in enumerate(texts) if len(t) > 0]
    if len(valid_indices) < len(texts):
        if not valid_indices:
            # Fallback for degenerate all-empty batch
            texts = ["0"]
            images = images[:1]
        else:
            images = images[valid_indices]
            texts = [texts[i] for i in valid_indices]

    targets, target_lengths = encode_text_batch(texts, charset=THAI_PLATE_CHARSET)
    batch_size = images.shape[0]
    input_lengths = torch.full((batch_size,), 40, dtype=torch.int64)

    return {
        "images": images,
        "targets": targets,
        "target_lengths": target_lengths,
        "input_lengths": input_lengths,
        "texts": texts,
    }


def load_dataset_samples(
    synth_csv: Path,
    real_csv: Path,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Load and partition synthetic and real plate datasets."""
    synth_samples: list[dict[str, str]] = []
    if synth_csv.exists():
        # Map disk files by numeric index prefix to handle Windows non-ASCII filenames
        top_bands_dir = synth_csv.parent / "top_bands"
        disk_files: dict[int, Path] = {}
        if top_bands_dir.exists():
            for f in top_bands_dir.glob("synth_*.jpg"):
                parts = f.stem.split("_")
                if len(parts) >= 2 and parts[1].isdigit():
                    disk_files[int(parts[1])] = f

        with open(synth_csv, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                text = row.get("plate_number", "")
                p_disk = disk_files.get(idx)
                if p_disk and p_disk.exists() and text:
                    synth_samples.append({"image_path": str(p_disk), "plate_number": text})
                else:
                    p = row.get("top_path") or row.get("top_band_path")
                    if p and Path(p).exists() and text:
                        synth_samples.append({"image_path": p, "plate_number": text})

    real_train_samples: list[dict[str, str]] = []
    real_dev_samples: list[dict[str, str]] = []

    if real_csv.exists():
        with open(real_csv, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                p = row.get("top_band_path") or row.get("image_path")
                text = row.get("plate_number", "")
                split = row.get("split", "")
                if p and Path(p).exists() and text:
                    item = {"image_path": p, "plate_number": text}
                    if split == "train":
                        real_train_samples.append(item)
                    elif split == "dev":
                        real_dev_samples.append(item)

    return synth_samples, real_train_samples, real_dev_samples


def evaluate_dev_cer(
    model: CRNN,
    dev_loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate Character Error Rate and Exact Match on validation set."""
    model.eval()
    total_samples = 0
    exact_matches = 0
    total_cer = 0.0

    with torch.no_grad():
        for batch in dev_loader:
            images = batch["images"].to(device)
            targets = batch["texts"]

            log_probs = model(images)  # (40, B, 53)
            preds = ctc_greedy_decode(log_probs, charset=THAI_PLATE_CHARSET)

            for pred, gt in zip(preds, targets):
                total_samples += 1
                cer = compute_cer(pred, gt, normalize=True)
                total_cer += cer
                if normalize_plate_text(pred) == normalize_plate_text(gt):
                    exact_matches += 1

    if total_samples == 0:
        return 1.0, 0.0

    mean_cer = total_cer / total_samples
    exact_match_rate = exact_matches / total_samples
    return mean_cer, exact_match_rate


def train_crnn(
    synth_csv: Path = Path("data/processed/synth_plates/labels.csv"),
    real_csv: Path = Path("data/eval/plates.csv"),
    output_weights: Path = Path("models/crnn_thai_v1.pt"),
    stage1_epochs: int = 30,
    stage2_epochs: int = 30,
    batch_size: int = 32,
    lr_stage1: float = 1e-3,
    lr_stage2: float = 2e-4,
    seed: int = 42,
    init_weights: Path | None = None,
    real_replicate: int = 5,
    synth_replay: int = 2000,
    export_onnx: bool = True,
) -> dict[str, Any]:
    """Execute Curriculum Training for CRNN."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Starting CRNN Curriculum Training on device: {device}")

    # 1. Load Data
    synth_samples, real_train_samples, real_dev_samples = load_dataset_samples(
        synth_csv=synth_csv,
        real_csv=real_csv,
    )
    print(
        f"[*] Dataset partition: Synthetic={len(synth_samples)}, "
        f"Real Train={len(real_train_samples)}, Real Dev={len(real_dev_samples)}"
    )

    if not synth_samples and not real_train_samples:
        raise RuntimeError("No training samples found in synthetic or real datasets.")

    dev_dataset = PlateBandDataset(real_dev_samples, augment=False)
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_crnn_batch,
    )

    # 2. Initialize Model, Loss, Optimizer
    num_classes = len(THAI_PLATE_CHARSET) + 1  # 53
    model = CRNN(num_classes=num_classes, in_channels=1, hidden_size=256).to(device)
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)

    best_dev_cer = float("inf")
    best_exact_match = 0.0
    output_weights.parent.mkdir(parents=True, exist_ok=True)

    if init_weights is not None and init_weights.exists():
        print(f"[*] Loading initial checkpoint from {init_weights}")
        st = torch.load(str(init_weights), map_location=device, weights_only=True)
        model.load_state_dict(st["model_state_dict"] if "model_state_dict" in st else st)
        base_cer, base_em = evaluate_dev_cer(model, dev_loader, device)
        best_dev_cer = base_cer
        best_exact_match = base_em
        print(f"[*] Base model initial Dev CER: {base_cer * 100:.2f}%, EM: {base_em * 100:.2f}%")

    # Initialize MLflow run
    mlflow.set_experiment("ThaiTraffic-ALPR")
    with mlflow.start_run(run_name="train-crnn-curriculum-v1"):
        mlflow.log_params(
            {
                "stage1_epochs": stage1_epochs,
                "stage2_epochs": stage2_epochs,
                "batch_size": batch_size,
                "lr_stage1": lr_stage1,
                "lr_stage2": lr_stage2,
                "device": str(device),
                "num_classes": num_classes,
                "num_synth": len(synth_samples),
                "num_real_train": len(real_train_samples),
                "num_real_dev": len(real_dev_samples),
                "init_weights": str(init_weights) if init_weights else "none",
                "real_replicate": real_replicate,
                "synth_replay": synth_replay,
            }
        )

        global_epoch = 0

        # -------------------------------------------------------------
        # STAGE 1: Synthetic Pre-training
        # -------------------------------------------------------------
        if stage1_epochs > 0:
            print("\n" + "=" * 65)
            print("STAGE 1: Pre-training on Synthetic Dataset (Glyphs & CTC Alignment)")
            print("=" * 65)

            stage1_dataset = PlateBandDataset(synth_samples, augment=True)
            stage1_loader = DataLoader(
                stage1_dataset,
                batch_size=batch_size,
                shuffle=True,
                collate_fn=collate_crnn_batch,
                drop_last=False,
            )

            optimizer = torch.optim.AdamW(model.parameters(), lr=lr_stage1, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=stage1_epochs, eta_min=1e-5
            )

            for ep in range(1, stage1_epochs + 1):
                global_epoch += 1
                model.train()
                running_loss = 0.0
                total_batches = 0

                pbar = tqdm(stage1_loader, desc=f"Stage 1 Epoch {ep}/{stage1_epochs}")
                for batch in pbar:
                    images = batch["images"].to(device)
                    targets = batch["targets"].to(device)
                    input_lengths = batch["input_lengths"].to(device)
                    target_lengths = batch["target_lengths"].to(device)

                    optimizer.zero_grad()
                    log_probs = model(images)  # (40, B, 53)

                    loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)
                    if not torch.isnan(loss) and not torch.isinf(loss):
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                        optimizer.step()
                        running_loss += float(loss.item())
                        total_batches += 1
                        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

                scheduler.step()
                avg_train_loss = running_loss / max(total_batches, 1)

                # Evaluate dev set
                dev_cer, dev_em = evaluate_dev_cer(model, dev_loader, device)
                print(
                    f"[*] S1 Epoch {ep:02d} | Train Loss: {avg_train_loss:.4f} | "
                    f"Dev CER: {dev_cer * 100:.2f}% | Dev EM: {dev_em * 100:.2f}%"
                )

                mlflow.log_metrics(
                    {
                        "train_loss": avg_train_loss,
                        "dev_cer": dev_cer,
                        "dev_exact_match": dev_em,
                        "lr": scheduler.get_last_lr()[0],
                    },
                    step=global_epoch,
                )

                if dev_cer < best_dev_cer:
                    best_dev_cer = dev_cer
                    best_exact_match = dev_em
                    torch.save(model.state_dict(), str(output_weights))
                    print(
                        f"    [+] New Best Checkpoint saved to {output_weights} "
                        f"(Dev CER: {dev_cer * 100:.2f}%)"
                    )

        # -------------------------------------------------------------
        # STAGE 2: Fine-tuning with Replay Mix (Real Train + Synth Replay)
        # -------------------------------------------------------------
        print("\n" + "=" * 65)
        print("STAGE 2: Fine-tuning on Real Train + Replay Mix (Domain Adaptation)")
        print("=" * 65)

        # Load best weights from Stage 1 to initialize Stage 2
        if output_weights.exists():
            print(f"[*] Initializing Stage 2 with best checkpoint from {output_weights}")
            model.load_state_dict(torch.load(str(output_weights), map_location=device))
            init_cer, init_em = evaluate_dev_cer(model, dev_loader, device)
            best_dev_cer = min(best_dev_cer, init_cer)
            best_exact_match = max(best_exact_match, init_em)
            print(
                f"[*] Baseline Dev CER from checkpoint: {init_cer * 100:.2f}% "
                f"(EM: {init_em * 100:.2f}%)"
            )

        # Oversample real train with controlled replication factor (default 5x)
        # In each epoch, synth_replay samples are freshly sampled from synthetic set
        # to prevent BiLSTM language memorization
        replicated_real = real_train_samples * real_replicate

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr_stage2, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=stage2_epochs, eta_min=1e-6
        )

        for ep in range(1, stage2_epochs + 1):
            global_epoch += 1
            model.train()
            running_loss = 0.0
            total_batches = 0

            # Freshly sample replay and re-shuffle per epoch
            replay_count = min(len(synth_samples), synth_replay)
            synth_replay_samples = (
                random.sample(synth_samples, replay_count) if synth_samples else []
            )
            stage2_samples = replicated_real + synth_replay_samples
            random.shuffle(stage2_samples)

            stage2_dataset = PlateBandDataset(stage2_samples, augment=True)
            stage2_loader = DataLoader(
                stage2_dataset,
                batch_size=batch_size,
                shuffle=True,
                collate_fn=collate_crnn_batch,
                drop_last=False,
            )

            pbar = tqdm(stage2_loader, desc=f"Stage 2 Epoch {ep}/{stage2_epochs}")
            for batch in pbar:
                images = batch["images"].to(device)
                targets = batch["targets"].to(device)
                input_lengths = batch["input_lengths"].to(device)
                target_lengths = batch["target_lengths"].to(device)

                optimizer.zero_grad()
                log_probs = model(images)

                loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)
                if not torch.isnan(loss) and not torch.isinf(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                    optimizer.step()
                    running_loss += float(loss.item())
                    total_batches += 1
                    pbar.set_postfix({"loss": f"{loss.item():.4f}"})

            scheduler.step()
            avg_train_loss = running_loss / max(total_batches, 1)

            # Evaluate dev set
            dev_cer, dev_em = evaluate_dev_cer(model, dev_loader, device)
            print(
                f"[*] S2 Epoch {ep:02d} | Train Loss: {avg_train_loss:.4f} | "
                f"Dev CER: {dev_cer * 100:.2f}% | Dev EM: {dev_em * 100:.2f}%"
            )

            mlflow.log_metrics(
                {
                    "train_loss": avg_train_loss,
                    "dev_cer": dev_cer,
                    "dev_exact_match": dev_em,
                    "lr": scheduler.get_last_lr()[0],
                },
                step=global_epoch,
            )

            if dev_cer <= best_dev_cer:
                best_dev_cer = dev_cer
                best_exact_match = dev_em
                torch.save(model.state_dict(), str(output_weights))
                print(
                    f"    [+] New Best Checkpoint saved to {output_weights} "
                    f"(Dev CER: {dev_cer * 100:.2f}%)"
                )

        # Export ONNX if requested
        if export_onnx and output_weights.exists():
            try:
                from scripts.export_models import export_crnn_to_onnx

                onnx_out = output_weights.with_suffix(".onnx")
                print(f"[*] Exporting ONNX model to {onnx_out}...")
                export_crnn_to_onnx(output_weights, onnx_out, opset=17, dynamic=True, half=False)
                print(f"[+] Successfully exported {onnx_out}")
            except Exception as e:
                print(f"[!] Warning: ONNX export skipped or failed: {e}")

        # Log final artifacts and params
        weights_sha = compute_file_sha256(output_weights)
        mlflow.log_params({"weights_sha256": weights_sha})
        mlflow.log_metrics(
            {"best_dev_cer": best_dev_cer, "best_dev_exact_match": best_exact_match}
        )

    summary: dict[str, Any] = {
        "best_dev_cer": best_dev_cer,
        "best_dev_exact_match": best_exact_match,
        "weights_path": str(output_weights),
        "weights_sha256": weights_sha,
        "total_epochs": global_epoch,
    }
    print("\n" + "=" * 65)
    print("[*] CRNN TRAINING FINISHED")
    print(f"    Best Dev CER: {best_dev_cer * 100:.2f}%")
    print(f"    Best Dev Exact Match: {best_exact_match * 100:.2f}%")
    print(f"    Saved Weights: {output_weights} ({weights_sha[:10]}...)")
    print("=" * 65 + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CRNN for Thai ALPR")
    parser.add_argument(
        "--synth-csv",
        type=Path,
        default=Path("data/processed/synth_plates/labels.csv"),
        help="Path to synthetic plates labels.csv",
    )
    parser.add_argument(
        "--real-csv",
        type=Path,
        default=Path("data/eval/plates.csv"),
        help="Path to real plates benchmark CSV",
    )
    parser.add_argument(
        "--output-weights",
        type=Path,
        default=Path("models/crnn_thai_v1.pt"),
        help="Path to export best CRNN weights",
    )
    parser.add_argument(
        "--init-weights",
        type=Path,
        default=None,
        help="Path to optional initial weights checkpoint to warm-start from",
    )
    parser.add_argument("--stage1-epochs", type=int, default=30, help="Stage 1 synthetic epochs")
    parser.add_argument("--stage2-epochs", type=int, default=30, help="Stage 2 fine-tune epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--lr-stage1", type=float, default=1e-3, help="Stage 1 learning rate")
    parser.add_argument("--lr-stage2", type=float, default=2e-4, help="Stage 2 learning rate")
    parser.add_argument(
        "--real-replicate",
        type=int,
        default=5,
        help="Replication factor for real plates",
    )
    parser.add_argument(
        "--synth-replay",
        type=int,
        default=2000,
        help="Number of replay synth samples per epoch",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--no-export-onnx",
        action="store_true",
        help="Disable automatic ONNX export",
    )

    args = parser.parse_args()
    train_crnn(
        synth_csv=args.synth_csv,
        real_csv=args.real_csv,
        output_weights=args.output_weights,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        batch_size=args.batch_size,
        lr_stage1=args.lr_stage1,
        lr_stage2=args.lr_stage2,
        seed=args.seed,
        init_weights=args.init_weights,
        real_replicate=args.real_replicate,
        synth_replay=args.synth_replay,
        export_onnx=not args.no_export_onnx,
    )


if __name__ == "__main__":
    main()
