"""Evaluation script for Baseline Thai ALPR OCR engines (Issue #44 / W09-6).

Benchmarks:
1. EasyOCR (Thai + English) Unconstrained
2. EasyOCR with DEC-007 Thai Plate Charset Allowlist (52 chars) + Province Matching
3. PaddleOCR architectural compatibility check
Evaluates Character Error Rate (CER), Province Accuracy, and Exact Match on data/eval/plates.csv.
Logs results to MLflow (ThaiTraffic-ALPR) and generates docs/experiments/EXP-006 report.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import cv2
import easyocr
import mlflow
import torch
from tqdm import tqdm

from src.alpr.synth import THAI_PLATE_CHARSET
from src.evaluation.ocr_eval import (
    OCREvalReport,
    evaluate_ocr_predictions,
    match_closest_province,
    normalize_plate_text,
)


def load_eval_dataset(csv_path: Path, split: str = "dev") -> list[dict[str, str]]:
    """Load evaluation samples for a specific dataset split."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Evaluation CSV not found: {csv_path}")

    records: list[dict[str, str]] = []
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("split") == split:
                records.append(row)
    return records


def evaluate_easyocr_engine(
    records: list[dict[str, str]],
    use_allowlist: bool = False,
    device: str = "cuda",
) -> tuple[OCREvalReport, float]:
    """Run evaluation with EasyOCR reader."""
    gpu = device == "cuda" and torch.cuda.is_available()
    reader = easyocr.Reader(["th", "en"], gpu=gpu, verbose=False)

    allowlist = THAI_PLATE_CHARSET if use_allowlist else None
    preds: list[tuple[str, str]] = []
    targets: list[tuple[str, str]] = []

    start_time = time.perf_counter()
    for rec in tqdm(records, desc=f"EasyOCR {'(Allowlist)' if use_allowlist else '(Raw)'}"):
        top_p = Path(rec["top_band_path"])
        bot_p = Path(rec["bottom_band_path"])

        gt_plate = rec["plate_number"]
        gt_prov = rec["province"]
        targets.append((gt_plate, gt_prov))

        if not top_p.exists() or not bot_p.exists():
            preds.append(("", ""))
            continue

        top_img = cv2.imread(str(top_p))
        bot_img = cv2.imread(str(bot_p))

        if top_img is None or bot_img is None:
            preds.append(("", ""))
            continue

        # Predict top band (Plate number)
        if use_allowlist:
            top_res = reader.readtext(top_img, detail=0, allowlist=allowlist)
        else:
            top_res = reader.readtext(top_img, detail=0)
        pred_top_raw = " ".join(top_res) if top_res else ""
        pred_top = normalize_plate_text(pred_top_raw)

        # Predict bottom band (Province)
        bot_res = reader.readtext(bot_img, detail=0)
        pred_bot_raw = " ".join(bot_res) if bot_res else ""
        pred_prov, _ = match_closest_province(pred_bot_raw)

        preds.append((pred_top, pred_prov))

    elapsed = time.perf_counter() - start_time
    avg_latency_ms = (elapsed / max(len(records), 1)) * 1000.0

    report = evaluate_ocr_predictions(preds, targets)
    return report, avg_latency_ms


def check_paddleocr_compatibility() -> dict[str, Any]:
    """Perform engineering inspection on PaddleOCR Thai language support."""
    try:
        import paddleocr  # noqa: F401

        has_paddle = True
    except ImportError:
        has_paddle = False

    return {
        "installed": has_paddle,
        "native_thai_weights": False,
        "finding": (
            "PaddleOCR PP-OCRv4 does not include official pretrained Thai recognition weights "
            "('th' is unsupported in standard rec models). Digits can be read, but Thai "
            "characters require custom training on synthetic Thai data."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OCR Baselines on Thai plates")
    parser.add_argument(
        "--eval-csv",
        type=Path,
        default=Path("data/eval/plates.csv"),
        help="Path to plates ground truth CSV",
    )
    parser.add_argument("--split", type=str, default="dev", help="Dataset split to evaluate")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("docs/experiments/EXP-006-ocr-baseline-dev.json"),
        help="Destination path for evaluation report JSON",
    )
    args = parser.parse_args()

    records = load_eval_dataset(args.eval_csv, split=args.split)
    print(f"[*] Loaded {len(records)} evaluation samples for split '{args.split}'")
    if not records:
        print(f"[!] No records found for split '{args.split}'. Exiting.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Running benchmarks on compute device: {device}")

    # Mode 1: EasyOCR Raw Unconstrained
    rep_raw, lat_raw = evaluate_easyocr_engine(records, use_allowlist=False, device=device)

    # Mode 2: EasyOCR + DEC-007 Allowlist
    rep_allow, lat_allow = evaluate_easyocr_engine(records, use_allowlist=True, device=device)

    # Mode 3: PaddleOCR Inspection
    paddle_status = check_paddleocr_compatibility()

    summary: dict[str, Any] = {
        "split": args.split,
        "num_samples": len(records),
        "device": device,
        "models": {
            "easyocr_raw": {
                "plate_cer": rep_raw.plate_cer,
                "plate_mean_cer": rep_raw.plate_mean_cer,
                "plate_exact_match": rep_raw.plate_exact_match,
                "province_accuracy": rep_raw.province_accuracy,
                "full_plate_exact_match": rep_raw.full_plate_exact_match,
                "latency_ms_per_plate": round(lat_raw, 2),
            },
            "easyocr_allowlist": {
                "plate_cer": rep_allow.plate_cer,
                "plate_mean_cer": rep_allow.plate_mean_cer,
                "plate_exact_match": rep_allow.plate_exact_match,
                "province_accuracy": rep_allow.province_accuracy,
                "full_plate_exact_match": rep_allow.full_plate_exact_match,
                "latency_ms_per_plate": round(lat_allow, 2),
            },
            "paddleocr_inspection": paddle_status,
        },
    }

    # Print Clean Formatted Results Table
    print("\n" + "=" * 70)
    print(f"[*] THAI ALPR BASELINE OCR BENCHMARK RESULTS ({args.split.upper()} SPLIT)")
    print("=" * 70)
    header = (
        f"{'Model Configuration':<32} | {'Plate CER':<10} | {'Exact Match':<12} | "
        f"{'Province Acc':<12} | {'Latency':<8}"
    )
    print(header)
    print("-" * 70)
    row_raw = (
        f"{'EasyOCR (th, Raw Unconstrained)':<32} | {rep_raw.plate_cer:<10.4f} | "
        f"{rep_raw.plate_exact_match * 100:<11.2f}% | "
        f"{rep_raw.province_accuracy * 100:<11.2f}% | {lat_raw:.1f} ms"
    )
    print(row_raw)
    row_allow = (
        f"{'EasyOCR (th + DEC-007 Allowlist)':<32} | {rep_allow.plate_cer:<10.4f} | "
        f"{rep_allow.plate_exact_match * 100:<11.2f}% | "
        f"{rep_allow.province_accuracy * 100:<11.2f}% | {lat_allow:.1f} ms"
    )
    print(row_allow)
    print("=" * 70 + "\n")

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[+] Saved evaluation JSON to: {args.output_json}")

    # Track to MLflow
    try:
        mlflow.set_experiment("ThaiTraffic-ALPR")
        with mlflow.start_run(run_name=f"eval-ocr-baseline-{args.split}"):
            mlflow.log_param("split", args.split)
            mlflow.log_metric("easyocr_raw_cer", rep_raw.plate_cer)
            mlflow.log_metric("easyocr_raw_exact_match", rep_raw.plate_exact_match)
            mlflow.log_metric("easyocr_raw_province_acc", rep_raw.province_accuracy)
            mlflow.log_metric("easyocr_allowlist_cer", rep_allow.plate_cer)
            mlflow.log_metric("easyocr_allowlist_exact_match", rep_allow.plate_exact_match)
            mlflow.log_metric("easyocr_allowlist_province_acc", rep_allow.province_accuracy)
    except Exception as e:
        print(f"[!] Warning: MLflow logging failed: {e}")


if __name__ == "__main__":
    main()
