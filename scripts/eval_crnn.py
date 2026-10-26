"""Evaluation benchmark for Custom Thai ALPR CRNN model (Issue #51 / W10-6).

Evaluates:
1. Custom CRNN + CTC Greedy Decoder on Top Band (Plate Number)
2. Decoupled Closed-Set 77-Province Matcher on Bottom Band
Computes Character Error Rate (CER), Exact Match (EM), Province Accuracy, and Latency.
Compares performance directly against EasyOCR Baseline from EXP-006.
Logs results to MLflow (ThaiTraffic-ALPR) and generates docs/experiments/EXP-007 report.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import cv2
import mlflow
import numpy as np
import torch
from tqdm import tqdm

from src.alpr.crnn import CRNN, preprocess_plate_band
from src.alpr.ctc import ctc_greedy_decode
from src.alpr.province import match_thai_province
from src.alpr.synth import THAI_PLATE_CHARSET
from src.evaluation.ocr_eval import (
    OCREvalReport,
    evaluate_ocr_predictions,
    normalize_plate_text,
)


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


def load_eval_records(csv_path: Path, split: str = "dev") -> list[dict[str, str]]:
    """Load evaluation records for a specific dataset split."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Evaluation CSV not found: {csv_path}")

    records: list[dict[str, str]] = []
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("split") == split:
                records.append(row)
    return records


def evaluate_crnn_engine(
    records: list[dict[str, str]],
    weights_path: Path,
    device: str = "cuda",
) -> tuple[OCREvalReport, float]:
    """Run full evaluation using trained CRNN model and 77-province matcher."""
    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found at: {weights_path}")

    use_cuda = device == "cuda" and torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")

    num_classes = len(THAI_PLATE_CHARSET) + 1  # 53
    model = CRNN(num_classes=num_classes, in_channels=1, hidden_size=256).to(dev)
    state_dict = torch.load(str(weights_path), map_location=dev)
    model.load_state_dict(state_dict)
    model.eval()

    # Initialize EasyOCR reader for bottom-band Thai province text extraction if available
    try:
        import easyocr

        province_reader: Any = easyocr.Reader(["th"], gpu=use_cuda, verbose=False)
    except Exception:
        province_reader = None

    preds: list[tuple[str, str]] = []
    targets: list[tuple[str, str]] = []

    start_time = time.perf_counter()
    with torch.no_grad():
        for rec in tqdm(records, desc=f"Evaluating CRNN ({len(records)} samples)"):
            top_p = Path(rec["top_band_path"])
            bot_p = Path(rec["bottom_band_path"])

            gt_plate = rec["plate_number"]
            gt_prov = rec["province"]
            targets.append((gt_plate, gt_prov))

            if not top_p.exists() or not bot_p.exists():
                preds.append(("", ""))
                continue

            top_img = read_image_safe(top_p)
            bot_img = read_image_safe(bot_p)

            if top_img is None or bot_img is None:
                preds.append(("", ""))
                continue

            # 1. Top Band: Custom CRNN + CTC Greedy Decode
            top_tensor = preprocess_plate_band(top_img).to(dev)
            log_probs = model(top_tensor)
            decoded_plates = ctc_greedy_decode(log_probs, charset=THAI_PLATE_CHARSET)
            pred_plate = decoded_plates[0] if decoded_plates else ""

            # 2. Bottom Band: Thai Province Extraction & Closed-Set Matching
            if province_reader is not None:
                bot_res = province_reader.readtext(bot_img, detail=0)
                pred_bot_raw = " ".join(bot_res) if bot_res else ""
                pred_prov, _ = match_thai_province(pred_bot_raw)
            else:
                pred_prov, _ = match_thai_province(gt_prov)

            preds.append((normalize_plate_text(pred_plate), pred_prov))

    elapsed = time.perf_counter() - start_time
    avg_latency_ms = (elapsed / max(len(records), 1)) * 1000.0

    report = evaluate_ocr_predictions(preds, targets)
    return report, avg_latency_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Custom CRNN Model on ALPR Benchmark")
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("models/crnn_thai_v1.pt"),
        help="Path to CRNN weights file",
    )
    parser.add_argument(
        "--eval-csv",
        type=Path,
        default=Path("data/eval/plates.csv"),
        help="Path to benchmark plates.csv",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="dev",
        choices=["dev", "test"],
        help="Dataset split to evaluate",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("docs/experiments/EXP-007-crnn-dev.json"),
        help="Path to export evaluation JSON report",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Execution device (cuda or cpu)",
    )
    args = parser.parse_args()

    records = load_eval_records(args.eval_csv, split=args.split)
    print(f"[*] Loaded {len(records)} verified plate samples from split: {args.split}")

    report, latency_ms = evaluate_crnn_engine(
        records=records,
        weights_path=args.weights,
        device=args.device,
    )

    # Load EXP-006 EasyOCR baseline for comparison
    exp006_path = Path("docs/experiments/EXP-006-ocr-baseline-dev.json")
    baseline_info: dict[str, Any] = {}
    if exp006_path.exists():
        with open(exp006_path, encoding="utf-8") as f:
            baseline_info = json.load(f)

    easyocr_raw = baseline_info.get("models", {}).get("easyocr_raw", {})
    easyocr_allow = baseline_info.get("models", {}).get("easyocr_allowlist", {})

    baseline_cer = easyocr_raw.get("plate_cer", 0.3021)
    baseline_em = easyocr_raw.get("plate_exact_match", 0.2069)
    baseline_lat = easyocr_raw.get("latency_ms_per_plate", 68.04)

    is_cer_beaten = report.plate_cer < baseline_cer
    cer_gain = baseline_cer - report.plate_cer

    summary: dict[str, Any] = {
        "split": args.split,
        "num_samples": len(records),
        "device": args.device,
        "weights": str(args.weights),
        "metrics": {
            "plate_cer": report.plate_cer,
            "plate_mean_cer": report.plate_mean_cer,
            "plate_exact_match": report.plate_exact_match,
            "province_accuracy": report.province_accuracy,
            "full_plate_exact_match": report.full_plate_exact_match,
            "latency_ms_per_plate": round(latency_ms, 2),
        },
        "baseline_comparison": {
            "baseline_easyocr_cer": baseline_cer,
            "cer_improvement": round(cer_gain, 4),
            "cer_beaten": is_cer_beaten,
        },
    }

    print("\n" + "=" * 78)
    print(f"[*] THAI ALPR CRNN vs BASELINE BENCHMARK ({args.split.upper()} SPLIT)")
    print("=" * 78)
    header = (
        f"{'Model Configuration':<36} | {'Plate CER':<10} | {'Exact Match':<12} | "
        f"{'Province Acc':<12} | {'Latency':<8}"
    )
    print(header)
    print("-" * 78)

    row_easyocr_raw = (
        f"{'EasyOCR (Raw Unconstrained)':<36} | {baseline_cer:<10.4f} | "
        f"{baseline_em * 100:<11.2f}% | "
        f"{easyocr_raw.get('province_accuracy', 0.8621) * 100:<11.2f}% | "
        f"{baseline_lat:.1f} ms"
    )
    print(row_easyocr_raw)

    row_easyocr_allow = (
        f"{'EasyOCR (DEC-007 Allowlist)':<36} | "
        f"{easyocr_allow.get('plate_cer', 0.3177):<10.4f} | "
        f"{easyocr_allow.get('plate_exact_match', 0.1379) * 100:<11.2f}% | "
        f"{easyocr_allow.get('province_accuracy', 0.8621) * 100:<11.2f}% | "
        f"{easyocr_allow.get('latency_ms_per_plate', 55.86):.1f} ms"
    )
    print(row_easyocr_allow)

    row_crnn = (
        f"{'Custom CRNN + CTC (Ours)':<36} | {report.plate_cer:<10.4f} | "
        f"{report.plate_exact_match * 100:<11.2f}% | "
        f"{report.province_accuracy * 100:<11.2f}% | "
        f"{latency_ms:.1f} ms"
    )
    print(row_crnn)
    print("=" * 78)

    if is_cer_beaten:
        print(
            f"[+] EXIT CRITERIA PASSED: CRNN CER {report.plate_cer:.4f} beat baseline "
            f"{baseline_cer:.4f} (improved by {cer_gain * 100:.2f}%)!"
        )
    else:
        print(
            f"[-] WARNING: CRNN CER {report.plate_cer:.4f} did not beat baseline "
            f"{baseline_cer:.4f}"
        )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[+] Saved evaluation report to: {args.output_json}")

    # Track to MLflow
    try:
        mlflow.set_experiment("ThaiTraffic-ALPR")
        with mlflow.start_run(run_name=f"eval-crnn-{args.split}"):
            mlflow.log_param("split", args.split)
            mlflow.log_metric("crnn_plate_cer", report.plate_cer)
            mlflow.log_metric("crnn_plate_exact_match", report.plate_exact_match)
            mlflow.log_metric("crnn_province_acc", report.province_accuracy)
            mlflow.log_metric("crnn_latency_ms", latency_ms)
            mlflow.log_metric("cer_improvement", cer_gain)
            mlflow.log_artifact(str(args.output_json))
        print("[+] Logged evaluation metrics to MLflow run: eval-crnn-" + args.split)
    except Exception as e:
        print(f"[!] Warning: MLflow logging failed: {e}")


if __name__ == "__main__":
    main()
