"""Benchmark script for Track-level ALPR Consensus Voting & Format Validator.

Phase 3 / Week 11 Core Benchmark (Issue #61 / W11-4 & Issue #62 / W11-5).
Evaluates 3 Modes for both Custom CRNN and EasyOCR Baseline:
1. All-Frames (Frame-level OCR evaluation)
2. Single-Frame Sharpest (Best Laplacian sharpness frame per track without voting)
3. Track-level Voting (2-Step Hybrid Voting + Thai Plate Format Validator)
Computes Plate CER, Plate Exact Match, Province Accuracy, Full Exact Match, and Latency.
Exports structured report JSON and tracks metrics to MLflow (ThaiTraffic-ALPR).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from pathlib import Path
from typing import Any

import cv2
import mlflow
import numpy as np
import torch
from tqdm import tqdm

from src.alpr.crnn import CRNN, preprocess_plate_band
from src.alpr.ctc import ctc_greedy_decode_with_conf
from src.alpr.plate_format import normalize_plate_text
from src.alpr.province import match_thai_province
from src.alpr.synth import THAI_PLATE_CHARSET
from src.alpr.vote import FramePlateObservation, TrackPlateVoter
from src.evaluation.ocr_eval import evaluate_ocr_predictions


def read_image_safe(path: Path | str) -> np.ndarray | None:
    """Safely read image file on disk, robust against Windows Unicode path issues."""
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


def parse_frame_number(crop_id: str) -> int:
    """Extract integer frame number from crop_id (e.g. dev_f0220_c01... -> 220)."""
    m = re.search(r"f(\d{4})", crop_id)
    return int(m.group(1)) if m else 0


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


def group_records_into_tracks(
    records: list[dict[str, str]],
    split: str = "dev",
    max_frame_gap: int = 15,
) -> list[tuple[str, list[dict[str, str]]]]:
    """Group plate crop records into persistent vehicle tracks for evaluation.

    Sorts records chronologically and groups by vehicle identity while splitting tracks
    when consecutive frame gap exceeds max_frame_gap.
    """
    sorted_records = sorted(
        records, key=lambda r: (parse_frame_number(r["crop_id"]), r["crop_id"])
    )

    active_tracks: dict[str, list[dict[str, str]]] = {}
    completed_tracks: list[list[dict[str, str]]] = []

    for r in sorted_records:
        plate_key = r["plate_number"]
        curr_f = parse_frame_number(r["crop_id"])

        if plate_key in active_tracks:
            last_f = parse_frame_number(active_tracks[plate_key][-1]["crop_id"])
            if curr_f - last_f <= max_frame_gap:
                active_tracks[plate_key].append(r)
                continue
            completed_tracks.append(active_tracks.pop(plate_key))

        active_tracks[plate_key] = [r]

    completed_tracks.extend(active_tracks.values())
    completed_tracks.sort(key=lambda trk: parse_frame_number(trk[0]["crop_id"]))

    return [
        (f"{split}_track_{idx:03d}", trk)
        for idx, trk in enumerate(completed_tracks, start=1)
    ]


def run_crnn_inference_on_track(
    track_records: list[dict[str, str]],
    model: CRNN,
    dev: torch.device,
    province_reader: Any | None = None,
) -> list[dict[str, Any]]:
    """Run CRNN + CTC and province matcher inference on all frames of a track."""
    frame_preds: list[dict[str, Any]] = []

    for rec in track_records:
        top_p = Path(rec["top_band_path"])
        bot_p = Path(rec["bottom_band_path"])
        sh = float(rec["sharpness"])

        top_img = read_image_safe(top_p)
        bot_img = read_image_safe(bot_p)

        if top_img is None or bot_img is None:
            print(f"[!] Warning: Skipping unreadable/missing crop: {rec['crop_id']}")
            frame_preds.append(
                {
                    "crop_id": rec["crop_id"],
                    "pred_plate": "",
                    "ocr_conf": 0.0,
                    "sharpness": sh,
                    "pred_prov": "",
                    "prov_conf": 0.0,
                }
            )
            continue

        # Top band CRNN forward
        top_tensor = preprocess_plate_band(top_img).to(dev)
        with torch.no_grad():
            log_probs = model(top_tensor)
        dec_list = ctc_greedy_decode_with_conf(log_probs, charset=THAI_PLATE_CHARSET)
        pred_plate, ocr_conf = dec_list[0] if dec_list else ("", 0.0)

        # Bottom band province extraction
        if province_reader is not None:
            bot_res = province_reader.readtext(bot_img, detail=0)
            raw_bot = " ".join(bot_res) if bot_res else ""
            matched_prov, prov_conf = match_thai_province(raw_bot)
        else:
            matched_prov, prov_conf = match_thai_province("")

        frame_preds.append(
            {
                "crop_id": rec["crop_id"],
                "pred_plate": pred_plate,
                "ocr_conf": float(ocr_conf),
                "sharpness": sh,
                "pred_prov": matched_prov,
                "prov_conf": float(prov_conf),
            }
        )

    return frame_preds


def run_easyocr_inference_on_track(
    track_records: list[dict[str, str]],
    reader: Any,
) -> list[dict[str, Any]]:
    """Run EasyOCR inference on all frames of a track."""
    frame_preds: list[dict[str, Any]] = []

    for rec in track_records:
        top_p = Path(rec["top_band_path"])
        bot_p = Path(rec["bottom_band_path"])
        sh = float(rec["sharpness"])

        top_img = read_image_safe(top_p)
        bot_img = read_image_safe(bot_p)

        if top_img is None or bot_img is None:
            print(f"[!] Warning: Skipping unreadable/missing crop: {rec['crop_id']}")
            frame_preds.append(
                {
                    "crop_id": rec["crop_id"],
                    "pred_plate": "",
                    "ocr_conf": 0.0,
                    "sharpness": sh,
                    "pred_prov": "",
                    "prov_conf": 0.0,
                }
            )
            continue

        # Top band EasyOCR
        res_top = reader.readtext(top_img, detail=1, allowlist=THAI_PLATE_CHARSET)
        if res_top:
            pred_plate = "".join(item[1] for item in res_top)
            ocr_conf = float(np.mean([item[2] for item in res_top]))
        else:
            pred_plate = ""
            ocr_conf = 0.0

        # Bottom band EasyOCR
        res_bot = reader.readtext(bot_img, detail=0)
        raw_bot = " ".join(res_bot) if res_bot else ""
        matched_prov, prov_conf = match_thai_province(raw_bot)

        frame_preds.append(
            {
                "crop_id": rec["crop_id"],
                "pred_plate": normalize_plate_text(pred_plate),
                "ocr_conf": ocr_conf,
                "sharpness": sh,
                "pred_prov": matched_prov,
                "prov_conf": prov_conf,
            }
        )

    return frame_preds


def evaluate_engine_all_modes(
    tracks: list[tuple[str, list[dict[str, str]]]],
    records: list[dict[str, str]],
    engine_name: str,
    crnn_model: CRNN | None = None,
    crnn_dev: torch.device | None = None,
    easyocr_reader: Any | None = None,
) -> dict[str, Any]:
    """Evaluate OCR engine across All-Frames, Single-Frame Sharpest, and Track-level Voting."""
    # 1. Compute frame predictions for all tracks
    all_frame_preds: list[tuple[str, str]] = []
    all_frame_targets: list[tuple[str, str]] = []

    sf_preds: list[tuple[str, str]] = []
    sf_targets: list[tuple[str, str]] = []

    voting_preds: list[tuple[str, str]] = []
    voting_targets: list[tuple[str, str]] = []

    per_track_details: list[dict[str, Any]] = []
    start_time = time.perf_counter()

    for track_id, track_recs in tqdm(tracks, desc=f"Evaluating {engine_name}"):
        gt_plate = track_recs[0]["plate_number"]
        gt_prov = track_recs[0]["province"]

        if engine_name in ("crnn", "hybrid") and crnn_model is not None and crnn_dev is not None:
            f_preds = run_crnn_inference_on_track(track_recs, crnn_model, crnn_dev, easyocr_reader)
        elif engine_name == "easyocr" and easyocr_reader is not None:
            f_preds = run_easyocr_inference_on_track(track_recs, easyocr_reader)
        else:
            raise ValueError(f"Invalid engine setup for {engine_name}")

        # --- Mode 1: All Frames ---
        for rec, fp in zip(track_recs, f_preds, strict=False):
            all_frame_preds.append((normalize_plate_text(fp["pred_plate"]), fp["pred_prov"]))
            all_frame_targets.append((rec["plate_number"], rec["province"]))

        # --- Mode 2: Single-Frame Sharpest ---
        best_sh_idx = int(np.argmax([fp["sharpness"] for fp in f_preds]))
        best_sh_fp = f_preds[best_sh_idx]
        sf_preds.append((normalize_plate_text(best_sh_fp["pred_plate"]), best_sh_fp["pred_prov"]))
        sf_targets.append((gt_plate, gt_prov))

        # --- Mode 3: Track-level Weighted Voting ---
        voter = TrackPlateVoter(sharpness_ref=500.0)
        for fp in f_preds:
            voter.add_observation(
                track_id=track_id,
                obs=FramePlateObservation(
                    plate_text=fp["pred_plate"],
                    ocr_conf=fp["ocr_conf"],
                    sharpness=fp["sharpness"],
                    province=fp["pred_prov"],
                    province_conf=fp["prov_conf"],
                ),
            )
        vote_res = voter.get_result(track_id)
        assert vote_res is not None

        v_plate = vote_res.plate_number
        v_prov = vote_res.province

        # Hybrid smart fallback:
        # If vote_res is ambiguous (confidence < 0.60 or invalid format),
        # query EasyOCR on the single sharpest frame of this track
        triggered_fallback = False
        if engine_name == "hybrid" and easyocr_reader is not None:
            if not vote_res.is_valid_format or vote_res.confidence < 0.60:
                best_top = read_image_safe(track_recs[best_sh_idx]["top_band_path"])
                if best_top is not None:
                    e_res = easyocr_reader.readtext(best_top, detail=0)
                    if e_res:
                        e_text = normalize_plate_text("".join(e_res))
                        if len(e_text) >= 4:
                            v_plate = e_text
                            triggered_fallback = True

        voting_preds.append((v_plate, v_prov))
        voting_targets.append((gt_plate, gt_prov))

        # Check match status for review logging
        # (needs_review is pure confidence & grammar, no GT leakage)
        p_match = normalize_plate_text(v_plate) == normalize_plate_text(gt_plate)
        pr_match = v_prov == gt_prov
        f_match = p_match and pr_match
        needs_review = bool(
            vote_res.confidence < 0.60 or not vote_res.is_valid_format
        )

        per_track_details.append(
            {
                "track_id": track_id,
                "num_frames": len(track_recs),
                "gt_plate": gt_plate,
                "voted_plate": v_plate,
                "display_plate": vote_res.display_text,
                "plate_match": p_match,
                "gt_province": gt_prov,
                "voted_province": v_prov,
                "province_match": pr_match,
                "full_match": f_match,
                "confidence": vote_res.confidence,
                "max_sharpness": round(float(np.max([fp["sharpness"] for fp in f_preds])), 1),
                "is_valid_format": vote_res.is_valid_format,
                "needs_review": needs_review,
                "triggered_fallback": triggered_fallback,
            }
        )

    elapsed = time.perf_counter() - start_time
    latency_ms_per_track = round((elapsed / max(len(tracks), 1)) * 1000.0, 2)

    rep_all = evaluate_ocr_predictions(all_frame_preds, all_frame_targets)
    rep_sf = evaluate_ocr_predictions(sf_preds, sf_targets)
    rep_vote = evaluate_ocr_predictions(voting_preds, voting_targets)

    return {
        "latency_ms_per_track": latency_ms_per_track,
        "all_frames": {
            "num_samples": rep_all.total_samples,
            "plate_cer": rep_all.plate_cer,
            "plate_exact_match": rep_all.plate_exact_match,
            "province_accuracy": rep_all.province_accuracy,
            "full_plate_exact_match": rep_all.full_plate_exact_match,
        },
        "single_frame_sharpest": {
            "num_tracks": rep_sf.total_samples,
            "plate_cer": rep_sf.plate_cer,
            "plate_exact_match": rep_sf.plate_exact_match,
            "province_accuracy": rep_sf.province_accuracy,
            "full_plate_exact_match": rep_sf.full_plate_exact_match,
        },
        "track_voting": {
            "num_tracks": rep_vote.total_samples,
            "plate_cer": rep_vote.plate_cer,
            "plate_exact_match": rep_vote.plate_exact_match,
            "province_accuracy": rep_vote.province_accuracy,
            "full_plate_exact_match": rep_vote.full_plate_exact_match,
        },
        "per_track_details": per_track_details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Track-level ALPR Consensus Voting")
    parser.add_argument(
        "--eval-csv",
        type=Path,
        default=Path("data/eval/plates.csv"),
        help="Path to evaluation plates.csv",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("models/crnn_thai_v1.pt"),
        help="Path to CRNN PyTorch weights file",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="dev",
        choices=["dev", "test"],
        help="Dataset split to evaluate",
    )
    parser.add_argument(
        "--max-frame-gap",
        type=int,
        default=15,
        help="Maximum allowed frame gap between consecutive detections of the same vehicle track",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("docs/experiments/EXP-008-voting-dev.json"),
        help="Destination path for evaluation summary JSON",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Compute device (cuda or cpu)",
    )
    args = parser.parse_args()

    records = load_eval_records(args.eval_csv, split=args.split)
    tracks = group_records_into_tracks(
        records, split=args.split, max_frame_gap=args.max_frame_gap
    )
    print(
        f"[*] Loaded {len(records)} samples across {len(tracks)} "
        f"vehicle tracks for {args.split} split."
    )

    use_cuda = args.device == "cuda" and torch.cuda.is_available()
    dev = torch.device("cuda" if use_cuda else "cpu")

    # 1. Setup Custom CRNN model
    crnn_model: CRNN | None = None
    if args.weights.exists():
        num_classes = len(THAI_PLATE_CHARSET) + 1  # 53
        crnn_model = CRNN(num_classes=num_classes, in_channels=1, hidden_size=256).to(dev)
        state_dict = torch.load(str(args.weights), map_location=dev)
        crnn_model.load_state_dict(state_dict)
        crnn_model.eval()

    # 2. Setup EasyOCR reader
    try:
        import easyocr

        easyocr_reader = easyocr.Reader(["th", "en"], gpu=use_cuda, verbose=False)
    except Exception as e:
        print(f"[!] Warning: EasyOCR reader initialization failed: {e}")
        easyocr_reader = None

    # Run Evaluations
    models_results: dict[str, Any] = {}

    # EasyOCR Benchmark
    if easyocr_reader is not None:
        print("\n[*] Evaluating EasyOCR Baseline across modes...")
        easyocr_res = evaluate_engine_all_modes(
            tracks=tracks,
            records=records,
            engine_name="easyocr",
            easyocr_reader=easyocr_reader,
        )
        models_results["easyocr"] = easyocr_res

    # Custom CRNN Benchmark
    if crnn_model is not None:
        print("\n[*] Evaluating Custom CRNN across modes...")
        crnn_res = evaluate_engine_all_modes(
            tracks=tracks,
            records=records,
            engine_name="crnn",
            crnn_model=crnn_model,
            crnn_dev=dev,
            easyocr_reader=easyocr_reader,
        )
        models_results["crnn"] = crnn_res

    # Hybrid Benchmark (CRNN per-frame + EasyOCR Smart Fallback on ambiguous tracks)
    if crnn_model is not None and easyocr_reader is not None:
        print("\n[*] Evaluating Hybrid (CRNN + EasyOCR Smart Fallback) across modes...")
        hybrid_res = evaluate_engine_all_modes(
            tracks=tracks,
            records=records,
            engine_name="hybrid",
            crnn_model=crnn_model,
            crnn_dev=dev,
            easyocr_reader=easyocr_reader,
        )
        models_results["hybrid"] = hybrid_res

    summary: dict[str, Any] = {
        "split": args.split,
        "num_samples": len(records),
        "num_tracks": len(tracks),
        "device": str(dev),
        "models": models_results,
    }

    # Print Comparison Table
    print("\n" + "=" * 88)
    print(f"[*] THAI ALPR TRACK-LEVEL CONSENSUS VOTING BENCHMARK ({args.split.upper()} SPLIT)")
    print("=" * 88)
    header = (
        f"{'Model & Evaluation Mode':<40} | {'Plate CER':<10} | {'Exact Match':<12} | "
        f"{'Province Acc':<12} | {'Full Match':<10}"
    )
    print(header)
    print("-" * 88)

    for m_key, m_val in models_results.items():
        if m_key == "easyocr":
            m_name = "EasyOCR Baseline"
        elif m_key == "crnn":
            m_name = "Custom CRNN"
        else:
            m_name = "Hybrid (CRNN + Smart Fallback)"

        for mode_key, mode_title in [
            ("all_frames", "1. All-Frames (Frame-level)"),
            ("single_frame_sharpest", "2. Single-Frame (Best Sharpness)"),
            ("track_voting", "3. Track-level Weighted Voting"),
        ]:
            stats = m_val[mode_key]
            row_label = f"{m_name} - {mode_title}"
            print(
                f"{row_label:<40} | "
                f"{stats['plate_cer']:<10.4f} | "
                f"{stats['plate_exact_match'] * 100:<11.2f}% | "
                f"{stats['province_accuracy'] * 100:<11.2f}% | "
                f"{stats['full_plate_exact_match'] * 100:<9.2f}%"
            )
        print("-" * 88)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n[+] Saved benchmark JSON to: {args.output_json}")

    # Track to MLflow
    try:
        mlflow.set_experiment("ThaiTraffic-ALPR")
        with mlflow.start_run(run_name=f"eval-voting-{args.split}"):
            mlflow.log_param("split", args.split)
            mlflow.log_param("num_tracks", len(tracks))
            for m_key, m_val in models_results.items():
                tv = m_val["track_voting"]
                mlflow.log_metric(f"{m_key}_track_cer", tv["plate_cer"])
                mlflow.log_metric(f"{m_key}_track_exact_match", tv["plate_exact_match"])
                mlflow.log_metric(f"{m_key}_track_province_acc", tv["province_accuracy"])
                mlflow.log_metric(f"{m_key}_track_full_match", tv["full_plate_exact_match"])
            mlflow.log_artifact(str(args.output_json))
        print(f"[+] Logged evaluation metrics to MLflow run: eval-voting-{args.split}")
    except Exception as e:
        print(f"[!] Warning: MLflow logging failed: {e}")


if __name__ == "__main__":
    main()
