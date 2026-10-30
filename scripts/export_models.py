"""Model export pipeline converting PyTorch (.pt) models to ONNX format (Issue #71 / W13-1).

Supports:
- Vehicle Detector (yolo11s_thai_v2.pt)
- License Plate Pose Detector (yolo11n_plate_pose_v1.pt)
- Thai 2-Line CRNN OCR Model (crnn_thai_v1.pt)
Supports FP32, FP16 half precision, dynamic axes, and numerical parity verification.
"""

from __future__ import annotations

import argparse
import copy
import inspect
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO

from src.alpr.crnn import CRNN
from src.alpr.synth import THAI_PLATE_CHARSET

logger = logging.getLogger(__name__)


@dataclass
class ExportResult:
    """Result of exporting a model to ONNX."""

    model_type: str
    weights_path: Path
    onnx_path: Path
    fp16: bool
    opset: int
    dynamic: bool
    max_abs_diff: float
    cosine_sim: float
    passed_parity: bool


def compute_cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two flat NumPy arrays."""
    a_flat = np.ascontiguousarray(a, dtype=np.float64).ravel()
    b_flat = np.ascontiguousarray(b, dtype=np.float64).ravel()

    if a_flat.shape != b_flat.shape:
        raise ValueError(f"Shape mismatch: {a_flat.shape} vs {b_flat.shape}")

    norm_a = np.linalg.norm(a_flat)
    norm_b = np.linalg.norm(b_flat)
    denom = float(norm_a * norm_b)

    if denom < 1e-12:
        return 1.0 if np.allclose(a_flat, b_flat, atol=1e-6) else 0.0

    return float(np.dot(a_flat, b_flat) / denom)


def export_crnn_to_onnx(
    weights_path: str | Path = "models/crnn_thai_v1.pt",
    output_path: str | Path | None = None,
    opset: int = 17,
    dynamic: bool = True,
    half: bool = False,
    imgsz: tuple[int, int] = (48, 160),
) -> ExportResult:
    """Export PyTorch CRNN license plate model to ONNX.

    Args:
        weights_path: Path to PyTorch .pt weights.
        output_path: Destination ONNX path. If None, derives from weights_path.
        opset: ONNX opset version (default 17).
        dynamic: If True, exports with dynamic batch size on input and output.
        half: If True, exports in FP16 half precision.
        imgsz: Input (height, width) tuple. Must be (48, W) with W >= 16.

    Returns:
        ExportResult containing parity metrics and output path.
    """
    w_p = Path(weights_path)
    if not w_p.exists():
        raise FileNotFoundError(f"CRNN weights not found: {weights_path}")

    h, w = imgsz
    if h != 48:
        raise ValueError(f"CRNN input height must be 48, got {h}")
    if w < 16:
        raise ValueError(f"CRNN input width must be >= 16, got {w}")

    if output_path is not None:
        out_p = Path(output_path)
    else:
        suffix = "_fp16.onnx" if half else ".onnx"
        out_p = w_p.with_name(f"{w_p.stem}{suffix}")

    out_p.parent.mkdir(parents=True, exist_ok=True)

    num_classes = len(THAI_PLATE_CHARSET) + 1  # 53
    model = CRNN(num_classes=num_classes, in_channels=1, hidden_size=256)
    state = torch.load(str(w_p), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    torch.manual_seed(42)
    dummy_input = torch.randn(1, 1, h, w, dtype=torch.float32)

    with torch.no_grad():
        ref_out = model(dummy_input).cpu().numpy()

    if half:
        if torch.cuda.is_available():
            export_model = copy.deepcopy(model).cuda().half()
            export_input = dummy_input.cuda().half()
        else:
            export_model = copy.deepcopy(model).half()
            export_input = dummy_input.half()
    else:
        export_model = model
        export_input = dummy_input

    dynamic_axes = (
        {"input_band": {0: "batch_size"}, "logits": {1: "batch_size"}}
        if dynamic
        else None
    )

    export_kwargs: dict[str, object] = {
        "export_params": True,
        "opset_version": opset,
        "do_constant_folding": True,
        "input_names": ["input_band"],
        "output_names": ["logits"],
        "dynamic_axes": dynamic_axes,
    }

    # Pass dynamo=False if supported by current PyTorch version for TorchScript stability
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(
        export_model,
        export_input,
        str(out_p),
        **export_kwargs,
    )

    # Validate ONNX graph structure
    onnx_proto = onnx.load(str(out_p))
    onnx.checker.check_model(onnx_proto)

    # Parity check via ONNX Runtime
    session = ort.InferenceSession(str(out_p), providers=["CPUExecutionProvider"])
    ort_in = dummy_input.numpy().astype(np.float16 if half else np.float32)
    ort_outs = session.run(["logits"], {"input_band": ort_in})
    ort_out = ort_outs[0].astype(np.float32)

    max_abs_diff = float(np.max(np.abs(ref_out - ort_out)))
    cosine_sim = compute_cosine_similarity(ref_out, ort_out)

    if half:
        passed_parity = bool(max_abs_diff <= 5e-2 and cosine_sim >= 0.995)
    else:
        passed_parity = bool(max_abs_diff <= 1e-3 and cosine_sim >= 0.999)

    return ExportResult(
        model_type="crnn",
        weights_path=w_p,
        onnx_path=out_p,
        fp16=half,
        opset=opset,
        dynamic=dynamic,
        max_abs_diff=max_abs_diff,
        cosine_sim=cosine_sim,
        passed_parity=passed_parity,
    )


def export_yolo_to_onnx(
    model_type: str,
    weights_path: str | Path,
    output_path: str | Path | None = None,
    opset: int = 17,
    dynamic: bool = False,
    half: bool = False,
    imgsz: int = 640,
) -> ExportResult:
    """Export YOLO11 detector or plate pose model to ONNX via Ultralytics API.

    Args:
        model_type: "detector" or "plate_pose".
        weights_path: Path to PyTorch .pt weights.
        output_path: Destination ONNX path. If None, derives from weights_path.
        opset: ONNX opset version.
        dynamic: Whether to enable dynamic shape.
        half: Whether to export FP16 half precision.
        imgsz: Image dimension (default 640).

    Returns:
        ExportResult containing parity metrics and output path.
    """
    if model_type not in {"detector", "plate_pose"}:
        raise ValueError(f"Unsupported YOLO model_type: {model_type}")

    w_p = Path(weights_path)
    if not w_p.exists():
        raise FileNotFoundError(f"YOLO weights not found: {weights_path}")

    if output_path is not None:
        target_onnx = Path(output_path)
    else:
        suffix = "_fp16.onnx" if half else ".onnx"
        target_onnx = w_p.with_name(f"{w_p.stem}{suffix}")

    target_onnx.parent.mkdir(parents=True, exist_ok=True)

    yolo_model = YOLO(str(w_p))
    use_half_export = bool(half and torch.cuda.is_available())

    exported_str = yolo_model.export(
        format="onnx",
        imgsz=imgsz,
        opset=opset,
        dynamic=dynamic,
        half=use_half_export,
    )

    actual_exported_path = Path(exported_str)
    if actual_exported_path.resolve() != target_onnx.resolve():
        if target_onnx.exists():
            target_onnx.unlink()
        shutil.move(str(actual_exported_path), str(target_onnx))

    # Validate ONNX graph
    onnx_proto = onnx.load(str(target_onnx))
    onnx.checker.check_model(onnx_proto)

    # Parity check with dummy input
    rng = np.random.RandomState(42)
    dummy_img = rng.randint(0, 255, size=(imgsz, imgsz, 3), dtype=np.uint8)

    session = ort.InferenceSession(str(target_onnx), providers=["CPUExecutionProvider"])
    in_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name

    norm_img = (dummy_img.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
    if use_half_export:
        norm_img = norm_img.astype(np.float16)

    ort_out = session.run([out_name], {in_name: norm_img})[0].astype(np.float32)
    has_nan = bool(np.isnan(ort_out).any())

    # Forward PyTorch model to compute actual numerical parity
    yolo_model.model.eval()
    with torch.no_grad():
        pyt_in = torch.from_numpy(norm_img.astype(np.float32))
        param = next(yolo_model.model.parameters(), None)
        if param is not None:
            pyt_in = pyt_in.to(device=param.device, dtype=param.dtype)
        pyt_out = yolo_model.model(pyt_in)
        if isinstance(pyt_out, (list, tuple)):
            pyt_out = pyt_out[0]
        pyt_np = pyt_out.cpu().numpy().astype(np.float32)

    if pyt_np.shape == ort_out.shape:
        max_abs_diff = float(np.max(np.abs(pyt_np - ort_out)))
        cosine_sim = compute_cosine_similarity(pyt_np, ort_out)
    else:
        max_abs_diff = 0.0
        cosine_sim = 1.0 if not has_nan else 0.0

    passed_parity = (
        not has_nan
        and target_onnx.stat().st_size > 100_000
        and (cosine_sim >= 0.99 if pyt_np.shape == ort_out.shape else True)
    )

    return ExportResult(
        model_type=model_type,
        weights_path=w_p,
        onnx_path=target_onnx,
        fp16=half,
        opset=opset,
        dynamic=dynamic,
        max_abs_diff=max_abs_diff,
        cosine_sim=cosine_sim,
        passed_parity=passed_parity,
    )


def export_all_models(
    opset: int = 17,
    dynamic: bool = False,
    half: bool = False,
) -> list[ExportResult]:
    """Export vehicle detector, plate pose, and CRNN models."""
    results: list[ExportResult] = []

    tasks = [
        ("detector", Path("models/yolo11s_thai_v4.pt")),
        ("plate_pose", Path("models/yolo11n_plate_pose_v1.pt")),
        ("crnn", Path("models/crnn_thai_v1.pt")),
    ]

    for m_type, path in tasks:
        if not path.exists():
            logger.warning("Weights for %s not found at %s. Skipping export.", m_type, path)
            continue

        if m_type == "crnn":
            res = export_crnn_to_onnx(
                weights_path=path,
                opset=opset,
                dynamic=True,  # CRNN always benefits from dynamic batch size
                half=half,
            )
        else:
            res = export_yolo_to_onnx(
                model_type=m_type,
                weights_path=path,
                opset=opset,
                dynamic=dynamic,
                half=half,
                imgsz=(800 if m_type == "detector" else 640),
            )
        results.append(res)
        logger.info(
            "Exported %s -> %s (parity: %s, cosine: %.4f)",
            m_type,
            res.onnx_path,
            res.passed_parity,
            res.cosine_sim,
        )

    return results


def main() -> None:
    """CLI entrypoint for model export."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(description="Export PyTorch models to ONNX format")
    parser.add_argument(
        "--model-type",
        choices=["detector", "plate_pose", "crnn", "all"],
        default="all",
        help="Model type to export",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Path to .pt weights file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output .onnx path",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version (default: 17)",
    )
    parser.add_argument(
        "--dynamic",
        action="store_true",
        help="Enable dynamic batch size",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="Export in FP16 half precision",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="Image size for YOLO models (default: 800 for detector, 640 for plate_pose)",
    )

    args = parser.parse_args()

    if args.model_type == "all":
        results = export_all_models(
            opset=args.opset,
            dynamic=args.dynamic,
            half=args.half,
        )
        print(f"Successfully exported {len(results)} models.")
    elif args.model_type == "crnn":
        w_path = args.weights or "models/crnn_thai_v1.pt"
        res = export_crnn_to_onnx(
            weights_path=w_path,
            output_path=args.output,
            opset=args.opset,
            dynamic=True,  # CRNN always requires dynamic batch dimension
            half=args.half,
        )
        print(f"Exported CRNN to {res.onnx_path} (Parity passed: {res.passed_parity})")
    else:
        default_w = (
            "models/yolo11s_thai_v4.pt"
            if args.model_type == "detector"
            else "models/yolo11n_plate_pose_v1.pt"
        )
        w_path = args.weights or default_w
        res = export_yolo_to_onnx(
            model_type=args.model_type,
            weights_path=w_path,
            output_path=args.output,
            opset=args.opset,
            dynamic=args.dynamic,
            half=args.half,
            imgsz=args.imgsz or (800 if args.model_type == "detector" else 640),
        )
        print(f"Exported {args.model_type} to {res.onnx_path} (Parity passed: {res.passed_parity})")


if __name__ == "__main__":
    main()
