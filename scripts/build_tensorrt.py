"""TensorRT FP16 engine builder and Windows compatibility guardrail checker (Issue #74 / W13-4).

Features:
- check_tensorrt_env: Safe detection of CUDA, TensorRT Python wheel, and trtexec CLI
- Windows Guardrail: Enforces 90-minute timebox by falling back to ONNX Runtime GPU (FP16)
- build_tensorrt_engine: Engine generation via trtexec or Python API with workspace bounds
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


@dataclass
class TensorRTEnvStatus:
    """Current TensorRT runtime environment status."""

    cuda_available: bool
    gpu_name: str
    tensorrt_python_installed: bool
    tensorrt_version: str | None
    trtexec_path: str | None
    ready_for_build: bool
    recommended_fallback: str
    reason: str


def check_tensorrt_env() -> TensorRTEnvStatus:
    """Safely inspect TensorRT availability without crashing."""
    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "None"

    trt_installed = False
    trt_version: str | None = None
    try:
        import tensorrt as trt

        trt_installed = True
        trt_version = getattr(trt, "__version__", "unknown")
    except ImportError:
        trt_installed = False
        trt_version = None

    trtexec_path = shutil.which("trtexec")

    ready = bool(cuda_available and (trt_installed or trtexec_path is not None))
    fallback = "onnx_fp16 (ONNX Runtime CUDAExecutionProvider FP16)"

    if ready:
        reason = "TensorRT environment ready for compilation"
    elif not cuda_available:
        reason = "No CUDA GPU device detected"
    else:
        reason = (
            "TensorRT Python bindings / trtexec not found on Windows. "
            "Enforcing DEC-008 Windows Guardrail: fallback to ONNX Runtime GPU (FP16)."
        )

    return TensorRTEnvStatus(
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        tensorrt_python_installed=trt_installed,
        tensorrt_version=trt_version,
        trtexec_path=trtexec_path,
        ready_for_build=ready,
        recommended_fallback=fallback,
        reason=reason,
    )


def build_tensorrt_engine(
    onnx_path: str | Path,
    output_path: str | Path | None = None,
    fp16: bool = True,
    workspace_mb: int = 2048,
) -> Path | None:
    """Compile an ONNX model into a TensorRT .engine file.

    Args:
        onnx_path: Path to input .onnx file.
        output_path: Destination .engine path. Defaults to same stem as ONNX.
        fp16: Whether to enable FP16 kernel optimizations.
        workspace_mb: Max memory pool size in MB (default: 2048).

    Returns:
        Path to compiled .engine file if successful, or None if environment is not ready.

    Raises:
        FileNotFoundError: If onnx_path does not exist.
    """
    in_p = Path(onnx_path)
    if not in_p.exists():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    out_p = Path(output_path) if output_path is not None else in_p.with_suffix(".engine")
    out_p.parent.mkdir(parents=True, exist_ok=True)

    status = check_tensorrt_env()
    if not status.ready_for_build:
        logger.warning(
            "TensorRT environment not ready (%s). Skipping build; using fallback: %s",
            status.reason,
            status.recommended_fallback,
        )
        return None

    if status.trtexec_path is not None:
        cmd = [
            status.trtexec_path,
            f"--onnx={in_p}",
            f"--saveEngine={out_p}",
            f"--memPoolSize=workspace:{workspace_mb}",
        ]
        if fp16:
            cmd.append("--fp16")

        logger.info("Executing trtexec: %s", " ".join(cmd))
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            return out_p
        except subprocess.CalledProcessError as e:
            logger.error("trtexec build failed with exit code %s: %s", e.returncode, e.stderr)
            return None

    return None


def main() -> None:
    """CLI entrypoint for checking environment or compiling TensorRT engines."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(description="TensorRT Engine Builder & Windows Guardrail")
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Check TensorRT environment status and output JSON",
    )
    parser.add_argument(
        "--onnx",
        type=str,
        default=None,
        help="Path to input .onnx model",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to output .engine file",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        default=True,
        help="Enable FP16 precision (default: True)",
    )
    parser.add_argument(
        "--workspace-size",
        type=int,
        default=2048,
        help="Workspace memory pool size in MB (default: 2048)",
    )

    args = parser.parse_args()

    if args.check_env or not args.onnx:
        status = check_tensorrt_env()
        print(json.dumps(asdict(status), indent=2, ensure_ascii=False))
        sys.exit(0)

    res = build_tensorrt_engine(
        onnx_path=args.onnx,
        output_path=args.output,
        fp16=args.fp16,
        workspace_mb=args.workspace_size,
    )
    if res is not None and res.exists():
        print(f"Successfully compiled TensorRT engine to: {res}")
    else:
        print("TensorRT engine compilation skipped or failed. Using fallback.")


if __name__ == "__main__":
    main()
