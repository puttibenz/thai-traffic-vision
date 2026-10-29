"""ONNX Runtime inference wrapper supporting CPU, CUDA, and FP16 (Issue #72 / W13-2).

Features:
- ONNXSessionWrapper: Handles lifecycle, execution providers, and automatic CUDA->CPU fallback
- Automatic Dtype casting (float32 vs float16) based on ONNX graph tensor contracts
- Thread-safe inference execution
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

logger = logging.getLogger(__name__)


class ONNXSessionWrapper:
    """Wrapper around onnxruntime.InferenceSession with device fallback and dtype casting."""

    def __init__(
        self,
        model_path: str | Path,
        device: str = "cuda",
        fp16: bool = False,
        session_options: Any | None = None,
    ) -> None:
        """Initialize ONNXSessionWrapper.

        Args:
            model_path: Path to .onnx model file.
            device: Requested device ("cuda" or "cpu").
            fp16: Whether to run in half-precision.
            session_options: Optional ort.SessionOptions instance.

        Raises:
            FileNotFoundError: If model_path does not exist.
        """
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        self.fp16 = bool(fp16)
        available_providers = ort.get_available_providers()

        # Determine execution providers with automatic fallback
        self._device = "cpu"
        self._session: ort.InferenceSession

        if device.startswith("cuda") and "CUDAExecutionProvider" in available_providers:
            try:
                # Prefer CUDA with CPU fallback
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                self._session = ort.InferenceSession(
                    str(self.model_path),
                    sess_options=session_options,
                    providers=providers,
                )
                active = self._session.get_providers()
                if "CUDAExecutionProvider" in active:
                    self._device = "cuda"
                else:
                    logger.warning(
                        "CUDAExecutionProvider requested but session fell back to: %s", active
                    )
                    self._device = "cpu"
            except Exception as e:
                logger.warning(
                    "Failed to initialize CUDAExecutionProvider (%s). Falling back to CPU: %s",
                    e,
                    self.model_path,
                )
                self._session = ort.InferenceSession(
                    str(self.model_path),
                    sess_options=session_options,
                    providers=["CPUExecutionProvider"],
                )
                self._device = "cpu"
        else:
            if device.startswith("cuda"):
                logger.warning(
                    "CUDAExecutionProvider not available in %s, falling back to CPU for %s",
                    available_providers,
                    self.model_path,
                )
            self._session = ort.InferenceSession(
                str(self.model_path),
                sess_options=session_options,
                providers=["CPUExecutionProvider"],
            )
            self._device = "cpu"

        # Cache tensor metadata
        self._input_names = [inp.name for inp in self._session.get_inputs()]
        self._output_names = [out.name for out in self._session.get_outputs()]
        self._input_shapes = {inp.name: list(inp.shape) for inp in self._session.get_inputs()}
        self._input_dtypes = {inp.name: inp.type for inp in self._session.get_inputs()}

    @property
    def device(self) -> str:
        """Active execution device ('cuda' or 'cpu')."""
        return self._device

    @property
    def providers(self) -> list[str]:
        """List of active execution providers."""
        return self._session.get_providers()

    @property
    def input_names(self) -> list[str]:
        """List of model input tensor names."""
        return list(self._input_names)

    @property
    def output_names(self) -> list[str]:
        """List of model output tensor names."""
        return list(self._output_names)

    @property
    def input_shapes(self) -> dict[str, list[int | str | None]]:
        """Dictionary mapping input names to shapes."""
        return dict(self._input_shapes)

    @property
    def input_dtypes(self) -> dict[str, str]:
        """Dictionary mapping input names to ONNX tensor types."""
        return dict(self._input_dtypes)

    def run(
        self,
        inputs: dict[str, np.ndarray] | np.ndarray,
        cast_output_fp32: bool = True,
    ) -> list[np.ndarray]:
        """Execute ONNX model inference with automatic dtype alignment.

        Args:
            inputs: Dictionary mapping input names to NumPy arrays,
                or single NumPy array if model has exactly one input.
            cast_output_fp32: If True, converts float16 outputs to float32.

        Returns:
            List of output NumPy arrays in output_names order.

        Raises:
            ValueError: If inputs is invalid or missing required keys.
        """
        # 1. Normalize inputs into feed_dict
        if isinstance(inputs, np.ndarray):
            if len(self._input_names) != 1:
                raise ValueError(
                    f"Model expects {len(self._input_names)} inputs {self._input_names}, "
                    f"cannot feed single ndarray"
                )
            feed_dict = {self._input_names[0]: inputs}
        elif isinstance(inputs, dict):
            if not inputs:
                raise ValueError("Inputs dictionary cannot be empty")
            missing = set(self._input_names) - set(inputs.keys())
            if missing:
                raise ValueError(f"Missing required input keys: {missing}")
            feed_dict = dict(inputs)
        else:
            raise ValueError(f"Expected dict or np.ndarray, got {type(inputs)}")

        # 2. Dtype alignment based on expected ONNX input types
        aligned_feed: dict[str, np.ndarray] = {}
        for name, arr in feed_dict.items():
            if arr is None or arr.size == 0:
                raise ValueError(f"Input tensor '{name}' cannot be empty")

            expected_type = self._input_dtypes.get(name, "")
            if expected_type == "tensor(float16)" and arr.dtype != np.float16:
                aligned = np.ascontiguousarray(arr, dtype=np.float16)
            elif expected_type == "tensor(float)" and arr.dtype != np.float32:
                aligned = np.ascontiguousarray(arr, dtype=np.float32)
            else:
                aligned = np.ascontiguousarray(arr)
            aligned_feed[name] = aligned

        # 3. Execute session
        raw_outputs = self._session.run(self._output_names, aligned_feed)

        # 4. Cast outputs if requested
        if cast_output_fp32:
            processed_outputs: list[np.ndarray] = []
            for out in raw_outputs:
                if out.dtype == np.float16:
                    processed_outputs.append(out.astype(np.float32))
                else:
                    processed_outputs.append(out)
            return processed_outputs

        return raw_outputs
