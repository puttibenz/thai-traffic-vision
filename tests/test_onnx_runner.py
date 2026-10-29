"""Unit tests for ONNXSessionWrapper (Issue #72 / W13-2)."""

from __future__ import annotations

import concurrent.futures
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.export_models import export_crnn_to_onnx
from src.alpr.crnn import CRNN
from src.alpr.synth import THAI_PLATE_CHARSET
from src.core.onnx_runner import ONNXSessionWrapper


@pytest.fixture
def crnn_onnx_model(tmp_path: Path) -> Path:
    """Fixture creating a test CRNN ONNX model."""
    num_classes = len(THAI_PLATE_CHARSET) + 1
    model = CRNN(num_classes=num_classes, in_channels=1, hidden_size=256)
    weights_path = tmp_path / "crnn_test.pt"
    torch.save(model.state_dict(), str(weights_path))

    onnx_path = tmp_path / "crnn_test.onnx"
    export_crnn_to_onnx(
        weights_path=weights_path,
        output_path=onnx_path,
        dynamic=True,
        half=False,
    )
    return onnx_path


def test_onnx_runner_missing_model_raises(tmp_path: Path) -> None:
    """Verify FileNotFoundError when model path does not exist."""
    with pytest.raises(FileNotFoundError, match="ONNX model not found"):
        ONNXSessionWrapper(tmp_path / "non_existent.onnx")


def test_onnx_runner_cpu_inference(crnn_onnx_model: Path) -> None:
    """Verify basic inference execution on CPU."""
    runner = ONNXSessionWrapper(crnn_onnx_model, device="cpu")
    assert runner.device == "cpu"
    assert "CPUExecutionProvider" in runner.providers
    assert "input_band" in runner.input_names
    assert "logits" in runner.output_names

    dummy = np.random.randn(1, 1, 48, 160).astype(np.float32)
    outs = runner.run({"input_band": dummy})
    assert len(outs) == 1
    assert outs[0].shape == (40, 1, len(THAI_PLATE_CHARSET) + 1)
    assert outs[0].dtype == np.float32


def test_onnx_runner_cuda_fallback(crnn_onnx_model: Path) -> None:
    """Verify requesting non-existent device falls back gracefully to CPU."""
    runner = ONNXSessionWrapper(crnn_onnx_model, device="cuda:99")
    # Must fallback cleanly without raising an exception
    assert runner.device in {"cuda", "cpu"}
    assert len(runner.providers) > 0


def test_onnx_runner_dtype_automatic_casting(crnn_onnx_model: Path) -> None:
    """Verify automatic dtype conversion (float64/float16 to float32)."""
    runner = ONNXSessionWrapper(crnn_onnx_model, device="cpu")

    # Pass float64 input to float32 model -> must convert and run
    dummy_f64 = np.random.randn(1, 1, 48, 160).astype(np.float64)
    outs = runner.run(dummy_f64)
    assert len(outs) == 1
    assert outs[0].dtype == np.float32

    # Empty array -> ValueError
    with pytest.raises(ValueError, match="cannot be empty"):
        runner.run(np.empty((0, 1, 48, 160), dtype=np.float32))


def test_onnx_runner_single_array_vs_dict_input(crnn_onnx_model: Path) -> None:
    """Verify feeding single ndarray matches feeding dictionary."""
    runner = ONNXSessionWrapper(crnn_onnx_model, device="cpu")
    dummy = np.random.RandomState(42).randn(2, 1, 48, 160).astype(np.float32)

    out_arr = runner.run(dummy)[0]
    out_dict = runner.run({"input_band": dummy})[0]

    np.testing.assert_allclose(out_arr, out_dict, atol=1e-6)


def test_onnx_runner_multithread_concurrency(crnn_onnx_model: Path) -> None:
    """Verify thread safety when running inference across multiple threads."""
    runner = ONNXSessionWrapper(crnn_onnx_model, device="cpu")
    dummy = np.random.RandomState(42).randn(1, 1, 48, 160).astype(np.float32)
    expected = runner.run(dummy)[0]

    def worker() -> np.ndarray:
        return runner.run(dummy)[0]

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(worker) for _ in range(16)]
        for f in concurrent.futures.as_completed(futures):
            res = f.result()
            np.testing.assert_allclose(res, expected, atol=1e-6)
