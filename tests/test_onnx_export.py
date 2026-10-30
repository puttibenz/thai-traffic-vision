"""Unit tests for model export pipeline and ONNX parity verification (Issue #71 / W13-1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from scripts.export_models import (
    compute_cosine_similarity,
    export_crnn_to_onnx,
    export_yolo_to_onnx,
)
from src.alpr.crnn import CRNN
from src.alpr.synth import THAI_PLATE_CHARSET


def test_compute_cosine_similarity() -> None:
    """Verify cosine similarity calculation for identical, opposite, and zero vectors."""
    # Identical vectors -> 1.0
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    b = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert pytest.approx(compute_cosine_similarity(a, b), abs=1e-5) == 1.0

    # Opposite vectors -> -1.0
    c = np.array([-1.0, -2.0, -3.0], dtype=np.float32)
    assert pytest.approx(compute_cosine_similarity(a, c), abs=1e-5) == -1.0

    # Orthogonal vectors -> 0.0
    d = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    e = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    assert pytest.approx(compute_cosine_similarity(d, e), abs=1e-5) == 0.0

    # Near-zero vectors
    z1 = np.zeros(5, dtype=np.float32)
    z2 = np.zeros(5, dtype=np.float32)
    assert compute_cosine_similarity(z1, z2) == 1.0


def test_export_crnn_onnx_fp32_numerical_parity(tmp_path: Path) -> None:
    """Verify CRNN FP32 export produces exact numerical parity with PyTorch."""
    # Create synthetic weights
    num_classes = len(THAI_PLATE_CHARSET) + 1
    model = CRNN(num_classes=num_classes, in_channels=1, hidden_size=256)
    weights_path = tmp_path / "crnn_mock.pt"
    torch.save(model.state_dict(), str(weights_path))

    out_onnx = tmp_path / "crnn_mock.onnx"
    res = export_crnn_to_onnx(
        weights_path=weights_path,
        output_path=out_onnx,
        opset=17,
        dynamic=True,
        half=False,
    )

    assert res.passed_parity is True
    assert res.onnx_path.exists()
    assert res.max_abs_diff <= 1e-3
    assert res.cosine_sim >= 0.999


def test_export_crnn_onnx_dynamic_batch(tmp_path: Path) -> None:
    """Verify exported CRNN ONNX supports dynamic batch sizes (B=1 and B=4)."""
    num_classes = len(THAI_PLATE_CHARSET) + 1
    model = CRNN(num_classes=num_classes, in_channels=1, hidden_size=256)
    weights_path = tmp_path / "crnn_mock.pt"
    torch.save(model.state_dict(), str(weights_path))

    out_onnx = tmp_path / "crnn_mock_dyn.onnx"
    export_crnn_to_onnx(
        weights_path=weights_path,
        output_path=out_onnx,
        opset=17,
        dynamic=True,
    )

    session = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])

    # Test B=1
    in_b1 = np.random.randn(1, 1, 48, 160).astype(np.float32)
    out_b1 = session.run(["logits"], {"input_band": in_b1})[0]
    assert out_b1.shape == (40, 1, num_classes)

    # Test B=4
    in_b4 = np.random.randn(4, 1, 48, 160).astype(np.float32)
    out_b4 = session.run(["logits"], {"input_band": in_b4})[0]
    assert out_b4.shape == (40, 4, num_classes)


def test_export_crnn_invalid_shape_raises(tmp_path: Path) -> None:
    """Verify ValueError is raised when imgsz height != 48 or width < 16."""
    num_classes = len(THAI_PLATE_CHARSET) + 1
    model = CRNN(num_classes=num_classes, in_channels=1, hidden_size=256)
    weights_path = tmp_path / "crnn_mock.pt"
    torch.save(model.state_dict(), str(weights_path))

    with pytest.raises(ValueError, match="CRNN input height must be 48"):
        export_crnn_to_onnx(
            weights_path=weights_path,
            output_path=tmp_path / "err1.onnx",
            imgsz=(32, 160),
        )

    with pytest.raises(ValueError, match="CRNN input width must be >= 16"):
        export_crnn_to_onnx(
            weights_path=weights_path,
            output_path=tmp_path / "err2.onnx",
            imgsz=(48, 10),
        )


def test_smoke_real_path_all_models(tmp_path: Path) -> None:
    """Test real models export without mocks when weights are present."""
    crnn_weights = Path("models/crnn_thai_v1.pt")
    det_weights = Path("models/yolo11s_thai_v4.pt")
    if not crnn_weights.exists() and not det_weights.exists():
        pytest.skip("Weights not present on disk for real export smoke test.")
    if crnn_weights.exists():
        crnn_out = tmp_path / "crnn_thai_v1.onnx"
        res_crnn = export_crnn_to_onnx(
            weights_path=crnn_weights,
            output_path=crnn_out,
            dynamic=True,
            half=False,
        )
        assert res_crnn.onnx_path.exists()
        assert res_crnn.onnx_path.stat().st_size > 100_000
        assert res_crnn.passed_parity is True

    det_weights = Path("models/yolo11s_thai_v4.pt")
    if det_weights.exists():
        det_out = tmp_path / "yolo11s_thai_v4.onnx"
        res_det = export_yolo_to_onnx(
            model_type="detector",
            weights_path=det_weights,
            output_path=det_out,
            dynamic=True,
            half=False,
            imgsz=800,
        )
        assert res_det.onnx_path.exists()
        assert res_det.onnx_path.stat().st_size > 100_000
        assert res_det.passed_parity is True
