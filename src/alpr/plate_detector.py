"""Module providing wrapper class for Plate Pose Detection and Rectification pipeline.

Hooks YOLO11n-pose inference on vehicle crops into the 4-point rectification and quality gate.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from src.alpr.rectify import RectifiedPlateResult, rectify_plate


@dataclass
class PlateDetection:
    """Representation of a detected and rectified license plate on a vehicle crop."""

    bbox: np.ndarray  # (4,) [x1, y1, x2, y2]
    score: float
    keypoints: np.ndarray  # (4, 3) [x, y, conf]
    rectified: RectifiedPlateResult | None


class PlatePoseDetector:
    """Detector for vehicle license plates using YOLO11n-pose with integrated rectification."""

    def __init__(
        self,
        model_path: str | Path = "models/yolo11n_plate_pose_v1.pt",
        device: str | int = 0,
        conf_thr: float = 0.25,
        kpt_conf_thr: float = 0.5,
        blur_thr: float = 100.0,
        target_size: tuple[int, int] = (240, 110),
        half: bool = False,
    ) -> None:
        self.model_path = Path(model_path)
        self.device = device
        self.conf_thr = conf_thr
        self.kpt_conf_thr = kpt_conf_thr
        self.blur_thr = blur_thr
        self.target_size = target_size
        self.half = bool(half)

        if self.model_path.exists():
            # Explicitly specify task="pose" so ONNX models are parsed correctly as pose
            self.model = YOLO(str(self.model_path), task="pose")
        else:
            self.model = None

    def detect_and_rectify(
        self,
        vehicle_crop: np.ndarray,
        conf_thr: float | None = None,
    ) -> list[PlateDetection]:
        """Detect license plates with 4-corner keypoints on vehicle crop and rectify them.

        Args:
            vehicle_crop: Crop of vehicle (H, W, 3) BGR uint8.
            conf_thr: Optional detection confidence override.

        Returns:
            List of PlateDetection items found on the vehicle.
        """
        if self.model is None or vehicle_crop is None or vehicle_crop.size == 0:
            return []

        c_thr = conf_thr if conf_thr is not None else self.conf_thr
        use_half = bool(self.half and ("cuda" in str(self.device) or isinstance(self.device, int)))

        predict_kwargs: dict[str, object] = {
            "source": vehicle_crop,
            "conf": c_thr,
            "device": self.device,
            "verbose": False,
        }
        if use_half and not str(self.model_path).endswith(".onnx"):
            predict_kwargs["half"] = True

        results = self.model.predict(**predict_kwargs)

        detections: list[PlateDetection] = []
        if not results or not results[0].boxes:
            return detections

        res = results[0]
        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()

        kpts_data: np.ndarray | None = None
        if hasattr(res, "keypoints") and res.keypoints is not None:
            # keypoints.data shape is (N, 4, 3) [x, y, conf]
            kpts_data = res.keypoints.data.cpu().numpy()

        for i, (b, s) in enumerate(zip(boxes_xyxy, scores, strict=False)):
            kpts = kpts_data[i] if kpts_data is not None and i < len(kpts_data) else None

            # Run 4-point rectification & band splitting
            rect = rectify_plate(
                image=vehicle_crop,
                keypoints=kpts,
                bbox=b,
                target_size=self.target_size,
                kpt_conf_thr=self.kpt_conf_thr,
                blur_thr=self.blur_thr,
                horizontal_margin_ratio=0.04,
            )

            detections.append(
                PlateDetection(
                    bbox=b.astype(np.float32),
                    score=float(s),
                    keypoints=kpts.astype(np.float32)
                    if kpts is not None
                    else np.zeros((4, 3), dtype=np.float32),
                    rectified=rect,
                )
            )

        return detections
