"""Real-time pipeline engine orchestrating perception, tracking, and ALPR (Issue #67 & #73)."""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml
from sqlalchemy.engine import Engine
from sqlmodel import Session
from ultralytics import YOLO

from src.alpr.crnn import CRNN, preprocess_plate_band
from src.alpr.ctc import ctc_greedy_decode_with_conf
from src.alpr.plate_detector import PlatePoseDetector
from src.alpr.plate_format import normalize_plate_text
from src.alpr.province import match_thai_province
from src.alpr.synth import THAI_PLATE_CHARSET
from src.alpr.vote import FramePlateObservation, TrackPlateVoter
from src.analytics.line_counter import TARGET_CLASSES, LineCounter
from src.analytics.speed import SpeedEstimator
from src.analytics.zones import ZoneMonitor
from src.core.geometry import batched_nms
from src.core.onnx_runner import ONNXSessionWrapper
from src.core.video import FrameReader
from src.pipeline.events import (
    CrossingEventPayload,
    EventDispatcher,
    PlateReadPayload,
    StopEventPayload,
)
from src.pipeline.privacy import blur_plates, compute_bumper_fallback_box
from src.pipeline.telemetry import TelemetryRecorder
from src.serving.db import update_job_status
from src.tracking.bytetrack import ByteTracker

logger = logging.getLogger(__name__)

VALID_BACKENDS = ("pytorch_fp32", "pytorch_fp16", "onnx_fp32", "onnx_fp16", "tensorrt")


class PipelineEngine:
    """Orchestrator running detection, tracking, scene analytics, and async ALPR worker."""

    def __init__(
        self,
        job_id: str,
        source_url: str | int | Path,
        scene_config_path: str | Path,
        config_path: str | Path = "configs/pipeline.yaml",
        db_engine: Engine | None = None,
        privacy_mode: bool = True,
        detector_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        alpr_fn: (
            Callable[
                [np.ndarray, int],
                tuple[np.ndarray | None, str, float, float, str, float] | None,
            ]
            | None
        ) = None,
        backend_override: str | None = None,
        device_override: str | None = None,
        enable_telemetry: bool | None = None,
        trace_path_override: str | Path | None = None,
    ) -> None:
        """Initialize PipelineEngine.

        Args:
            job_id: Unique job identifier string.
            source_url: Video file path, RTSP stream URL, or webcam index.
            scene_config_path: Path to scene JSON configuration.
            config_path: Path to pipeline YAML configuration.
            db_engine: Optional SQLAlchemy database engine for event persistence.
            privacy_mode: If True, blurs license plates on generated stream frames.
            detector_fn: Optional callable for detection override (used in unit/mock tests).
            alpr_fn: Optional callable for ALPR override (used in unit/mock tests).
            backend_override: Optional override for runtime ("pytorch_fp32", "onnx_fp16", etc.).
            device_override: Optional override for execution device ("cuda" or "cpu").
        """
        self.job_id = str(job_id)
        self.source_url = str(source_url) if isinstance(source_url, Path) else source_url
        self.privacy_mode = bool(privacy_mode)
        self.db_engine = db_engine
        self.detector_fn = detector_fn
        self.alpr_fn = alpr_fn

        # 1. Load pipeline config
        cfg_p = Path(config_path)
        if not cfg_p.exists():
            raise FileNotFoundError(f"Pipeline config not found: {config_path}")
        with open(cfg_p, encoding="utf-8") as f:
            self.cfg: dict[str, Any] = yaml.safe_load(f) or {}

        # 2. Runtime backend and hardware acceleration setup
        rt_cfg = self.cfg.get("runtime", {})
        raw_backend = backend_override or rt_cfg.get("backend", "pytorch_fp32")
        if raw_backend not in VALID_BACKENDS:
            raise ValueError(
                f"Unsupported backend '{raw_backend}'. Must be one of {VALID_BACKENDS}"
            )
        self._backend = raw_backend

        det_cfg = self.cfg.get("detector", {})
        req_device = str(device_override or rt_cfg.get("device") or det_cfg.get("device", "cpu"))
        if "cuda" in req_device and not torch.cuda.is_available():
            logger.warning(
                "CUDA requested (%s) but not available, falling back to 'cpu'", req_device
            )
            self.det_device = "cpu"
        else:
            self.det_device = req_device

        self._use_half = bool(
            self._backend in ("pytorch_fp16", "onnx_fp16", "tensorrt")
            and "cuda" in self.det_device
        )

        # 3. Load scene config
        scene_p = Path(scene_config_path)
        if not scene_p.exists():
            raise FileNotFoundError(f"Scene config not found: {scene_config_path}")
        with open(scene_p, encoding="utf-8") as f:
            self.scene_data: dict[str, Any] = json.load(f)

        self.scene_profile: str = self.scene_data.get("scene_profile", "overview_cctv")
        self.fps: float = float(self.scene_data.get("fps", 30.0))

        # 4. Initialize components
        trk_cfg = self.cfg.get("tracker", {})
        self.tracker = ByteTracker(
            high_thresh=float(trk_cfg.get("high_thresh", 0.30)),
            low_thresh=float(trk_cfg.get("low_thresh", 0.15)),
            match_thresh=float(trk_cfg.get("match_thresh", 0.30)),
            second_match_thresh=float(trk_cfg.get("second_match_thresh", 0.50)),
            max_age=int(trk_cfg.get("max_age", 30)),
            min_hits=int(trk_cfg.get("min_hits", 3)),
        )

        self.line_counter = LineCounter(self.scene_data.get("counting_lines", []))
        self.zone_monitor = ZoneMonitor(self.scene_data.get("zones", []))

        # Optional Speed Estimator
        homo_data = self.scene_data.get("homography")
        if homo_data and "image_points" in homo_data and "world_points" in homo_data:
            self.speed_estimator: SpeedEstimator | None = SpeedEstimator(
                image_points=homo_data["image_points"],
                world_points=homo_data["world_points"],
                fps=self.fps,
            )
        else:
            self.speed_estimator = None

        # Frame Reader
        vid_cfg = self.cfg.get("video", {})
        self.reader = FrameReader(
            source=self.source_url,
            queue_size=int(vid_cfg.get("queue_size", 64)),
            reconnect_delay=float(vid_cfg.get("reconnect_delay", 2.0)),
            max_reconnect_attempts=int(vid_cfg.get("max_reconnect_attempts", 5)),
            realtime_pacing=bool(vid_cfg.get("realtime_pacing", False)),
        )

        # Event Dispatcher
        if self.db_engine is not None:
            self.dispatcher: EventDispatcher | None = EventDispatcher(
                engine=self.db_engine,
                max_queue_size=512,
            )
        else:
            self.dispatcher = None

        # Privacy Configuration
        priv_cfg = self.cfg.get("privacy", {})
        self.blur_strength = int(priv_cfg.get("blur_strength", 31))
        self.bumper_fallback_ratio = float(priv_cfg.get("bumper_fallback_ratio", 0.35))

        # Telemetry Configuration & Recorder
        tel_cfg = self.cfg.get("telemetry", {})
        tel_enabled = (
            bool(tel_cfg.get("enabled", True))
            if enable_telemetry is None
            else bool(enable_telemetry)
        )
        tel_path = trace_path_override or tel_cfg.get("trace_path", "runs/traces.jsonl")
        self.telemetry = TelemetryRecorder(
            trace_path=tel_path,
            enabled=tel_enabled,
            flush_every_n=int(tel_cfg.get("flush_every_n", 10)),
            max_memory_records=int(tel_cfg.get("max_memory_records", 300)),
        )
        self._last_alpr_ms: float = 0.0

        # Detector Configuration & Model Loading
        self.det_model_path = str(det_cfg.get("model_path", "models/yolo11s_thai_v2.pt"))
        self.det_imgsz = int(det_cfg.get("imgsz", 640))
        self.det_conf_thr = float(det_cfg.get("conf_thr", 0.15))
        self.det_nms_iou = float(det_cfg.get("nms_iou_thr", 0.65))
        self.det_model: Any | None = None
        self._det_is_onnx: bool = False

        if self.detector_fn is None:
            target_det_p = Path(self.det_model_path)
            if self._backend in ("onnx_fp32", "onnx_fp16"):
                onnx_det_p = Path(rt_cfg.get("detector_onnx_path", "models/yolo11s_thai_v2.onnx"))
                if onnx_det_p.exists():
                    target_det_p = onnx_det_p
                else:
                    logger.warning(
                        "Detector ONNX not found at %s, falling back to %s",
                        onnx_det_p,
                        target_det_p,
                    )
            elif self._backend == "tensorrt":
                trt_det_p = Path(rt_cfg.get("detector_trt_path", "models/yolo11s_thai_v2.engine"))
                if trt_det_p.exists():
                    target_det_p = trt_det_p
                else:
                    det_onnx_name = rt_cfg.get(
                        "detector_onnx_path", "models/yolo11s_thai_v2.onnx"
                    )
                    onnx_det_p = Path(det_onnx_name)
                    target_det_p = onnx_det_p if onnx_det_p.exists() else target_det_p

            if target_det_p.exists():
                self._det_is_onnx = str(target_det_p).endswith(".onnx")
                try:
                    self.det_model = YOLO(str(target_det_p), task="detect")
                except Exception as e:
                    logger.warning("Failed to load detector model from %s: %s", target_det_p, e)
            else:
                logger.warning("Detector model weights not found at %s", target_det_p)

        # ALPR Worker Queue and State
        alpr_cfg = self.cfg.get("alpr", {})
        self.alpr_enabled = bool(alpr_cfg.get("enabled", True))
        self.min_veh_w = int(alpr_cfg.get("min_vehicle_width", 80))
        self.min_veh_h = int(alpr_cfg.get("min_vehicle_height", 80))
        self.min_plate_sh = float(alpr_cfg.get("min_plate_sharpness", 50.0))
        self.needs_review_conf = float(alpr_cfg.get("needs_review_conf_thr", 0.60))
        self.sample_interval = int(alpr_cfg.get("sample_interval_frames", 2))
        self.ocr_backend = str(alpr_cfg.get("ocr_backend", "crnn"))
        self.province_ocr = bool(alpr_cfg.get("province_ocr", True))
        alpr_q_size = int(alpr_cfg.get("queue_size", 128))

        self._alpr_queue: queue.Queue[
            tuple[int, int, float, tuple[int, int, int, int], np.ndarray] | None
        ] = queue.Queue(maxsize=alpr_q_size)

        self.voter = TrackPlateVoter(max_history=50, sharpness_ref=500.0)
        self._plate_boxes_cache: dict[int, tuple[float, float, float, float]] = {}
        self._emitted_plates: dict[int, tuple[str, str, float]] = {}
        self._sharpest_top_crops: dict[int, tuple[float, np.ndarray]] = {}
        self._saved_crop_paths: dict[int, str] = {}
        self.crops_dir: Path = Path("runs/crops") / self.job_id

        # ALPR Detector & Recognizer initialization
        self.plate_detector: PlatePoseDetector | None = None
        self.crnn_model: Any | None = None
        self.crnn_onnx: ONNXSessionWrapper | None = None
        self._crnn_device: Any = None
        self.easyocr_reader: Any | None = None

        if self.alpr_fn is None and self.alpr_enabled:
            # 1. Plate Pose Detector loading
            target_plate_p = Path(alpr_cfg.get("plate_model_path", ""))
            if self._backend in ("onnx_fp32", "onnx_fp16", "tensorrt"):
                onnx_plate_p = Path(
                    rt_cfg.get("plate_pose_onnx_path", "models/yolo11n_plate_pose_v1.onnx")
                )
                if onnx_plate_p.exists():
                    target_plate_p = onnx_plate_p
                else:
                    logger.warning(
                        "Plate Pose ONNX not found at %s, falling back to %s",
                        onnx_plate_p,
                        target_plate_p,
                    )

            if target_plate_p.exists():
                try:
                    self.plate_detector = PlatePoseDetector(
                        model_path=target_plate_p,
                        device=self.det_device,
                        half=self._use_half,
                    )
                except Exception as e:
                    logger.warning("Failed to load PlatePoseDetector: %s", e)
                    self.plate_detector = None
            else:
                logger.warning("Plate detector weights not found at %s", target_plate_p)

            # 2. CRNN or EasyOCR loading
            if self.ocr_backend in ("crnn", "hybrid"):
                if self._backend in ("onnx_fp32", "onnx_fp16", "tensorrt"):
                    crnn_onnx_p = Path(
                        rt_cfg.get("crnn_onnx_path", "models/crnn_thai_v1.onnx")
                    )
                    if self._use_half:
                        fp16_crnn = crnn_onnx_p.with_name(f"{crnn_onnx_p.stem}_fp16.onnx")
                        if fp16_crnn.exists():
                            crnn_onnx_p = fp16_crnn

                    if crnn_onnx_p.exists():
                        try:
                            self.crnn_onnx = ONNXSessionWrapper(
                                crnn_onnx_p,
                                device=self.det_device,
                                fp16=self._use_half,
                            )
                        except Exception as e:
                            logger.warning("Failed to load ONNXSessionWrapper for CRNN: %s", e)
                    else:
                        logger.warning("CRNN ONNX not found at %s", crnn_onnx_p)

                # If ONNX CRNN was not loaded (or backend is PyTorch), load PyTorch CRNN
                if self.crnn_onnx is None:
                    crnn_p = Path(alpr_cfg.get("crnn_model_path", ""))
                    if crnn_p.exists():
                        try:
                            dev = torch.device(
                                self.det_device
                                if torch.cuda.is_available() and "cuda" in self.det_device
                                else "cpu"
                            )
                            self._crnn_device = dev
                            num_classes = len(THAI_PLATE_CHARSET) + 1
                            m = CRNN(num_classes=num_classes, in_channels=1, hidden_size=256).to(
                                dev
                            )
                            state = torch.load(str(crnn_p), map_location=dev, weights_only=True)
                            m.load_state_dict(state)
                            if self._use_half:
                                m = m.half()
                            m.eval()
                            self.crnn_model = m
                        except Exception as e:
                            logger.warning("Failed to load CRNN model: %s", e)
                    else:
                        logger.warning("CRNN weights not found at %s", crnn_p)

            if self.ocr_backend in ("easyocr", "hybrid"):
                try:
                    import easyocr

                    use_gpu = bool(torch.cuda.is_available() and "cuda" in self.det_device)
                    self.easyocr_reader = easyocr.Reader(["th"], gpu=use_gpu, verbose=False)
                except Exception as e:
                    logger.warning("Failed to load EasyOCR: %s", e)

        # Threading state
        self._main_thread: threading.Thread | None = None
        self._alpr_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._frame_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._processed_frames: int = 0
        self._is_running: bool = False

    @property
    def is_running(self) -> bool:
        """True if the main pipeline loop is currently active."""
        return self._is_running

    @property
    def processed_frames(self) -> int:
        """Total number of video frames ingested and processed."""
        return self._processed_frames

    @property
    def backend(self) -> str:
        """Active runtime inference backend name."""
        return self._backend

    @property
    def device(self) -> str:
        """Active execution device ('cuda' or 'cpu')."""
        return self.det_device

    def get_latest_frame(self) -> np.ndarray | None:
        """Retrieve copy of the most recently annotated preview frame."""
        with self._frame_lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def _run_detector(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Execute detector override callable or loaded YOLO model with batched NMS."""
        if self.detector_fn is not None:
            return self.detector_fn(frame_bgr)

        if self.det_model is None:
            return np.zeros((0, 6), dtype=np.float32)

        try:
            predict_kwargs: dict[str, Any] = {
                "imgsz": self.det_imgsz,
                "conf": self.det_conf_thr,
                "device": self.det_device,
                "verbose": False,
            }
            if self._use_half and not self._det_is_onnx:
                predict_kwargs["half"] = True

            results = self.det_model.predict(frame_bgr, **predict_kwargs)
            if not results or len(results[0].boxes) == 0:
                return np.zeros((0, 6), dtype=np.float32)

            b = results[0].boxes
            boxes = b.xyxy.cpu().numpy().astype(np.float32)
            scores = b.conf.cpu().numpy().astype(np.float32)
            class_ids = b.cls.cpu().numpy().astype(np.int64)

            keep = batched_nms(boxes, scores, class_ids, iou_thr=self.det_nms_iou)
            if len(keep) == 0:
                return np.zeros((0, 6), dtype=np.float32)

            return np.column_stack(
                [boxes[keep], scores[keep], class_ids[keep].astype(np.float32)]
            )
        except Exception as e:
            logger.error("Detector inference error: %s", e)
            return np.zeros((0, 6), dtype=np.float32)

    def start(self) -> PipelineEngine:
        """Start FrameReader, EventDispatcher, ALPR worker, and main perception loop."""
        if self._is_running:
            return self

        self._stop_event.clear()
        self._is_running = True

        if self.dispatcher is not None:
            self.dispatcher.start()

        self.reader.start()

        # Start ALPR worker thread
        self._alpr_thread = threading.Thread(
            target=self._alpr_worker_loop,
            name=f"ALPRWorker-{self.job_id}",
            daemon=True,
        )
        self._alpr_thread.start()

        # Start Main perception loop
        self._main_thread = threading.Thread(
            target=self._main_loop,
            name=f"PipelineEngine-{self.job_id}",
            daemon=True,
        )
        self._main_thread.start()
        return self

    def _main_loop(self) -> None:
        """Continuous perception loop: Frame -> Detector -> ByteTrack -> Analytics."""
        if self.db_engine is not None:
            try:
                with Session(self.db_engine) as session:
                    update_job_status(session, self.job_id, "running")
            except Exception as e:
                logger.error("Failed to update job status to running: %s", e)

        frame_idx = 0
        try:
            while not self._stop_event.is_set():
                t_read_start = time.perf_counter()
                ret, frame_bgr, ts = self.reader.read(timeout=0.2)
                t_decode_ms = (time.perf_counter() - t_read_start) * 1000.0
                if not ret or frame_bgr is None:
                    if not self.reader.is_alive:
                        break
                    continue

                t_frame_start = time.perf_counter()
                frame_idx += 1
                self._processed_frames = frame_idx

                # 1. Detection
                t0_det = time.perf_counter()
                dets = self._run_detector(frame_bgr)
                t_detect_ms = (time.perf_counter() - t0_det) * 1000.0

                # 2. Tracking & Analytics
                t0_trk = time.perf_counter()
                tracks = self.tracker.update(dets)

                # 3. Speed Estimation
                speeds_kmh: dict[int, float] = {}
                if self.speed_estimator is not None:
                    speeds_kmh = self.speed_estimator.update(tracks, frame_idx)

                # 4. Line Counting Analytics
                crossing_evts = self.line_counter.update(tracks, frame_idx, fps=self.fps)
                if self.dispatcher is not None:
                    for ev in crossing_evts:
                        spd = speeds_kmh.get(ev.track_id)
                        self.dispatcher.publish(
                            CrossingEventPayload(
                                job_id=self.job_id,
                                track_id=ev.track_id,
                                line_id=ev.line_id,
                                class_name=ev.class_name,
                                direction=ev.direction,
                                speed_kmh=spd,
                                frame_idx=frame_idx,
                                timestamp=ts,
                            )
                        )

                # 5. Zone Monitoring Analytics
                zone_alerts = self.zone_monitor.update(
                    tracks, frame_idx, fps=self.fps, speeds_kmh=speeds_kmh
                )
                if self.dispatcher is not None:
                    for za in zone_alerts:
                        c_name = (
                            TARGET_CLASSES[za.class_id]
                            if 0 <= za.class_id < len(TARGET_CLASSES)
                            else "unknown"
                        )
                        self.dispatcher.publish(
                            StopEventPayload(
                                job_id=self.job_id,
                                track_id=za.track_id,
                                zone_id=za.zone_id,
                                class_name=c_name,
                                dwell_duration_sec=za.dwell_time_sec,
                                speed_val=za.speed_val,
                                frame_idx=frame_idx,
                                timestamp=ts,
                            )
                        )
                t_track_analytics_ms = (time.perf_counter() - t0_trk) * 1000.0

                # 6. Async ALPR Dispatch
                if self.alpr_enabled and (frame_idx % self.sample_interval == 0):
                    h_img, w_img = frame_bgr.shape[:2]
                    for trk in tracks:
                        x1, y1, x2, y2 = trk.to_xyxy()
                        bw = x2 - x1
                        bh = y2 - y1

                        # Minimum vehicle crop size check
                        min_w = (
                            self.min_veh_w
                            if self.scene_profile == "gate_alpr"
                            else self.min_veh_w * 1.5
                        )
                        min_h = (
                            self.min_veh_h
                            if self.scene_profile == "gate_alpr"
                            else self.min_veh_h * 1.5
                        )

                        if bw >= min_w and bh >= min_h:
                            ix1 = int(np.clip(np.floor(x1), 0, w_img))
                            iy1 = int(np.clip(np.floor(y1), 0, h_img))
                            ix2 = int(np.clip(np.ceil(x2), 0, w_img))
                            iy2 = int(np.clip(np.ceil(y2), 0, h_img))

                            if ix2 > ix1 and iy2 > iy1:
                                crop = frame_bgr[iy1:iy2, ix1:ix2].copy()
                                item = (
                                    trk.track_id,
                                    frame_idx,
                                    ts,
                                    (ix1, iy1, ix2, iy2),
                                    crop,
                                )
                                # Drop-oldest queue strategy for ALPR
                                try:
                                    self._alpr_queue.put_nowait(item)
                                except queue.Full:
                                    try:
                                        self._alpr_queue.get_nowait()
                                    except queue.Empty:
                                        pass
                                    try:
                                        self._alpr_queue.put_nowait(item)
                                    except queue.Full:
                                        pass

                # 7. Render Preview Frame with Privacy Blur
                t0_blur = time.perf_counter()
                vis = frame_bgr.copy()
                h_img, w_img = vis.shape[:2]
                if self.privacy_mode:
                    boxes_to_blur: list[list[float]] = []
                    with self._cache_lock:
                        for trk in tracks:
                            tid = trk.track_id
                            raw_x1, raw_y1, raw_x2, raw_y2 = trk.to_xyxy()
                            tx1 = float(np.clip(np.floor(raw_x1), 0, w_img))
                            ty1 = float(np.clip(np.floor(raw_y1), 0, h_img))
                            tx2 = float(np.clip(np.ceil(raw_x2), 0, w_img))
                            ty2 = float(np.clip(np.ceil(raw_y2), 0, h_img))
                            tw = max(0.0, tx2 - tx1)
                            th = max(0.0, ty2 - ty1)

                            if tid in self._plate_boxes_cache and tw > 0 and th > 0:
                                rx1, ry1, rx2, ry2 = self._plate_boxes_cache[tid]
                                px1 = tx1 + rx1 * tw
                                py1 = ty1 + ry1 * th
                                px2 = tx1 + rx2 * tw
                                py2 = ty1 + ry2 * th
                                boxes_to_blur.append([px1, py1, px2, py2])
                            elif self.scene_profile == "gate_alpr":
                                fbox = compute_bumper_fallback_box(
                                    [tx1, ty1, tx2, ty2],
                                    bottom_ratio=self.bumper_fallback_ratio,
                                )
                                boxes_to_blur.append(fbox.tolist())

                    vis = blur_plates(
                        vis, boxes_to_blur, blur_strength=self.blur_strength, copy=False
                    )

                # Draw track overlays
                for trk in tracks:
                    tx1, ty1, tx2, ty2 = [int(v) for v in trk.to_xyxy()]
                    c_name = (
                        TARGET_CLASSES[trk.class_id]
                        if 0 <= trk.class_id < len(TARGET_CLASSES)
                        else "vehicle"
                    )
                    cv2.rectangle(vis, (tx1, ty1), (tx2, ty2), (0, 255, 0), 2)
                    cv2.putText(
                        vis,
                        f"#{trk.track_id} {c_name}",
                        (tx1, max(0, ty1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1,
                    )

                with self._frame_lock:
                    self._latest_frame = vis
                t_blur_ms = (time.perf_counter() - t0_blur) * 1000.0

                t_total_ms = (time.perf_counter() - t_frame_start) * 1000.0 + t_decode_ms
                with self._cache_lock:
                    last_alpr_ms = self._last_alpr_ms

                stage_durations = {
                    "decode_ms": float(t_decode_ms),
                    "detect_ms": float(t_detect_ms),
                    "track_analytics_ms": float(t_track_analytics_ms),
                    "alpr_ms": float(last_alpr_ms),
                    "blur_ms": float(t_blur_ms),
                    "total_ms": float(t_total_ms),
                }

                reader_q = (
                    self.reader._queue.qsize()
                    if hasattr(self.reader, "_queue") and hasattr(self.reader._queue, "qsize")
                    else 0
                )
                alpr_q = self._alpr_queue.qsize() if hasattr(self._alpr_queue, "qsize") else 0
                dropped_f = getattr(self.reader, "dropped_frames_count", 0)

                self.telemetry.record_frame(
                    job_id=self.job_id,
                    frame_idx=frame_idx,
                    timestamp=ts,
                    stage_durations=stage_durations,
                    reader_queue_depth=reader_q,
                    alpr_queue_depth=alpr_q,
                    active_tracks=len(tracks),
                    dropped_frames=dropped_f,
                )

            # Mark job complete if finished normally
            if self.db_engine is not None and not self._stop_event.is_set():
                with Session(self.db_engine) as session:
                    update_job_status(
                        session,
                        self.job_id,
                        "completed",
                        processed_frames=self._processed_frames,
                    )
        except Exception as e:
            logger.error("Pipeline perception loop exception: %s", e)
            if self.db_engine is not None:
                try:
                    with Session(self.db_engine) as session:
                        update_job_status(
                            session,
                            self.job_id,
                            "failed",
                            processed_frames=self._processed_frames,
                            error_message=str(e),
                        )
                except Exception:
                    pass
        finally:
            try:
                self.telemetry.flush()
            except Exception as tel_err:
                logger.warning("Failed to flush telemetry on perception loop exit: %s", tel_err)
            self._is_running = False

    def _alpr_worker_loop(self) -> None:
        """Background worker thread processing license plate recognition asynchronously."""
        while True:
            try:
                item = self._alpr_queue.get(timeout=0.2)
            except queue.Empty:
                if self._stop_event.is_set():
                    break
                continue

            if item is None:
                break

            track_id, frame_idx, ts, veh_box, crop = item
            t_alpr_start = time.perf_counter()
            try:
                plate_text = ""
                ocr_conf = 0.0
                sharpness = 0.0
                province = ""
                prov_conf = 1.0
                rel_plate_box: tuple[float, float, float, float] | None = None
                rect: Any = None

                if self.alpr_fn is not None:
                    res = self.alpr_fn(crop, track_id)
                    if res is not None:
                        p_box, plate_text, ocr_conf, sharpness, province, prov_conf = res
                        if p_box is not None and len(p_box) >= 4:
                            ch, cw = crop.shape[:2]
                            rel_plate_box = (
                                float(p_box[0]) / max(cw, 1),
                                float(p_box[1]) / max(ch, 1),
                                float(p_box[2]) / max(cw, 1),
                                float(p_box[3]) / max(ch, 1),
                            )
                elif self.plate_detector is not None:
                    detections = self.plate_detector.detect_and_rectify(crop)
                    if detections and detections[0].rectified is not None:
                        d = detections[0]
                        rect = d.rectified
                        ch, cw = crop.shape[:2]
                        rel_plate_box = (
                            float(d.bbox[0]) / max(cw, 1),
                            float(d.bbox[1]) / max(ch, 1),
                            float(d.bbox[2]) / max(cw, 1),
                            float(d.bbox[3]) / max(ch, 1),
                        )
                        sharpness = rect.sharpness

                        # Top band OCR: ONNX Runtime or PyTorch CRNN
                        if self.crnn_onnx is not None and rect.top_band is not None:
                            top_tensor = preprocess_plate_band(rect.top_band)
                            ort_outs = self.crnn_onnx.run(top_tensor.numpy())
                            log_probs = torch.from_numpy(ort_outs[0])
                            dec = ctc_greedy_decode_with_conf(
                                log_probs, charset=THAI_PLATE_CHARSET
                            )
                            if dec:
                                plate_text, ocr_conf = dec[0]
                        elif self.crnn_model is not None and rect.top_band is not None:
                            top_tensor = preprocess_plate_band(rect.top_band).to(
                                self._crnn_device
                            )
                            if self._use_half:
                                top_tensor = top_tensor.half()
                            with torch.no_grad():
                                log_probs = self.crnn_model(top_tensor).float()
                            dec = ctc_greedy_decode_with_conf(
                                log_probs, charset=THAI_PLATE_CHARSET
                            )
                            if dec:
                                plate_text, ocr_conf = dec[0]
                        elif self.easyocr_reader is not None and rect.top_band is not None:
                            res = self.easyocr_reader.readtext(rect.top_band, detail=1)
                            if res:
                                plate_text = str(res[0][1])
                                ocr_conf = float(res[0][2])

                        # Bottom band province extraction
                        raw_prov = ""
                        if self.easyocr_reader is None and self.province_ocr:
                            try:
                                import easyocr

                                use_gpu = bool(
                                    torch.cuda.is_available() and "cuda" in self.det_device
                                )
                                self.easyocr_reader = easyocr.Reader(
                                    ["th"], gpu=use_gpu, verbose=False
                                )
                            except Exception as e:
                                logger.warning(
                                    "Failed to initialize EasyOCR for province: %s", e
                                )
                                self.province_ocr = False

                        if self.easyocr_reader is not None and rect.bottom_band is not None:
                            b_res = self.easyocr_reader.readtext(rect.bottom_band, detail=0)
                            if b_res:
                                raw_prov = " ".join(b_res)
                        prov_match, p_score = match_thai_province(raw_prov)
                        province, prov_conf = prov_match, p_score

                if rel_plate_box is not None:
                    with self._cache_lock:
                        self._plate_boxes_cache[track_id] = rel_plate_box

                if plate_text and sharpness >= self.min_plate_sh:
                    crop_to_save: np.ndarray | None = None
                    if (
                        rect is not None
                        and rect.rectified_image is not None
                        and rect.rectified_image.size > 0
                    ):
                        crop_to_save = rect.rectified_image
                    elif crop is not None and crop.size > 0:
                        crop_to_save = crop

                    if crop_to_save is not None:
                        curr_sh, _ = self._sharpest_top_crops.get(track_id, (0.0, None))
                        if sharpness > curr_sh:
                            top_b = (
                                rect.top_band.copy()
                                if (rect is not None and rect.top_band is not None)
                                else crop_to_save.copy()
                            )
                            self._sharpest_top_crops[track_id] = (sharpness, top_b)
                            try:
                                self.crops_dir.mkdir(parents=True, exist_ok=True)
                                crop_file_path = self.crops_dir / f"{track_id}.jpg"
                                cv2.imwrite(str(crop_file_path), crop_to_save)
                                saved_p = str(crop_file_path).replace("\\", "/")
                                self._saved_crop_paths[track_id] = saved_p
                            except Exception as save_err:
                                logger.warning("Failed to save plate crop image: %s", save_err)

                    obs = FramePlateObservation(
                        plate_text=plate_text,
                        ocr_conf=ocr_conf,
                        sharpness=sharpness,
                        province=province,
                        province_conf=prov_conf,
                    )
                    vote_res = self.voter.add_observation(track_id, obs)
                    needs_review = (vote_res.confidence < self.needs_review_conf) or (
                        not vote_res.is_valid_format
                    )

                    # Smart fallback for ambiguous / low-confidence tracks in hybrid mode
                    if (
                        needs_review
                        and self.ocr_backend == "hybrid"
                        and self.easyocr_reader is not None
                    ):
                        _, best_crop = self._sharpest_top_crops.get(track_id, (0.0, None))
                        if best_crop is not None:
                            try:
                                e_res = self.easyocr_reader.readtext(best_crop, detail=0)
                                if e_res:
                                    e_plate = normalize_plate_text("".join(e_res))
                                    if len(e_plate) >= 4:
                                        fb_obs = FramePlateObservation(
                                            plate_text=e_plate,
                                            ocr_conf=0.90,
                                            sharpness=sharpness,
                                            province=province,
                                            province_conf=prov_conf,
                                        )
                                        vote_res = self.voter.add_observation(track_id, fb_obs)
                                        needs_review = (
                                            vote_res.confidence < self.needs_review_conf
                                        ) or (not vote_res.is_valid_format)
                            except Exception as ex:
                                logger.debug("Hybrid EasyOCR fallback failed: %s", ex)

                    prev = self._emitted_plates.get(track_id)
                    should_emit = (
                        prev is None
                        or prev[0] != vote_res.plate_number
                        or prev[1] != vote_res.province
                        or abs(prev[2] - vote_res.confidence) >= 0.05
                    )

                    if should_emit and self.dispatcher is not None:
                        self._emitted_plates[track_id] = (
                            vote_res.plate_number,
                            vote_res.province,
                            vote_res.confidence,
                        )
                        self.dispatcher.publish(
                            PlateReadPayload(
                                job_id=self.job_id,
                                track_id=track_id,
                                plate_text=vote_res.plate_number,
                                display_text=vote_res.display_text,
                                province=vote_res.province,
                                confidence=vote_res.confidence,
                                is_valid_format=vote_res.is_valid_format,
                                needs_review=needs_review,
                                num_frames=vote_res.num_frames,
                                timestamp=ts,
                                crop_path=self._saved_crop_paths.get(track_id),
                            )
                        )
            except Exception as e:
                logger.error("ALPR worker processing exception: %s", e)
            finally:
                elapsed_alpr_ms = (time.perf_counter() - t_alpr_start) * 1000.0
                with self._cache_lock:
                    self._last_alpr_ms = elapsed_alpr_ms

    def get_recent_telemetry(self, limit: int = 100) -> list[dict[str, Any]]:
        """Retrieve recent in-memory frame telemetry records.

        Args:
            limit: Maximum number of recent records to return.

        Returns:
            List of telemetry record dictionaries.
        """
        return self.telemetry.get_recent(limit=limit, job_id=self.job_id)

    def stop(self, timeout: float = 5.0) -> None:
        """Gracefully stop reader, perception loop, ALPR worker, and event dispatcher."""
        self._stop_event.set()
        self.reader.stop()

        if self._main_thread is not None and self._main_thread.is_alive():
            self._main_thread.join(timeout=timeout)
            self._main_thread = None

        # Signal ALPR queue that perception has completed
        try:
            self._alpr_queue.put(None, timeout=0.5)
        except queue.Full:
            pass

        if self._alpr_thread is not None and self._alpr_thread.is_alive():
            self._alpr_thread.join(timeout=timeout)
            self._alpr_thread = None

        try:
            self.telemetry.flush()
        except Exception as tel_err:
            logger.warning("Failed to flush telemetry on stop: %s", tel_err)

        if self.dispatcher is not None:
            self.dispatcher.flush(timeout=timeout)
            self.dispatcher.stop(timeout=timeout)

        self._is_running = False
