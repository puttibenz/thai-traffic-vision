"""Unit tests for Data Pipeline utilities (Week 3).

Tests:
1. Class mapping synonyms from external sources.
2. Bounding box sanitization and boundary clipping.
3. 64-bit DCT Perceptual Hash (pHash) and Hamming distance matrix.
4. Data Leakage verification (Scene disjointness & Cross-split pHash similarity).
5. COCO box size classification.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.detection.dataset_utils import (
    classify_coco_box_size,
    compute_phash,
    extract_scene_id,
    filter_non_eval_scene_dirs,
    hamming_distance_matrix,
    infer_pickup_candidate,
    list_image_files,
    map_external_class_name,
    sanitize_yolo_boxes,
    verify_no_leakage,
)


class TestClassMapping:
    def test_map_car_synonyms(self) -> None:
        assert map_external_class_name("car") == 0
        assert map_external_class_name("Sedan") == 0
        assert map_external_class_name("SUV") == 0
        assert map_external_class_name("van") == 0
        assert map_external_class_name("TAXI") == 0

    def test_map_motorcycle_synonyms(self) -> None:
        assert map_external_class_name("motorcycle") == 1
        assert map_external_class_name("motorbike") == 1
        assert map_external_class_name("scooter") == 1
        assert map_external_class_name("tuk-tuk") == 1

    def test_map_pickup_synonyms(self) -> None:
        assert map_external_class_name("pickup") == 2
        assert map_external_class_name("pickup truck") == 2
        assert map_external_class_name("pick-up") == 2
        assert map_external_class_name("songthaew") == 2

    def test_map_truck_and_bus_synonyms(self) -> None:
        assert map_external_class_name("truck") == 3
        assert map_external_class_name("lorry") == 3
        assert map_external_class_name("trailer") == 3
        assert map_external_class_name("bus") == 4
        assert map_external_class_name("minibus") == 4

    def test_out_of_scope_classes_return_none(self) -> None:
        assert map_external_class_name("pedestrian") is None
        assert map_external_class_name("bicycle") is None
        assert map_external_class_name("traffic light") is None
        assert map_external_class_name("dog") is None


class TestBoxSanitization:
    def test_empty_boxes(self) -> None:
        boxes = np.zeros((0, 5), dtype=np.float32)
        sanitized = sanitize_yolo_boxes(boxes)
        assert len(sanitized) == 0

    def test_clipping_boxes_exceeding_boundaries(self) -> None:
        # Box centered at 0.05, width 0.2 -> left edge is -0.05 (out of bounds)
        boxes = np.array(
            [
                [0.0, 0.05, 0.50, 0.20, 0.20],
                [1.0, 0.95, 0.50, 0.20, 0.20],  # right edge exceeds 1.0
            ],
            dtype=np.float32,
        )
        sanitized = sanitize_yolo_boxes(boxes)
        assert len(sanitized) == 2

        # In xyxy:
        # box 0 was [-0.05, 0.40, 0.15, 0.60] -> clipped to [0.0, 0.40, 0.15, 0.60]
        # new cx = 0.075, w = 0.15
        assert np.isclose(sanitized[0, 1], 0.075)
        assert np.isclose(sanitized[0, 3], 0.15)

    def test_dropping_degenerate_zero_area_boxes(self) -> None:
        boxes = np.array(
            [
                [0.0, 0.5, 0.5, 0.0, 0.2],  # zero width
                [1.0, 0.5, 0.5, 0.2, 0.0],  # zero height
                [2.0, 0.5, 0.5, 0.1, 0.1],  # valid
            ],
            dtype=np.float32,
        )
        sanitized = sanitize_yolo_boxes(boxes)
        assert len(sanitized) == 1
        assert sanitized[0, 0] == 2.0

    def test_filtering_invalid_class_ids(self) -> None:
        boxes = np.array(
            [
                [-1.0, 0.5, 0.5, 0.2, 0.2],  # negative class ID
                [5.0, 0.5, 0.5, 0.2, 0.2],   # out of range (>= 5)
                [10.0, 0.5, 0.5, 0.2, 0.2],  # far out of range
                [0.0, 0.5, 0.5, 0.2, 0.2],   # valid car
                [4.0, 0.5, 0.5, 0.2, 0.2],   # valid bus
            ],
            dtype=np.float32,
        )
        sanitized = sanitize_yolo_boxes(boxes)
        assert len(sanitized) == 2
        assert set(sanitized[:, 0].tolist()) == {0.0, 4.0}


class TestPerceptualHash:
    def test_identical_images_have_zero_hamming_distance(self) -> None:
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[20:80, 20:80] = 255
        h1 = compute_phash(img)
        h2 = compute_phash(img)

        assert h1.shape == (64,)
        dist = hamming_distance_matrix(h1[None, :], h2[None, :])
        assert dist[0, 0] == 0

    def test_slightly_altered_images_have_small_hamming_distance(self) -> None:
        img1 = np.zeros((120, 120, 3), dtype=np.uint8)
        img1[30:90, 30:90] = 200

        # Slightly shift brightness
        img2 = np.clip(img1.astype(np.int16) + 10, 0, 255).astype(np.uint8)

        h1 = compute_phash(img1)
        h2 = compute_phash(img2)
        dist = hamming_distance_matrix(h1[None, :], h2[None, :])[0, 0]
        assert dist <= 4

    def test_completely_different_images_have_large_hamming_distance(self) -> None:
        rng = np.random.default_rng(42)
        # Random noise texture
        img1 = rng.integers(0, 256, size=(120, 120, 3), dtype=np.uint8)

        # Concentric circles / structured geometric pattern
        img2 = np.zeros((120, 120, 3), dtype=np.uint8)
        y, x = np.ogrid[:120, :120]
        mask = ((x - 60) ** 2 + (y - 60) ** 2) < 40**2
        img2[mask] = 255

        h1 = compute_phash(img1)
        h2 = compute_phash(img2)
        dist = hamming_distance_matrix(h1[None, :], h2[None, :])[0, 0]
        assert dist > 10


class TestDataLeakageGuard:
    def test_valid_disjoint_splits_pass(self) -> None:
        split_scenes = {
            "train": {"ext_scene_03_highway", "ext_scene_04_urban"},
            "dev": {"scene_01_cctv"},
            "test": {"scene_02_gate"},
        }
        # Artificial distinct hashes
        h_train = np.zeros((10, 64), dtype=np.uint8)
        h_dev = np.ones((10, 64), dtype=np.uint8)
        h_test = np.zeros((10, 64), dtype=np.uint8)
        h_test[:, :32] = 1

        split_hashes = {"train": h_train, "dev": h_dev, "test": h_test}
        verify_no_leakage(split_scenes, split_hashes, min_cross_hamming=4)

    def test_scene_overlap_raises_value_error(self) -> None:
        split_scenes = {
            "train": {"scene_01_cctv", "ext_scene_03"},
            "dev": {"scene_01_cctv"},  # Leakage!
            "test": {"scene_02_gate"},
        }
        split_hashes = {
            "train": np.zeros((1, 64)),
            "dev": np.zeros((1, 64)),
            "test": np.zeros((1, 64)),
        }
        with pytest.raises(ValueError, match="Scene-level overlap"):
            verify_no_leakage(split_scenes, split_hashes)

    def test_perceptual_cross_leakage_raises_value_error(self) -> None:
        split_scenes = {
            "train": {"ext_scene_03"},
            "dev": {"scene_01_cctv"},
            "test": {"scene_02_gate"},
        }
        # Identical hash between train and dev -> Leakage!
        h = np.zeros((1, 64), dtype=np.uint8)
        split_hashes = {"train": h, "dev": h, "test": np.ones((1, 64), dtype=np.uint8)}
        with pytest.raises(ValueError, match="Perceptual near-duplicate"):
            verify_no_leakage(split_scenes, split_hashes, min_cross_hamming=4)


class TestCOCOBoxSizeClassification:
    def test_small_box(self) -> None:
        assert classify_coco_box_size(30.0 * 30.0) == "small"
        assert classify_coco_box_size(1023.0) == "small"

    def test_medium_box(self) -> None:
        assert classify_coco_box_size(1024.0) == "medium"
        assert classify_coco_box_size(50.0 * 50.0) == "medium"
        assert classify_coco_box_size(9100.0) == "medium"

    def test_large_box(self) -> None:
        assert classify_coco_box_size(96.0 * 96.0) == "large"
        assert classify_coco_box_size(150.0 * 150.0) == "large"


class TestSceneExtraction:
    def test_extract_scene_id(self) -> None:
        assert extract_scene_id("scene_01_cctv_frame_00044") == "scene_01_cctv"
        assert extract_scene_id("scene_02_gate_frame_01254") == "scene_02_gate"
        assert extract_scene_id("ext_scene_03_highway_frame_00001") == "ext_scene_03_highway"

    def test_filter_non_eval_scene_dirs_blocks_reserved_eval_scenes(
        self, tmp_path: Path
    ) -> None:
        s1 = tmp_path / "scene_01_cctv"
        s2 = tmp_path / "scene_03_highway"
        s1.mkdir()
        s2.mkdir()
        reserved = {"scene_01_cctv", "scene_02_gate"}

        with pytest.raises(ValueError, match="Data Leakage Guard"):
            filter_non_eval_scene_dirs([s1], reserved)

        allowed = filter_non_eval_scene_dirs([s1, s2], reserved)
        assert allowed == [s2]


class TestImageFileListing:
    def test_list_image_files_supports_jpg_jpeg_png(self, tmp_path: Path) -> None:
        (tmp_path / "frame_01.jpg").write_bytes(b"jpg")
        (tmp_path / "frame_02.jpeg").write_bytes(b"jpeg")
        (tmp_path / "frame_03.PNG").write_bytes(b"png")
        (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")

        files = list_image_files(tmp_path)
        names = [f.name for f in files]
        assert names == ["frame_01.jpg", "frame_02.jpeg", "frame_03.PNG"]


class TestPickupHeuristic:
    def test_truck_candidate_with_small_area_and_moderate_conf_becomes_pickup(self) -> None:
        # norm_w = 0.20, norm_h = 0.25 -> area = 0.05 (< 0.08), aspect ~ 1.42 with 16/9
        res = infer_pickup_candidate(
            target_cls=3,
            norm_w=0.20,
            norm_h=0.25,
            conf=0.55,
            img_aspect=16.0 / 9.0,
        )
        assert res == 2

    def test_large_truck_is_not_relabelled_as_pickup(self) -> None:
        # Large truck (norm_w = 0.40, norm_h = 0.40 -> area = 0.16 >= 0.08)
        res = infer_pickup_candidate(
            target_cls=3,
            norm_w=0.40,
            norm_h=0.40,
            conf=0.55,
            img_aspect=16.0 / 9.0,
        )
        assert res == 3

    def test_high_confidence_truck_is_not_relabelled_as_pickup(self) -> None:
        # Confident truck (conf = 0.85 >= 0.70)
        res = infer_pickup_candidate(
            target_cls=3,
            norm_w=0.20,
            norm_h=0.25,
            conf=0.85,
            img_aspect=16.0 / 9.0,
        )
        assert res == 3

    def test_prolonged_car_candidate_becomes_pickup(self) -> None:
        # Double-cab / open-bed car with wide aspect ratio
        res = infer_pickup_candidate(
            target_cls=0,
            norm_w=0.25,
            norm_h=0.22,
            conf=0.75,
            img_aspect=16.0 / 9.0,
        )
        assert res == 2

    def test_high_confidence_standard_car_remains_car(self) -> None:
        res = infer_pickup_candidate(
            target_cls=0,
            norm_w=0.25,
            norm_h=0.22,
            conf=0.92,
            img_aspect=16.0 / 9.0,
        )
        assert res == 0


