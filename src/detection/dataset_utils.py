"""Dataset utility functions for data preparation, class mapping, and leakage checking.

Supports 5 target classes from DEC-002/DEC-004:
0: car, 1: motorcycle, 2: pickup, 3: truck, 4: bus.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

TARGET_CLASSES = ["car", "motorcycle", "pickup", "truck", "bus"]
VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# External class name synonym dictionary -> Target class ID
CLASS_MAPPING_SYNONYMS: dict[str, int] = {
    # 0: car
    "car": 0,
    "cars": 0,
    "sedan": 0,
    "suv": 0,
    "ppv": 0,
    "van": 0,
    "passenger van": 0,
    "passenger_car": 0,
    "passenger car": 0,
    "taxi": 0,
    "automobile": 0,
    "vehicle": 0,
    # 1: motorcycle
    "motorcycle": 1,
    "motorcycles": 1,
    "motorbike": 1,
    "bike": 1,
    "scooter": 1,
    "tuk-tuk": 1,
    "tuktuk": 1,
    "tricycle": 1,
    "rider": 1,
    # 2: pickup
    "pickup": 2,
    "pickups": 2,
    "pickup truck": 2,
    "pick-up": 2,
    "pick up": 2,
    "light_truck": 2,
    "light truck": 2,
    "songthaew": 2,
    "two-row truck": 2,
    "isuzu dmax": 2,
    "toyota hilux": 2,
    # 3: truck
    "truck": 3,
    "trucks": 3,
    "lorry": 3,
    "heavy truck": 3,
    "heavy_truck": 3,
    "medium truck": 3,
    "medium_truck": 3,
    "trailer": 3,
    "semi-trailer": 3,
    "semi_trailer": 3,
    "semi trailer": 3,
    "full_trailer": 3,
    "full trailer": 3,
    "mixer": 3,
    "cement mixer": 3,
    "tanker": 3,
    # 4: bus
    "bus": 4,
    "buses": 4,
    "heavy_bus": 4,
    "heavy bus": 4,
    "medium_bus": 4,
    "medium bus": 4,
    "light_bus": 4,
    "light bus": 4,
    "minibus": 4,
    "coach": 4,
    "tour bus": 4,
}


# COCO class IDs to target class IDs mapping
COCO_TO_TARGET = {
    2: 0,  # car -> car
    3: 1,  # motorcycle -> motorcycle
    7: 3,  # truck -> truck
    5: 4,  # bus -> bus
}


def infer_pickup_candidate(
    target_cls: int,
    norm_w: float,
    norm_h: float,
    conf: float,
    img_aspect: float = 16.0 / 9.0,
) -> int:
    """Heuristic assist to identify pickup candidates from COCO car/truck detections.

    Thai pickups often have:
    - Moderate aspect ratio (width/height ~ 1.1 to 2.2 in perspective)
    - Classified as COCO 'truck' (7) with moderate confidence (< 0.70) and small area (< 0.08),
      OR classified as COCO 'car' (2) with high aspect ratio (carrying beds/cab).

    Args:
        target_cls: Initial target class ID (0: car, 3: truck).
        norm_w: Normalized width in [0, 1].
        norm_h: Normalized height in [0, 1].
        conf: Model prediction confidence.
        img_aspect: Image aspect ratio (width / height).

    Returns:
        Updated target class ID (2 for pickup, or unchanged).
    """
    aspect = (norm_w * img_aspect) / max(norm_h, 1e-4)
    norm_area = norm_w * norm_h

    if target_cls == 3:  # truck
        if norm_area < 0.08 and conf < 0.70 and 0.9 <= aspect <= 2.6:
            return 2
    elif target_cls == 0:  # car
        if norm_area > 0.04 and 1.4 <= aspect <= 2.5 and conf < 0.85:
            return 2

    return target_cls


def map_external_class_name(raw_name: str) -> int | None:
    """Map external annotation class name to 5-class target ID.

    Args:
        raw_name: String class label from external dataset (e.g. 'sedan', 'pick-up').

    Returns:
        Integer class ID in [0, 4] if recognized, or None if the class is ignored/out-of-scope.
    """
    clean_name = raw_name.strip().lower()
    return CLASS_MAPPING_SYNONYMS.get(clean_name, None)


def sanitize_yolo_boxes(
    boxes: np.ndarray,
    min_norm_size: float = 1e-4,
) -> np.ndarray:
    """Sanitize and clip YOLO normalized bounding boxes [cls, cx, cy, w, h].

    Clips box coordinates to stay strictly inside [0.0, 1.0], filters out
    zero-area or degenerate boxes, and ensures valid class IDs.

    Args:
        boxes: Array of shape (N, 5) with [class_id, cx, cy, w, h] normalized in [0, 1].
        min_norm_size: Minimum normalized width and height threshold.

    Returns:
        Array of shape (M, 5) of valid, clipped boxes.
    """
    if len(boxes) == 0:
        return np.zeros((0, 5), dtype=np.float32)

    boxes = np.asarray(boxes, dtype=np.float32)
    cls_ids = boxes[:, 0:1]
    cx = boxes[:, 1]
    cy = boxes[:, 2]
    w = boxes[:, 3]
    h = boxes[:, 4]

    # Convert to xyxy for safe clipping
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0

    # Clip to normalized image bounds [0.0, 1.0]
    x1_clipped = np.clip(x1, 0.0, 1.0)
    y1_clipped = np.clip(y1, 0.0, 1.0)
    x2_clipped = np.clip(x2, 0.0, 1.0)
    y2_clipped = np.clip(y2, 0.0, 1.0)

    # Recompute width and height after clipping
    w_clipped = x2_clipped - x1_clipped
    h_clipped = y2_clipped - y1_clipped
    cx_clipped = (x1_clipped + x2_clipped) / 2.0
    cy_clipped = (y1_clipped + y2_clipped) / 2.0

    # Ensure class ID is an integer within valid target class range [0, len(TARGET_CLASSES)-1]
    cls_col = cls_ids[:, 0]
    valid_cls = (
        (cls_col >= 0.0)
        & (cls_col < float(len(TARGET_CLASSES)))
        & np.isclose(cls_col, np.round(cls_col))
    )

    valid_mask = valid_cls & (w_clipped >= min_norm_size) & (h_clipped >= min_norm_size)

    if not np.any(valid_mask):
        return np.zeros((0, 5), dtype=np.float32)

    sanitized = np.stack(
        [
            np.round(cls_col[valid_mask]),
            cx_clipped[valid_mask],
            cy_clipped[valid_mask],
            w_clipped[valid_mask],
            h_clipped[valid_mask],
        ],
        axis=1,
    )
    return sanitized.astype(np.float32)


def compute_phash(
    image_bgr: np.ndarray,
    hash_size: int = 8,
    highfreq_factor: int = 4,
) -> np.ndarray:
    """Compute 64-bit 2D Discrete Cosine Transform (DCT) Perceptual Hash (pHash).

    Excludes the DC component (average illumination at [0, 0]) when computing
    the median threshold over AC coefficients for pure structural invariance.

    Args:
        image_bgr: Input image in OpenCV BGR format.
        hash_size: Output grid side (default 8 -> 8x8 = 64-bit hash).
        highfreq_factor: Frequency sampling factor (default 4 -> resize to 32x32).

    Returns:
        1D uint8 array of shape (hash_size * hash_size,) consisting of 0s and 1s.
    """
    if image_bgr is None or image_bgr.size == 0:
        return np.zeros((hash_size * hash_size,), dtype=np.uint8)

    # 1. Convert to grayscale and resize to (32, 32)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    img_size = hash_size * highfreq_factor
    resized = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA)

    # 2. 2D Discrete Cosine Transform
    dct = cv2.dct(np.float32(resized))

    # 3. Extract 64 lowest-frequency AC coefficients (skipping DC term at [0, 0])
    # Using (hash_size + 1) x (hash_size + 1) top-left grid to obtain 64 AC components
    grid_size = hash_size + 1
    dct_lowfreq = dct[:grid_size, :grid_size].flatten()
    ac_64 = dct_lowfreq[1 : hash_size * hash_size + 1]

    # 4. Compare AC coefficients against their median (100% pure AC structural hash)
    med = np.median(ac_64) if len(ac_64) > 0 else 0.0
    phash_matrix = (ac_64 > med).astype(np.uint8)

    return phash_matrix.flatten()


def hamming_distance_matrix(hashes_a: np.ndarray, hashes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise Hamming distance matrix between two sets of boolean/bit hashes.

    Vectorized implementation with NumPy broadcasting.

    Args:
        hashes_a: Array of shape (N, D) of bit values (0 or 1).
        hashes_b: Array of shape (M, D) of bit values (0 or 1).

    Returns:
        Hamming distance matrix of shape (N, M) with integer distances in [0, D].
    """
    if len(hashes_a) == 0 or len(hashes_b) == 0:
        return np.zeros((len(hashes_a), len(hashes_b)), dtype=np.int32)

    diff = hashes_a[:, None, :] != hashes_b[None, :, :]
    return np.count_nonzero(diff, axis=-1).astype(np.int32)


def verify_no_leakage(
    split_scenes: dict[str, set[str]],
    split_hashes: dict[str, np.ndarray],
    min_cross_hamming: int = 4,
) -> None:
    """Verify that there is strictly zero Data Leakage across dataset splits.

    Checks:
    1. Scene-level split: split_scenes must be completely disjoint.
    2. Perceptual cross-leakage: No pair of images across distinct splits can have
       a pHash Hamming distance <= min_cross_hamming.

    Raises:
        ValueError: If scene overlap or perceptual cross-leakage is detected.
    """
    splits = list(split_scenes.keys())

    # 1. Check Scene-level disjointness
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1, s2 = splits[i], splits[j]
            overlap = split_scenes[s1].intersection(split_scenes[s2])
            if overlap:
                raise ValueError(
                    f"Data Leakage detected! Scene-level overlap between '{s1}' and '{s2}': "
                    f"{overlap}. Scenes must be strictly disjoint across splits."
                )

    # 2. Check Perceptual similarity across splits
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1, s2 = splits[i], splits[j]
            h1 = split_hashes.get(s1, np.zeros((0, 64), dtype=np.uint8))
            h2 = split_hashes.get(s2, np.zeros((0, 64), dtype=np.uint8))

            if len(h1) == 0 or len(h2) == 0:
                continue

            dist_matrix = hamming_distance_matrix(h1, h2)
            min_dist = int(np.min(dist_matrix))

            if min_dist <= min_cross_hamming:
                min_idx = np.unravel_index(np.argmin(dist_matrix), dist_matrix.shape)
                raise ValueError(
                    f"Data Leakage detected! Perceptual near-duplicate found between "
                    f"'{s1}' (idx {min_idx[0]}) and '{s2}' (idx {min_idx[1]}) "
                    f"with pHash Hamming distance {min_dist} <= {min_cross_hamming}."
                )


def list_image_files(images_dir: Path) -> list[Path]:
    """List all valid image files (.jpg, .jpeg, .png) in a directory, sorted by name."""
    if not images_dir.exists():
        return []
    return sorted(
        p
        for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTENSIONS
    )


def filter_non_eval_scene_dirs(
    scene_dirs: list[Path],
    reserved_eval_scenes: set[str],
) -> list[Path]:
    """Filter candidate scene directories, rejecting any scene reserved for dev/test.

    Raises:
        ValueError: If all candidate scene_dirs belong to reserved eval scenes.
    """
    allowed = [d for d in scene_dirs if d.name not in reserved_eval_scenes]
    if scene_dirs and not allowed:
        blocked = [d.name for d in scene_dirs]
        raise ValueError(
            f"Data Leakage Guard: Cannot extract training frames from reserved eval scenes "
            f"{blocked} (reserved: {sorted(reserved_eval_scenes)}). "
            f"Provide a separate Roboflow dataset (--roboflow-dir) or new non-eval video scenes."
        )
    return allowed


def extract_scene_id(filename: str) -> str:
    """Extract scene identifier from a standardized filename."""
    parts = filename.split("_frame_")
    if len(parts) == 2:
        return parts[0]
    return "_".join(filename.split("_")[:2])


def classify_coco_box_size(area_px: float) -> str:
    """Classify bounding box area into COCO standard size categories.

    COCO Definitions:
    - Small: area < 32^2 px (1024 px^2)
    - Medium: 32^2 <= area < 96^2 px (1024 <= area < 9216 px^2)
    - Large: area >= 96^2 px (9216 px^2)

    Args:
        area_px: Bounding box area in square pixels.

    Returns:
        One of 'small', 'medium', or 'large'.
    """
    if area_px < 32.0 * 32.0:
        return "small"
    elif area_px < 96.0 * 96.0:
        return "medium"
    return "large"
