"""Module for Thai license plate corner ordering, perspective rectification, and quality gating.

Phase 3 / Week 8 Core ALPR geometry module (Issue #34 / W08-2 & Issue #35 / W08-3).
Provides:
- order_points: Robust 4-corner clockwise ordering [TL, TR, BR, BL]
- is_valid_quad: Convexity and minimum area verification
- warp_plate: Perspective transformation to standard rectified dimensions (240x110 px)
- find_plate_contour_corners: Tier 1 fallback using contour approximation (approxPolyDP)
- split_plate_bands: 2-line horizontal splitting (plate number vs province)
- compute_sharpness & is_blur: Quality gate using Variance of Laplacian
- rectify_plate: High-level orchestration returning RectifiedPlateResult
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np


@dataclass
class RectifiedPlateResult:
    """Structured result of license plate perspective rectification and band splitting."""

    rectified_image: np.ndarray  # (H, W, 3) BGR uint8, default (110, 240, 3)
    top_band: np.ndarray  # Top strip for plate number (e.g. 72x240 or 48x160)
    bottom_band: np.ndarray  # Bottom strip for province (e.g. 42x240)
    ordered_corners: np.ndarray  # (4, 2) float32 coordinates on original input [TL, TR, BR, BL]
    sharpness: float  # Variance of Laplacian score
    is_blurry: bool  # True if sharpness < blur_threshold
    method: Literal["keypoints", "contour_fallback", "bbox_fallback"]


def order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 planar points in clockwise order starting from top-left: [TL, TR, BR, BL].

    Robust against permutations, arbitrary input ordering, and rotation up to ±45 degrees.
    Algorithm:
    1. Compute centroid of the 4 points.
    2. Compute polar angle of each point relative to centroid to sort points in clockwise order.
    3. Identify the true top-left corner by finding the point minimizing (x + y).
    4. Roll the circular list so that top-left is at index 0.
    5. Aspect-ratio alignment: verify that width >= height. If rotated by 90 degrees due to
       ambiguity at steep angles, adjust so that the longer edge remains horizontal.

    Args:
        pts: Array of shape (4, 2) containing corner coordinates (x, y).

    Returns:
        Array of shape (4, 2) with dtype float32 ordered as [TL, TR, BR, BL].
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)

    # Step 1: Centroid
    cx, cy = np.mean(pts[:, 0]), np.mean(pts[:, 1])

    # Step 2: Polar angle relative to centroid
    # In image coordinates (x right, y down), standard polar angle is atan2(y - cy, x - cx)
    angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    # Sort points clockwise (increasing angle in image coords: right -> bottom -> left -> top)
    cw_indices = np.argsort(angles)
    sorted_pts = pts[cw_indices]

    # Step 3: Find top-left (closest to origin, i.e., min sum of x + y)
    sums = sorted_pts[:, 0] + sorted_pts[:, 1]
    tl_idx = int(np.argmin(sums))

    # Step 4: Roll array so top-left is at index 0
    ordered = np.roll(sorted_pts, -tl_idx, axis=0)

    # Validate clockwise orientation: vector TL->TR cross TL->BL must be positive in image coords
    v_tr = ordered[1] - ordered[0]
    v_bl = ordered[3] - ordered[0]
    cross = v_tr[0] * v_bl[1] - v_tr[1] * v_bl[0]
    if cross < 0:
        # If counter-clockwise, swap TR and BL
        ordered = ordered[[0, 3, 2, 1]]

    # Step 5: Check edge orientation and aspect ratio
    # Car license plates have aspect ratio ~2.2x (width >> height).
    # Motorcycle plates have aspect ratio ~0.8x (height / width ~ 1.25x).
    # If edge 0->1 is predominantly vertical (|dy| > |dx| and shorter) OR
    # width is severely shorter than height (len_top * 1.4 < len_left),
    # the clockwise ordering picked a vertical edge as top edge due to tilt.
    v_tr = ordered[1] - ordered[0]
    len_top = float(np.linalg.norm(ordered[1] - ordered[0]))
    len_left = float(np.linalg.norm(ordered[3] - ordered[0]))

    is_vertical_edge = abs(v_tr[1]) > abs(v_tr[0]) and len_top < len_left
    is_severe_aspect_inversion = len_top * 1.4 < len_left

    if is_vertical_edge or is_severe_aspect_inversion:
        cand1 = np.roll(ordered, -1, axis=0)
        cand2 = np.roll(ordered, 1, axis=0)
        mean_y1 = (cand1[0, 1] + cand1[1, 1]) / 2.0
        mean_y2 = (cand2[0, 1] + cand2[1, 1]) / 2.0
        ordered = cand1 if mean_y1 <= mean_y2 else cand2

    # Step 6: Ensure top edge points from left to right (x1 >= x0)
    if ordered[1, 0] < ordered[0, 0]:
        ordered = np.roll(ordered, 2, axis=0)

    return ordered.astype(np.float32)


def is_valid_quad(pts: np.ndarray, min_area: float = 100.0) -> bool:
    """Check if 4 points form a non-degenerate, strictly convex quadrilateral.

    Args:
        pts: Array of shape (4, 2) corner coordinates.
        min_area: Minimum acceptable quadrilateral area in square pixels.

    Returns:
        True if the quadrilateral is convex and has area >= min_area, False otherwise.
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)

    # 1. Area check using Shoelace formula
    x, y = pts[:, 0], pts[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    if area < min_area:
        return False

    # 2. Strict convexity check via vectorized cross-products of consecutive edge vectors
    edges = np.roll(pts, -1, axis=0) - pts
    e_next = np.roll(edges, -1, axis=0)
    cross_products = edges[:, 0] * e_next[:, 1] - edges[:, 1] * e_next[:, 0]

    all_positive = bool(np.all(cross_products > 1e-4))
    all_negative = bool(np.all(cross_products < -1e-4))
    return all_positive or all_negative


def warp_plate(
    image: np.ndarray,
    pts: np.ndarray,
    target_size: tuple[int, int] = (240, 110),
) -> np.ndarray:
    """Warp a quadrilateral license plate region into a standardized front-facing rectangle.

    Args:
        image: Source image of shape (H, W, 3) or (H, W) uint8.
        pts: 4 corner points (x, y) of the plate on the source image.
        target_size: Destination (width, height) tuple, default (240, 110).

    Returns:
        Warped license plate image of shape (target_height, target_width, C) uint8.
    """
    target_w, target_h = target_size
    ordered_src = order_points(pts)

    dst_pts = np.array(
        [
            [0.0, 0.0],
            [float(target_w - 1), 0.0],
            [float(target_w - 1), float(target_h - 1)],
            [0.0, float(target_h - 1)],
        ],
        dtype=np.float32,
    )

    m = cv2.getPerspectiveTransform(ordered_src, dst_pts)
    warped = cv2.warpPerspective(
        image,
        m,
        (target_w, target_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped


def find_plate_contour_corners(
    crop: np.ndarray,
    min_area_ratio: float = 0.10,
    max_area_ratio: float = 0.95,
) -> np.ndarray | None:
    """Fallback Tier 1: Detect 4 plate corners using adaptive thresholding
    and contour approximation (approxPolyDP).

    Args:
        crop: Crop containing the license plate candidate (H, W, C) uint8.
        min_area_ratio: Minimum contour area relative to crop area.
        max_area_ratio: Maximum contour area relative to crop area.

    Returns:
        (4, 2) corner points in crop coordinates if a valid 4-corner polygon is found, else None.
    """
    h, w = crop.shape[:2]
    crop_area = float(h * w)
    if crop_area < 50.0:
        return None

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    blurred = cv2.bilateralFilter(gray, 9, 75, 75)

    # Adaptive threshold + Morphological closing to seal plate border
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # Sort contours by area descending
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for cnt in contours[:5]:
        cnt_area = cv2.contourArea(cnt)
        ratio = cnt_area / crop_area
        if not (min_area_ratio <= ratio <= max_area_ratio):
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quad = approx.reshape(4, 2).astype(np.float32)
            if is_valid_quad(quad, min_area=crop_area * min_area_ratio):
                return quad

    return None


def split_plate_bands(
    rectified_plate: np.ndarray,
    top_ratio: tuple[float, float] = (0.0, 0.65),
    bottom_ratio: tuple[float, float] = (0.62, 1.0),
    top_size: tuple[int, int] | None = None,
    bottom_size: tuple[int, int] | None = None,
    horizontal_margin_ratio: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Split a rectified plate horizontally into top band (plate number) and bottom band (province).

    Features a small overlap (62% to 65% of height) to prevent clipping of Thai vowels / tone marks.

    Args:
        rectified_plate: Rectified plate image (H, W, 3) or (H, W).
        top_ratio: (start_y_ratio, end_y_ratio) for top band, default (0.0, 0.65).
        bottom_ratio: (start_y_ratio, end_y_ratio) for bottom band, default (0.62, 1.0).
        top_size: Optional (width, height) to resize top band (e.g. (160, 48) for CRNN).
        bottom_size: Optional (width, height) to resize bottom band.

    Returns:
        Tuple of (top_band, bottom_band) images.
    """
    h, w = rectified_plate.shape[:2]
    y1_top = int(round(h * top_ratio[0]))
    y2_top = max(y1_top + 1, int(round(h * top_ratio[1])))
    y1_bot = int(round(h * bottom_ratio[0]))
    y2_bot = max(y1_bot + 1, int(round(h * bottom_ratio[1])))

    if horizontal_margin_ratio > 0.0:
        x1 = int(round(w * horizontal_margin_ratio))
        x2 = max(x1 + 1, int(round(w * (1.0 - horizontal_margin_ratio))))
    else:
        x1, x2 = 0, w

    top_band = rectified_plate[y1_top:y2_top, x1:x2]
    bottom_band = rectified_plate[y1_bot:y2_bot, x1:x2]

    if top_size is not None and top_size[0] > 0 and top_size[1] > 0:
        top_band = cv2.resize(top_band, top_size, interpolation=cv2.INTER_LINEAR)

    if bottom_size is not None and bottom_size[0] > 0 and bottom_size[1] > 0:
        bottom_band = cv2.resize(bottom_band, bottom_size, interpolation=cv2.INTER_LINEAR)

    return top_band, bottom_band


def compute_sharpness(image: np.ndarray) -> float:
    """Compute the image sharpness using the Variance of Laplacian metric.

    Args:
        image: Input image (H, W, 3) BGR or (H, W) grayscale uint8.

    Returns:
        Variance of Laplacian score (float >= 0.0). Higher values indicate sharper images.
    """
    if image is None or image.size == 0:
        return 0.0

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(laplacian.var())


def is_blur(image: np.ndarray, threshold: float = 100.0) -> bool:
    """Quality gate: check if image is blurry based on sharpness score threshold.

    Args:
        image: Input image uint8.
        threshold: Variance of Laplacian threshold (default 100.0).

    Returns:
        True if sharpness < threshold (blurry), False otherwise (sharp enough).
    """
    return compute_sharpness(image) < threshold


def rectify_plate(
    image: np.ndarray,
    keypoints: np.ndarray | None = None,
    bbox: np.ndarray | None = None,
    target_size: tuple[int, int] = (240, 110),
    kpt_conf_thr: float = 0.5,
    blur_thr: float = 100.0,
    top_size: tuple[int, int] | None = None,
    bottom_size: tuple[int, int] | None = None,
    horizontal_margin_ratio: float = 0.0,
) -> RectifiedPlateResult:
    """Orchestrate 4-point keypoint rectification with two-tier fallback and quality gating.

    Strategy:
    1. Primary (Keypoints): If 4 keypoints exist, all have conf >= kpt_conf_thr, and form
       a valid convex quadrilateral with sufficient area -> order points & warp.
    2. Fallback Tier 1 (Contour): If keypoints are weak or invalid, crop using bbox and search
       for a 4-point convex contour via find_plate_contour_corners -> order points & warp.
    3. Fallback Tier 2 (BBox): Use 4 corners of axis-aligned bbox (or full image bounds) -> warp.
    4. Compute sharpness and perform 2-line horizontal band splitting.

    Args:
        image: Full image or vehicle crop (H, W, 3) BGR uint8.
        keypoints: Optional array of shape (4, 2) or (4, 3) [x, y, conf].
        bbox: Optional array of shape (4,) [x1, y1, x2, y2].
        target_size: Destination rectified plate size (width, height), default (240, 110).
        kpt_conf_thr: Confidence threshold for keypoints (default 0.5).
        blur_thr: Sharpness threshold for blur check (default 100.0).
        top_size: Optional resize target for top band.
        bottom_size: Optional resize target for bottom band.

    Returns:
        RectifiedPlateResult with rectified image, top/bottom bands, corners, sharpness, and method.
    """
    img_h, img_w = image.shape[:2]
    chosen_pts: np.ndarray | None = None
    method: Literal["keypoints", "contour_fallback", "bbox_fallback"] = "bbox_fallback"

    # --- Step 1: Check Keypoints ---
    if keypoints is not None:
        kpts_arr = np.asarray(keypoints, dtype=np.float32)
        if kpts_arr.shape == (4, 3):
            confs = kpts_arr[:, 2]
            xy = kpts_arr[:, :2]
            if np.all(confs >= kpt_conf_thr) and is_valid_quad(xy, min_area=100.0):
                chosen_pts = xy
                method = "keypoints"
        elif kpts_arr.shape == (4, 2):
            if is_valid_quad(kpts_arr, min_area=100.0):
                chosen_pts = kpts_arr
                method = "keypoints"

    # --- Step 2: Fallback Tier 1 (Contour search within bbox) ---
    if chosen_pts is None and bbox is not None:
        b = np.asarray(bbox, dtype=np.float32).reshape(-1)
        if len(b) >= 4:
            x1 = max(0, int(round(b[0])))
            y1 = max(0, int(round(b[1])))
            x2 = min(img_w, int(round(b[2])))
            y2 = min(img_h, int(round(b[3])))
            if x2 > x1 and y2 > y1:
                crop = image[y1:y2, x1:x2]
                cnt_quad = find_plate_contour_corners(crop)
                if cnt_quad is not None:
                    # Offset contour coordinates back to original image coordinate space
                    cnt_quad[:, 0] += x1
                    cnt_quad[:, 1] += y1
                    if is_valid_quad(cnt_quad, min_area=100.0):
                        chosen_pts = cnt_quad
                        method = "contour_fallback"

    # --- Step 3: Fallback Tier 2 (Axis-aligned BBox 4 corners) ---
    if chosen_pts is None:
        if bbox is not None and len(bbox) >= 4:
            b = np.asarray(bbox, dtype=np.float32).reshape(-1)
            x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
            # Clamp to image bounds
            x1 = max(0.0, min(x1, float(img_w - 1)))
            y1 = max(0.0, min(y1, float(img_h - 1)))
            x2 = max(x1 + 1.0, min(x2, float(img_w)))
            y2 = max(y1 + 1.0, min(y2, float(img_h)))
        else:
            x1, y1, x2, y2 = 0.0, 0.0, float(img_w), float(img_h)

        chosen_pts = np.array(
            [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
            dtype=np.float32,
        )
        method = "bbox_fallback"

    # --- Step 4: Rectify and Post-process ---
    ordered_corners = order_points(chosen_pts)
    rectified = warp_plate(image, ordered_corners, target_size=target_size)
    sharpness = compute_sharpness(rectified)
    blurry = sharpness < blur_thr
    top_band, bottom_band = split_plate_bands(
        rectified,
        top_size=top_size,
        bottom_size=bottom_size,
        horizontal_margin_ratio=horizontal_margin_ratio,
    )

    return RectifiedPlateResult(
        rectified_image=rectified,
        top_band=top_band,
        bottom_band=bottom_band,
        ordered_corners=ordered_corners,
        sharpness=sharpness,
        is_blurry=blurry,
        method=method,
    )
