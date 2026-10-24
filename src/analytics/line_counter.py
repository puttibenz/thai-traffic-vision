"""LineCounter implementation for traffic flow analytics (Issue #27 / W07-2).

Computes:
- Segment Intersection between bottom-center anchor trajectory and counting lines
- 2D Cross Product for direction determination (inbound / outbound)
- Hysteresis Deadband to prevent jitter-based double counting
- Per-line, per-direction, per-class aggregated vehicle counts
- Majority class voting over track history
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.tracking.sort import Track

TARGET_CLASSES = ["car", "motorcycle", "pickup", "truck", "bus"]


def bbox_bottom_center(bbox_xyxy: np.ndarray | list[float]) -> tuple[float, float]:
    """Calculate bottom-center ground contact anchor ( (x1 + x2)/2, y2 )."""
    x1, _, x2, y2 = bbox_xyxy[:4]
    return float((x1 + x2) / 2.0), float(y2)


def cross_product_2d(ox: float, oy: float, ax: float, ay: float, bx: float, by: float) -> float:
    """Compute 2D cross product of vector OA and OB: (ax - ox)*(by - oy) - (ay - oy)*(bx - ox)."""
    return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox)


def signed_distance_to_line(
    px: float, py: float, x1: float, y1: float, x2: float, y2: float
) -> float:
    """Compute signed perpendicular distance from point P to directed line segment P1->P2."""
    dx = x2 - x1
    dy = y2 - y1
    line_len = np.hypot(dx, dy)
    if line_len < 1e-6:
        return 0.0
    # Cross product (P1->P2) x (P1->P) / len
    cross = (dx * (py - y1)) - (dy * (px - x1))
    return float(cross / line_len)


def segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    """Check if line segment p1-p2 and q1-q2 intersect strictly or at boundaries."""
    p1x, p1y = p1
    p2x, p2y = p2
    q1x, q1y = q1
    q2x, q2y = q2

    d1 = cross_product_2d(p1x, p1y, p2x, p2y, q1x, q1y)
    d2 = cross_product_2d(p1x, p1y, p2x, p2y, q2x, q2y)
    d3 = cross_product_2d(q1x, q1y, q2x, q2y, p1x, p1y)
    d4 = cross_product_2d(q1x, q1y, q2x, q2y, p2x, p2y)

    # General case: straddle each other
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    ):
        return True

    # Check collinear / touching boundary cases
    def on_segment(px: float, py: float, qx: float, qy: float, rx: float, ry: float) -> bool:
        return min(px, rx) <= qx <= max(px, rx) and min(py, ry) <= qy <= max(py, ry)

    eps = 1e-6
    if abs(d1) < eps and on_segment(p1x, p1y, q1x, q1y, p2x, p2y):
        return True
    if abs(d2) < eps and on_segment(p1x, p1y, q2x, q2y, p2x, p2y):
        return True
    if abs(d3) < eps and on_segment(q1x, q1y, p1x, p1y, q2x, q2y):
        return True
    if abs(d4) < eps and on_segment(q1x, q1y, p2x, p2y, q2x, q2y):
        return True

    return False


@dataclass
class CountingLine:
    """Counting line specification."""

    line_id: str
    p1: tuple[float, float]
    p2: tuple[float, float]
    hysteresis_px: float = 8.0
    inbound_direction: str = "downward"  # or based on cross product sign


@dataclass
class CrossingEvent:
    """Vehicle line crossing event record."""

    track_id: int
    class_id: int
    class_name: str
    line_id: str
    direction: str  # "inbound" or "outbound"
    frame_idx: int
    timestamp_sec: float
    intersection_pt: tuple[float, float]


class LineCounter:
    """Manages multi-line vehicle counting and direction classification."""

    def __init__(
        self,
        lines: list[CountingLine | dict[str, Any]],
        class_names: list[str] | None = None,
    ) -> None:
        self.class_names = class_names if class_names is not None else TARGET_CLASSES
        self.lines: dict[str, CountingLine] = {}

        for l_item in lines:
            if isinstance(l_item, CountingLine):
                self.lines[l_item.line_id] = l_item
            else:
                self.lines[l_item["line_id"]] = CountingLine(
                    line_id=l_item["line_id"],
                    p1=(float(l_item["p1"][0]), float(l_item["p1"][1])),
                    p2=(float(l_item["p2"][0]), float(l_item["p2"][1])),
                    hysteresis_px=float(l_item.get("hysteresis_px", 8.0)),
                    inbound_direction=l_item.get("inbound_direction", "downward"),
                )

        # Track trajectory & voting history
        self.track_anchors: dict[int, list[tuple[float, float]]] = {}
        self.track_classes: dict[int, list[int]] = {}

        # Set of counted keys: (line_id, track_id) to prevent jitter bouncing
        self.counted_tracks_per_line: dict[str, dict[int, str]] = {lid: {} for lid in self.lines}

        # Cumulative counts: line_id -> direction -> class_name -> count
        self.counts: dict[str, dict[str, dict[str, int]]] = {
            lid: {
                "inbound": {c: 0 for c in self.class_names},
                "outbound": {c: 0 for c in self.class_names},
            }
            for lid in self.lines
        }

    def reset(self) -> None:
        """Reset internal state, history, and counts."""
        self.track_anchors.clear()
        self.track_classes.clear()
        for lid in self.counted_tracks_per_line:
            self.counted_tracks_per_line[lid].clear()
        for lid in self.counts:
            for d in ("inbound", "outbound"):
                for c in self.class_names:
                    self.counts[lid][d][c] = 0

    def update(
        self,
        tracks: list[Track],
        frame_idx: int,
        fps: float = 30.0,
    ) -> list[CrossingEvent]:
        """Process tracks in current frame and return new line crossing events."""
        events: list[CrossingEvent] = []
        active_ids = set()

        for trk in tracks:
            tid = trk.track_id
            active_ids.add(tid)
            curr_box = trk.to_xyxy()
            curr_anchor = bbox_bottom_center(curr_box)

            # Record class voting
            if tid not in self.track_classes:
                self.track_classes[tid] = []
            self.track_classes[tid].append(trk.class_id)

            if tid not in self.track_anchors:
                self.track_anchors[tid] = [curr_anchor]
                continue

            prev_anchor = self.track_anchors[tid][-1]
            self.track_anchors[tid].append(curr_anchor)

            # Check crossing for all lines
            for lid, line in self.lines.items():
                # Check segment intersection between motion vector and counting line
                if segments_intersect(line.p1, line.p2, prev_anchor, curr_anchor):
                    # Check signed perpendicular distance for hysteresis deadband
                    d_curr = signed_distance_to_line(
                        curr_anchor[0],
                        curr_anchor[1],
                        line.p1[0],
                        line.p1[1],
                        line.p2[0],
                        line.p2[1],
                    )

                    # Determine direction based on sign of cross product (P1->P2) x motion
                    # If motion is downwards/forward relative to line vector
                    cross = cross_product_2d(
                        line.p1[0],
                        line.p1[1],
                        line.p2[0],
                        line.p2[1],
                        curr_anchor[0],
                        curr_anchor[1],
                    )
                    direction = "inbound" if cross >= 0 else "outbound"

                    # Anti-double count: check if already counted for this line
                    if tid not in self.counted_tracks_per_line[lid]:
                        first_anchor = self.track_anchors[tid][0]
                        d_first = signed_distance_to_line(
                            first_anchor[0],
                            first_anchor[1],
                            line.p1[0],
                            line.p1[1],
                            line.p2[0],
                            line.p2[1],
                        )
                        total_displacement = np.hypot(
                            curr_anchor[0] - first_anchor[0], curr_anchor[1] - first_anchor[1]
                        )
                        # Ensure trajectory spans sufficient distance across the line
                        if (
                            total_displacement >= line.hysteresis_px * 0.5
                            or abs(d_curr - d_first) >= line.hysteresis_px * 0.5
                            or abs(d_curr) >= line.hysteresis_px * 0.25
                        ):
                            # Majority class voting
                            c_counter = Counter(self.track_classes[tid])
                            majority_cls_id = c_counter.most_common(1)[0][0]
                            cls_name = (
                                self.class_names[majority_cls_id]
                                if 0 <= majority_cls_id < len(self.class_names)
                                else "unknown"
                            )

                            self.counted_tracks_per_line[lid][tid] = direction
                            self.counts[lid][direction][cls_name] += 1

                            evt = CrossingEvent(
                                track_id=tid,
                                class_id=majority_cls_id,
                                class_name=cls_name,
                                line_id=lid,
                                direction=direction,
                                frame_idx=frame_idx,
                                timestamp_sec=float(frame_idx / max(fps, 1e-4)),
                                intersection_pt=curr_anchor,
                            )
                            events.append(evt)

        # Cleanup memory for tracks not seen recently (prevent unbounded growth)
        if frame_idx % 100 == 0:
            all_known = list(self.track_anchors.keys())
            for tid in all_known:
                if tid not in active_ids and len(self.track_anchors[tid]) > 60:
                    del self.track_anchors[tid]
                    if tid in self.track_classes:
                        del self.track_classes[tid]

        return events

    def get_counts(self) -> dict[str, dict[str, dict[str, int]]]:
        """Return cumulative counts dict."""
        return self.counts
