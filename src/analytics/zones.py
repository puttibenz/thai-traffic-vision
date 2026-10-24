"""Zone monitoring and dwell time alerting module (Issue #28 / W07-3).

Computes:
- Point-in-Polygon geometric verification using cv2.pointPolygonTest
- Vehicle dwell time tracking per zone (frame_idx / fps)
- Stopped/slow vehicle detection via m/s or px/s speed thresholds
- Grace period tolerance to mitigate edge flicker
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from src.analytics.line_counter import bbox_bottom_center
from src.tracking.sort import Track


def point_in_polygon(pt: tuple[float, float], polygon: np.ndarray) -> bool:
    """Check if point (x, y) is inside or on the boundary of polygon (M, 2)."""
    poly_arr = np.array(polygon, dtype=np.float32).reshape((-1, 1, 2))
    # measureDist=False: returns +1 (inside), 0 (on edge), -1 (outside)
    dist = cv2.pointPolygonTest(poly_arr, (float(pt[0]), float(pt[1])), measureDist=False)
    return dist >= 0


@dataclass
class PolygonZone:
    """Polygon zone specification."""

    zone_id: str
    polygon: np.ndarray  # Shape (M, 2)
    max_dwell_sec: float = 5.0
    max_speed_mps: float = 1.5  # m/s threshold if speed is provided
    max_speed_px_s: float = 25.0  # px/s threshold fallback
    grace_frames: int = 5


@dataclass
class ZoneAlert:
    """Vehicle stopped / prolonged dwell alert record."""

    zone_id: str
    track_id: int
    class_id: int
    dwell_time_sec: float
    speed_val: float  # either km/h or px/s
    frame_idx: int
    anchor_pt: tuple[float, float]


@dataclass
class _TrackZoneState:
    """Internal state tracking vehicle within a zone."""

    entry_frame: int
    last_seen_frame: int
    accumulated_frames: int = 0
    missed_frames: int = 0
    alerted: bool = False
    anchor_history: list[tuple[float, float]] = field(default_factory=list)


class ZoneMonitor:
    """Monitors multiple polygon zones for prolonged dwell and stopped vehicles."""

    def __init__(self, zones: list[PolygonZone | dict[str, Any]]) -> None:
        self.zones: dict[str, PolygonZone] = {}
        for z in zones:
            if isinstance(z, PolygonZone):
                self.zones[z.zone_id] = z
            else:
                poly = np.array(z["polygon"], dtype=np.float32)
                self.zones[z["zone_id"]] = PolygonZone(
                    zone_id=z["zone_id"],
                    polygon=poly,
                    max_dwell_sec=float(z.get("max_dwell_sec", 5.0)),
                    max_speed_mps=float(z.get("max_speed_mps", 1.5)),
                    max_speed_px_s=float(z.get("max_speed_px_s", 25.0)),
                    grace_frames=int(z.get("grace_frames", 5)),
                )

        # State tracking: zone_id -> track_id -> _TrackZoneState
        self.track_states: dict[str, dict[int, _TrackZoneState]] = {zid: {} for zid in self.zones}

    def reset(self) -> None:
        """Reset all internal tracking states."""
        for zid in self.track_states:
            self.track_states[zid].clear()

    def update(
        self,
        tracks: list[Track],
        frame_idx: int,
        fps: float = 30.0,
        speeds_kmh: dict[int, float] | None = None,
    ) -> list[ZoneAlert]:
        """Update zones with active tracks and return alerts for qualifying vehicles."""
        alerts: list[ZoneAlert] = []
        active_track_ids = {trk.track_id for trk in tracks}
        tracks_by_id = {trk.track_id: trk for trk in tracks}

        for zid, zone in self.zones.items():
            state_dict = self.track_states[zid]
            present_in_zone: set[int] = set()

            for trk in tracks:
                tid = trk.track_id
                anchor = bbox_bottom_center(trk.to_xyxy())

                if point_in_polygon(anchor, zone.polygon):
                    present_in_zone.add(tid)
                    if tid not in state_dict:
                        state_dict[tid] = _TrackZoneState(
                            entry_frame=frame_idx,
                            last_seen_frame=frame_idx,
                            accumulated_frames=1,
                            missed_frames=0,
                            alerted=False,
                            anchor_history=[anchor],
                        )
                    else:
                        st = state_dict[tid]
                        st.last_seen_frame = frame_idx
                        st.accumulated_frames += 1
                        st.missed_frames = 0
                        st.anchor_history.append(anchor)

            # Process state transitions & grace periods
            all_tracked_ids = list(state_dict.keys())
            for tid in all_tracked_ids:
                st = state_dict[tid]
                if tid not in present_in_zone:
                    st.missed_frames += 1
                    # If vehicle disappeared or left zone beyond grace frames, remove
                    if st.missed_frames > zone.grace_frames or tid not in active_track_ids:
                        del state_dict[tid]
                        continue

                # Check dwell and stationary condition
                dwell_sec = st.accumulated_frames / max(fps, 1e-4)
                if dwell_sec >= zone.max_dwell_sec and not st.alerted:
                    # Check speed criteria
                    is_stopped = False
                    reported_speed = 0.0

                    if speeds_kmh is not None and tid in speeds_kmh:
                        spd_kmh = speeds_kmh[tid]
                        spd_mps = spd_kmh / 3.6
                        reported_speed = spd_kmh
                        if spd_mps <= zone.max_speed_mps:
                            is_stopped = True
                    else:
                        # Fallback to pixel displacement over history
                        if len(st.anchor_history) >= 2:
                            pts = np.array(
                                st.anchor_history[-min(len(st.anchor_history), int(fps)) :]
                            )
                            total_disp = float(
                                np.sum(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])))
                            )
                            time_span = len(pts) / max(fps, 1e-4)
                            px_s = total_disp / max(time_span, 1e-4)
                            reported_speed = px_s
                            if px_s <= zone.max_speed_px_s:
                                is_stopped = True
                        else:
                            is_stopped = True

                    if is_stopped:
                        st.alerted = True
                        trk_obj = tracks_by_id.get(tid)
                        cls_id = trk_obj.class_id if trk_obj is not None else 0
                        anchor = st.anchor_history[-1] if st.anchor_history else (0.0, 0.0)

                        alert = ZoneAlert(
                            zone_id=zid,
                            track_id=tid,
                            class_id=cls_id,
                            dwell_time_sec=float(dwell_sec),
                            speed_val=float(reported_speed),
                            frame_idx=frame_idx,
                            anchor_pt=anchor,
                        )
                        alerts.append(alert)

        return alerts
