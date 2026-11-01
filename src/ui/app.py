"""Streamlit interactive dashboard for Thai Traffic Vision & ALPR (Issue #82 / W14-1).

Communicates with backend API strictly via HTTP REST (httpx), keeping UI decoupled
from heavy ML inference runtimes.
"""

from __future__ import annotations

import os
from typing import Any

import httpx
import numpy as np
import pandas as pd
import streamlit as st

TARGET_CLASSES = ["car", "motorcycle", "pickup", "truck", "bus"]


def get_api_urls() -> tuple[str, str]:
    """Return (internal_api_url, public_api_url) from environment variables."""
    internal_api_url = os.getenv(
        "INTERNAL_API_URL", os.getenv("API_BASE_URL", "http://localhost:8000")
    ).rstrip("/")
    public_api_url = os.getenv("PUBLIC_API_URL", "http://localhost:8000").rstrip("/")
    return internal_api_url, public_api_url


@st.cache_resource
def get_http_client() -> httpx.Client:
    """Return a cached singleton httpx.Client instance across Streamlit reruns."""
    return httpx.Client(timeout=5.0)


def api_get_ready(client: httpx.Client, base_url: str) -> dict[str, Any] | None:
    """Fetch GET /health/ready; return None on network/HTTP error."""
    try:
        res = client.get(f"{base_url}/health/ready", timeout=5.0)
        if res.status_code == 200:
            return res.json()
        return None
    except Exception:
        return None


def api_start_job(
    client: httpx.Client,
    base_url: str,
    source_url: str,
    scene_id: str,
    privacy_mode: bool,
) -> tuple[bool, dict[str, Any] | str]:
    """POST /v1/jobs. Return (True, job_dict) on 201, or (False, error_detail_str) on error."""
    try:
        res = client.post(
            f"{base_url}/v1/jobs",
            json={
                "source_url": source_url,
                "scene_id": scene_id,
                "privacy_mode": privacy_mode,
            },
            timeout=5.0,
        )
        if res.status_code == 201:
            return True, res.json()
        err_msg = res.json().get("detail", res.text) if res.text else f"Status {res.status_code}"
        return False, str(err_msg)
    except Exception as e:
        return False, str(e)


def api_stop_job(
    client: httpx.Client,
    base_url: str,
    job_id: str,
) -> tuple[bool, dict[str, Any] | str]:
    """DELETE /v1/jobs/{job_id}. Return (True, job_dict) on 200, or (False, error_detail_str)."""
    try:
        res = client.delete(f"{base_url}/v1/jobs/{job_id}", timeout=5.0)
        if res.status_code == 200:
            return True, res.json()
        err_msg = res.json().get("detail", res.text) if res.text else f"Status {res.status_code}"
        return False, str(err_msg)
    except Exception as e:
        return False, str(e)


def api_fetch_events(
    client: httpx.Client,
    base_url: str,
    job_id: str | None = None,
    event_type: str | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    """GET /v1/events. Return list of event dicts or empty list on failure."""
    try:
        params: dict[str, Any] = {"limit": limit}
        if job_id is not None:
            params["job_id"] = job_id
        if event_type is not None:
            params["event_type"] = event_type
        res = client.get(f"{base_url}/v1/events", params=params, timeout=5.0)
        if res.status_code == 200:
            return res.json()
        return []
    except Exception:
        return []


def api_fetch_plates(
    client: httpx.Client,
    base_url: str,
    job_id: str | None = None,
    q: str | None = None,
    province: str | None = None,
    needs_review: bool | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """GET /v1/plates. Return list of plate dicts (max 20 per page by default) or empty list."""
    try:
        bounded_limit = int(np.clip(limit, 1, 20))
        params: dict[str, Any] = {"limit": bounded_limit}
        if job_id is not None:
            params["job_id"] = job_id
        if q is not None and q.strip():
            params["q"] = q.strip()
        if province is not None and province.strip():
            params["province"] = province.strip()
        if needs_review is not None:
            params["needs_review"] = needs_review
        res = client.get(f"{base_url}/v1/plates", params=params, timeout=5.0)
        if res.status_code == 200:
            return res.json()
        return []
    except Exception:
        return []


def api_fetch_plate_crop_bytes(
    client: httpx.Client,
    base_url: str,
    plate_id: int,
) -> bytes | None:
    """GET /v1/plates/{plate_id}/crop. Return raw JPEG bytes on 200, else None."""
    try:
        res = client.get(f"{base_url}/v1/plates/{plate_id}/crop", timeout=5.0)
        if res.status_code == 200:
            return res.content
        return None
    except Exception:
        return None


def api_fetch_telemetry(
    client: httpx.Client,
    base_url: str,
    job_id: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """GET /v1/telemetry/recent. Return list of trace dicts or empty list on failure."""
    try:
        params: dict[str, Any] = {"limit": limit}
        if job_id is not None:
            params["job_id"] = job_id
        res = client.get(f"{base_url}/v1/telemetry/recent", params=params, timeout=5.0)
        if res.status_code == 200:
            return res.json()
        return []
    except Exception:
        return []


def compute_telemetry_health_summary(
    records: list[dict[str, Any]],
    reader_queue_capacity: int = 64,
    alpr_queue_capacity: int = 128,
) -> dict[str, Any]:
    """Compute aggregate latency, throughput, and queue depth health metrics from traces."""
    if not records:
        return {
            "status": "idle",
            "status_label": "⚪ Idle (No Telemetry)",
            "instant_fps": 0.0,
            "avg_fps": 0.0,
            "avg_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "reader_queue_depth": 0,
            "alpr_queue_depth": 0,
            "queue_occupancy_pct": 0.0,
            "dropped_frames": 0,
            "stage_means_ms": {},
            "mean_fps": 0.0,
            "mean_total_ms": 0.0,
            "total_dropped_frames": 0,
        }

    latest = records[-1]
    instant_fps = float(round(float(latest.get("fps", 0.0)), 2))
    fps_list = [max(0.0, float(r.get("fps", 0.0))) for r in records]
    avg_fps = float(round(float(np.mean(fps_list)), 2)) if fps_list else 0.0

    lat_list = [
        max(0.0, float(r.get("stage_durations", {}).get("total_ms", 0.0)))
        for r in records
    ]
    avg_latency_ms = float(round(float(np.mean(lat_list)), 2)) if lat_list else 0.0
    p95_latency_ms = (
        float(round(float(np.percentile(lat_list, 95)), 2)) if lat_list else 0.0
    )

    rq = max(0, int(latest.get("reader_queue_depth", 0)))
    aq = max(0, int(latest.get("alpr_queue_depth", 0)))
    total_cap = max(1, int(reader_queue_capacity) + int(alpr_queue_capacity))
    occ_pct = float(round(min(100.0, ((rq + aq) / total_cap) * 100.0), 1))
    dropped = max(0, int(latest.get("dropped_frames", 0)))

    if instant_fps < 5.0 or dropped > 0:
        status = "critical"
        status_label = "🔴 Critical (Bottleneck / Frame Drops)"
    elif (5.0 <= instant_fps < 15.0) or aq >= 64:
        status = "degraded"
        status_label = "🟡 Degraded (Queueing / Below 15 FPS)"
    else:
        status = "healthy"
        status_label = "🟢 Healthy (Real-time)"

    stage_keys = ("decode_ms", "detect_ms", "track_analytics_ms", "alpr_ms", "blur_ms")
    stage_means: dict[str, float] = {}
    for sk in stage_keys:
        svs = [
            max(0.0, float(r.get("stage_durations", {}).get(sk, 0.0)))
            for r in records
            if sk in r.get("stage_durations", {})
        ]
        stage_means[sk] = float(round(float(np.mean(svs)), 2)) if svs else 0.0

    return {
        "status": status,
        "status_label": status_label,
        "instant_fps": instant_fps,
        "avg_fps": avg_fps,
        "avg_latency_ms": avg_latency_ms,
        "p95_latency_ms": p95_latency_ms,
        "reader_queue_depth": rq,
        "alpr_queue_depth": aq,
        "queue_occupancy_pct": occ_pct,
        "dropped_frames": dropped,
        "stage_means_ms": stage_means,
        "mean_fps": avg_fps,
        "mean_total_ms": avg_latency_ms,
        "total_dropped_frames": dropped,
    }


def format_stage_latency_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Transform telemetry records into a pandas DataFrame suitable for chart visualization."""
    cols = ["decode_ms", "detect_ms", "track_analytics_ms", "alpr_ms", "blur_ms"]
    if not records:
        return pd.DataFrame(columns=cols)

    rows: list[dict[str, Any]] = []
    indices: list[int] = []
    for r in records:
        sd = r.get("stage_durations", {})
        indices.append(int(r.get("frame_idx", 0)))
        rows.append(
            {
                "decode_ms": max(0.0, float(round(float(sd.get("decode_ms", 0.0)), 2))),
                "detect_ms": max(0.0, float(round(float(sd.get("detect_ms", 0.0)), 2))),
                "track_analytics_ms": max(
                    0.0, float(round(float(sd.get("track_analytics_ms", 0.0)), 2))
                ),
                "alpr_ms": max(0.0, float(round(float(sd.get("alpr_ms", 0.0)), 2))),
                "blur_ms": max(0.0, float(round(float(sd.get("blur_ms", 0.0)), 2))),
            }
        )
    df = pd.DataFrame(rows, index=indices, columns=cols)
    df.index.name = "frame_idx"
    return df


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR uint8 image (H, W, 3) to RGB uint8 (H, W, 3) via pure NumPy."""
    if (
        image_bgr is None
        or image_bgr.size == 0
        or image_bgr.ndim != 3
        or image_bgr.shape[2] != 3
    ):
        raise ValueError("Expected (H, W, 3) BGR image")
    return np.ascontiguousarray(image_bgr[:, :, ::-1])


def aggregate_crossing_counts_by_bucket(
    events: list[dict[str, Any]],
    bucket_sec: float = 10.0,
    window_sec: float = 300.0,
) -> dict[int, dict[str, int]]:
    """Group 'crossing' events into time buckets within the latest window_sec of video timestamp.

    Returns dict mapping bucket_start_sec (int) -> {class_name: count} for all 5 TARGET_CLASSES.
    """
    crossing_events = [ev for ev in events if ev.get("event_type") == "crossing"]
    if not crossing_events:
        return {}

    max_ts = max(float(ev.get("timestamp", 0.0)) for ev in crossing_events)
    min_ts = max(0.0, max_ts - window_sec)
    valid_events = [ev for ev in crossing_events if float(ev.get("timestamp", 0.0)) >= min_ts]

    buckets: dict[int, dict[str, int]] = {}
    for ev in valid_events:
        ts = float(ev.get("timestamp", 0.0))
        bucket_key = int(ts // bucket_sec) * int(bucket_sec)
        if bucket_key not in buckets:
            buckets[bucket_key] = {cls_name: 0 for cls_name in TARGET_CLASSES}
        cls_name = str(ev.get("class_name", "car"))
        if cls_name in buckets[bucket_key]:
            buckets[bucket_key][cls_name] += 1
        else:
            buckets[bucket_key]["car"] += 1

    return dict(sorted(buckets.items()))


def compute_summary_metrics(
    events: list[dict[str, Any]],
    plates: list[dict[str, Any]],
) -> dict[str, float | int]:
    """Compute summary KPIs: total_crossings, avg_speed, stops, plates, needs_review."""
    crossings = [ev for ev in events if ev.get("event_type") == "crossing"]
    stops = [ev for ev in events if ev.get("event_type") == "stop"]
    speeds = [
        float(ev["speed_kmh"])
        for ev in crossings
        if ev.get("speed_kmh") is not None and float(ev["speed_kmh"]) > 0.0
    ]
    avg_speed = float(round(float(np.mean(speeds)), 2)) if speeds else 0.0
    needs_review = [p for p in plates if bool(p.get("needs_review", False))]

    return {
        "total_crossings": len(crossings),
        "avg_speed_kmh": avg_speed,
        "total_stops": len(stops),
        "total_plates": len(plates),
        "needs_review_count": len(needs_review),
    }


def build_mjpeg_html(public_api_url: str, job_id: str) -> str:
    """Return HTML snippet embedding MJPEG stream."""
    return (
        f'<img src="{public_api_url}/v1/stream/{job_id}" '
        f'style="width:100%; max-height:540px; border-radius:8px; border:1px solid #333;" />'
    )


def render_dashboard() -> None:
    """Main Streamlit UI entrypoint rendering controls, live feed, charts, and plate table."""
    st.set_page_config(
        page_title="ThaiTraffic Vision Dashboard",
        page_icon="🚦",
        layout="wide",
    )

    internal_url, public_url = get_api_urls()
    client = get_http_client()

    # Session State Initialization
    if "active_job_id" not in st.session_state:
        st.session_state["active_job_id"] = None
    if "scene_id" not in st.session_state:
        st.session_state["scene_id"] = "scene_01_cctv"
    if "privacy_mode" not in st.session_state:
        st.session_state["privacy_mode"] = True

    # 1. Connection and State Recovery
    ready_data = api_get_ready(client, internal_url)
    if ready_data is None:
        st.error(
            f"⚠️ Cannot connect to Backend API at {internal_url}. Make sure FastAPI is running."
        )
        st.stop()

    if ready_data.get("active_job_id"):
        st.session_state["active_job_id"] = ready_data["active_job_id"]
    elif ready_data.get("active_jobs", 0) == 0:
        st.session_state["active_job_id"] = None

    # 2. Sidebar Controls
    with st.sidebar:
        st.header("⚙️ System Controls")
        scene_choices = ["scene_01_cctv", "scene_02_gate"]
        scene_id = st.selectbox(
            "Camera Scene Profile",
            scene_choices,
            index=0 if st.session_state["scene_id"] == "scene_01_cctv" else 1,
            help="overview_cctv (Asok) vs gate_alpr (Henri Dunant)",
        )
        st.session_state["scene_id"] = scene_id

        default_src = (
            "data/raw/scene_01_cctv/video.mp4"
            if scene_id == "scene_01_cctv"
            else "data/raw/scene_02_gate/video.mp4"
        )
        source_url = st.text_input("Video Source / RTSP URL", value=default_src)

        privacy_mode = st.toggle(
            "🔒 PDPA Privacy Blur",
            value=st.session_state["privacy_mode"],
            help="Apply Gaussian blur to license plates on stream feed",
        )
        st.session_state["privacy_mode"] = privacy_mode

        active_id = st.session_state["active_job_id"]
        c1, c2 = st.columns(2)
        with c1:
            start_clicked = st.button(
                "▶️ Start Job", disabled=(active_id is not None), use_container_width=True
            )
        with c2:
            stop_clicked = st.button(
                "⏹️ Stop Job", disabled=(active_id is None), use_container_width=True
            )

        if start_clicked:
            ok, res = api_start_job(client, internal_url, source_url, scene_id, privacy_mode)
            if ok and isinstance(res, dict):
                st.session_state["active_job_id"] = res["id"]
                st.success(f"Job launched: {res['id'][:8]}...")
                st.rerun()
            else:
                st.error(f"Failed to start job: {res}")

        if stop_clicked and active_id:
            ok, res = api_stop_job(client, internal_url, active_id)
            if ok:
                st.session_state["active_job_id"] = None
                st.info("Job stopped cleanly.")
                st.rerun()
            else:
                st.error(f"Failed to stop job: {res}")

        st.divider()
        auto_refresh = st.checkbox("🔄 Auto-refresh (3s)", value=False)
        if st.button("Refresh Now", use_container_width=True):
            st.rerun()

    # 3. Main Header & KPI Cards
    st.title("🚦 ThaiTraffic Vision Analytics Dashboard")
    active_id = st.session_state["active_job_id"]

    events = api_fetch_events(client, internal_url, job_id=active_id, limit=300)
    plates = api_fetch_plates(client, internal_url, job_id=active_id, limit=20)
    kpis = compute_summary_metrics(events, plates)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Vehicles Counted", kpis["total_crossings"])
    m2.metric("Avg Speed (km/h)", kpis["avg_speed_kmh"])
    m3.metric("Stationary Alerts", kpis["total_stops"])
    m4.metric("Plates Read", kpis["total_plates"])
    m5.metric("Needs Review", kpis["needs_review_count"], delta_color="inverse")

    st.divider()

    tab_live, tab_health = st.tabs(["🎥 Live Traffic & ALPR", "🩺 System Health & Telemetry"])

    with tab_live:
        # 4. Middle Section: Live Stream & Analytics Chart
        col_left, col_right = st.columns([3, 2])
        with col_left:
            st.subheader("📹 Live Video Stream & Annotations")
            if active_id:
                st.markdown(build_mjpeg_html(public_url, active_id), unsafe_allow_html=True)
                st.caption(f"Streaming from Job: `{active_id}` | Privacy Blur: `{privacy_mode}`")
            else:
                st.info(
                    "No active video analytics job. Select a scene profile and click **Start Job**."
                )

        with col_right:
            st.subheader("📊 5-Min Rolling Counts by Class")
            bucket_data = aggregate_crossing_counts_by_bucket(
                events, bucket_sec=10.0, window_sec=300.0
            )
            if bucket_data:
                df_chart = pd.DataFrame.from_dict(bucket_data, orient="index")
                df_chart.index.name = "Time (s)"
                st.bar_chart(df_chart, height=260)
            else:
                st.caption("No vehicle crossing events in the last 5 minutes.")

            st.subheader("🚨 Zone Dwell & Stop Alerts")
            stop_events = [ev for ev in events if ev.get("event_type") == "stop"][:5]
            if stop_events:
                df_stops = pd.DataFrame(stop_events)[
                    ["track_id", "zone_id", "class_name", "timestamp"]
                ]
                st.dataframe(df_stops, use_container_width=True, hide_index=True)
            else:
                st.caption("No vehicles stopped in designated zones.")

        st.divider()

        # 5. Bottom Section: License Plate Review Table & Crops
        st.subheader("🔍 License Plate Recognition (ALPR) & Crop Verification")
        f1, f2, f3 = st.columns([2, 2, 2])
        with f1:
            search_q = st.text_input("Search Plate Number", placeholder="e.g. 3กธ5415")
        with f2:
            search_prov = st.text_input("Province Filter", placeholder="e.g. กรุงเทพมหานคร")
        with f3:
            filter_review = st.checkbox("Show Only 'Needs Review'", value=False)

        filtered_plates = api_fetch_plates(
            client,
            internal_url,
            job_id=active_id,
            q=search_q if search_q else None,
            province=search_prov if search_prov else None,
            needs_review=True if filter_review else None,
            limit=20,
        )

        if filtered_plates:
            # Display plates table in cards or rows with thumbnail
            for p in filtered_plates:
                p_id = p["id"]
                p_text = p.get("display_text", p.get("plate_text", ""))
                p_prov = p.get("province", "—")
                p_conf = p.get("confidence", 0.0)
                p_rev = p.get("needs_review", False)
                p_ts = p.get("timestamp", 0.0)

                c_info, c_crop = st.columns([3, 1])
                with c_info:
                    badge = "⚠️ Needs Review" if p_rev else "✅ Verified"
                    st.markdown(
                        f"**Plate:** `{p_text}` | **Prov:** {p_prov} | "
                        f"**Conf:** {p_conf:.2f} | **Status:** {badge}"
                    )
                    st.caption(
                        f"Track #{p.get('track_id')} at t={p_ts:.1f}s | "
                        f"Valid Format: {p.get('is_valid_format')}"
                    )
                with c_crop:
                    crop_bytes = api_fetch_plate_crop_bytes(client, internal_url, p_id)
                    if crop_bytes:
                        st.image(crop_bytes, width=160)
                    else:
                        st.caption("No crop available")
                st.markdown("---")
        else:
            st.info("No license plate recognition records found.")

    with tab_health:
        traces = api_fetch_telemetry(client, internal_url, job_id=active_id, limit=100)
        health = compute_telemetry_health_summary(traces)
        st.subheader(f"System Status: {health['status_label']}")

        h1, h2, h3, h4 = st.columns(4)
        h1.metric(
            "Instant / Avg FPS",
            f"{health['instant_fps']:.1f}",
            f"Avg: {health['avg_fps']:.1f} FPS",
        )
        h2.metric(
            "Mean / p95 Latency",
            f"{health['avg_latency_ms']:.1f} ms",
            f"p95: {health['p95_latency_ms']:.1f} ms",
            delta_color="inverse",
        )
        h3.metric(
            "Queue Occupancy",
            f"{health['queue_occupancy_pct']:.1f}%",
            f"Reader: {health['reader_queue_depth']} | ALPR: {health['alpr_queue_depth']}",
        )
        h4.metric("Dropped Frames", health["dropped_frames"], delta_color="inverse")

        st.divider()

        if traces:
            hc1, hc2 = st.columns(2)
            df_overview = pd.DataFrame(
                [
                    {
                        "frame_idx": int(r.get("frame_idx", 0)),
                        "fps": max(0.0, float(r.get("fps", 0.0))),
                        "active_tracks": max(0, int(r.get("active_tracks", 0))),
                        "reader_queue_depth": max(0, int(r.get("reader_queue_depth", 0))),
                        "alpr_queue_depth": max(0, int(r.get("alpr_queue_depth", 0))),
                        "dropped_frames": max(0, int(r.get("dropped_frames", 0))),
                    }
                    for r in traces
                ]
            ).set_index("frame_idx")

            with hc1:
                st.markdown("**📈 Real-time Throughput (FPS) & Active Tracks**")
                st.line_chart(df_overview[["fps", "active_tracks"]], height=240)

            with hc2:
                st.markdown("**📥 Queue Depth & Dropped Frames**")
                st.area_chart(
                    df_overview[
                        ["reader_queue_depth", "alpr_queue_depth", "dropped_frames"]
                    ],
                    height=240,
                )

            st.markdown("**⏱️ Stage Latency Breakdown (ms per frame)**")
            df_stage = format_stage_latency_dataframe(traces)
            st.bar_chart(df_stage, height=260)
        else:
            st.info(
                "No telemetry trace records available yet. "
                "Start a job to monitor real-time system health."
            )

    if auto_refresh and active_id:
        import time

        time.sleep(3.0)
        st.rerun()


if __name__ == "__main__":
    render_dashboard()
