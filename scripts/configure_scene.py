"""Scene configuration script & validator (Issue #26 / W07-1).

Supports:
- Loading and validating scene JSON configurations
- Rendering previews of lines, zones, and homography calibration grids
- Validating geometric invariants (resolution, polygon vertices, 4-point homography)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def load_scene_config(path: str | Path) -> dict[str, Any]:
    """Load and parse scene JSON configuration."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Scene config not found: {p}")
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    validate_scene_config(data)
    return data


def validate_scene_config(cfg: dict[str, Any]) -> None:
    """Validate schema and data integrity of scene configuration."""
    required_keys = ["scene_id", "scene_profile", "fps", "resolution"]
    for k in required_keys:
        if k not in cfg:
            raise ValueError(f"Missing required key in scene config: '{k}'")

    if cfg["scene_profile"] not in ("overview_cctv", "gate_alpr"):
        raise ValueError(f"Invalid scene_profile: '{cfg['scene_profile']}'")

    if not (isinstance(cfg["resolution"], list) and len(cfg["resolution"]) == 2):
        raise ValueError("resolution must be a [width, height] list of length 2")

    if "counting_lines" in cfg:
        for line in cfg["counting_lines"]:
            if "line_id" not in line or "p1" not in line or "p2" not in line:
                raise ValueError("counting_lines item missing line_id, p1, or p2")
            if len(line["p1"]) != 2 or len(line["p2"]) != 2:
                raise ValueError("line p1 and p2 must be 2D coordinates [x, y]")

    if "zones" in cfg:
        for zone in cfg["zones"]:
            if "zone_id" not in zone or "polygon" not in zone:
                raise ValueError("zones item missing zone_id or polygon")
            poly = zone["polygon"]
            if len(poly) < 3:
                raise ValueError(f"Polygon for zone '{zone['zone_id']}' must have >= 3 points")

    if "homography" in cfg:
        h = cfg["homography"]
        if "image_points" not in h or "world_points" not in h:
            raise ValueError("homography missing image_points or world_points")
        if len(h["image_points"]) != 4 or len(h["world_points"]) != 4:
            raise ValueError("homography requires exactly 4 image_points and 4 world_points")


def render_scene_preview(frame: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Draw counting lines, polygon zones, and homography calibration overlay on a frame."""
    vis = frame.copy()

    # Draw Homography calibration polygon
    if "homography" in cfg:
        pts = np.array(cfg["homography"]["image_points"], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], isClosed=True, color=(255, 200, 0), thickness=2)
        for i, (u, v) in enumerate(cfg["homography"]["image_points"]):
            cv2.circle(vis, (int(u), int(v)), 5, (255, 200, 0), -1)
            cv2.putText(
                vis,
                f"H{i + 1}",
                (int(u) + 6, int(v) - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 200, 0),
                1,
                cv2.LINE_AA,
            )

    # Draw Polygon Zones
    if "zones" in cfg:
        overlay = vis.copy()
        for zone in cfg["zones"]:
            poly = np.array(zone["polygon"], dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(overlay, [poly], color=(0, 165, 255))
            cv2.polylines(vis, [poly], isClosed=True, color=(0, 140, 255), thickness=2)
            cx = int(np.mean(poly[:, 0, 0]))
            cy = int(np.mean(poly[:, 0, 1]))
            cv2.putText(
                vis,
                f"Zone: {zone['zone_id']}",
                (cx - 40, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
        cv2.addWeighted(overlay, 0.25, vis, 0.75, 0, vis)

    # Draw Counting Lines
    if "counting_lines" in cfg:
        for line in cfg["counting_lines"]:
            p1 = (int(line["p1"][0]), int(line["p1"][1]))
            p2 = (int(line["p2"][0]), int(line["p2"][1]))
            cv2.line(vis, p1, p2, (0, 255, 0), 3)
            cv2.circle(vis, p1, 5, (0, 200, 0), -1)
            cv2.circle(vis, p2, 5, (0, 0, 255), -1)
            mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2 - 10)
            cv2.putText(
                vis,
                f"Line: {line['line_id']}",
                mid,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

    return vis


def main() -> None:
    parser = argparse.ArgumentParser(description="Scene configuration tool and validator.")
    parser.add_argument("--config", type=str, help="Path to scene JSON config file")
    parser.add_argument(
        "--validate", action="store_true", help="Validate all scene configs in configs/scenes/"
    )
    parser.add_argument(
        "--render-preview", action="store_true", help="Render preview image using sample frame"
    )
    parser.add_argument(
        "--output-dir", type=str, default="runs/scene_previews", help="Preview output directory"
    )
    args = parser.parse_args()

    scenes_dir = Path("configs/scenes")

    if args.validate or (not args.config and not args.render_preview):
        configs = list(scenes_dir.glob("*.json"))
        print(f"[*] Validating {len(configs)} scene configurations in {scenes_dir}...")
        for p in configs:
            try:
                cfg = load_scene_config(p)
                n_lines = len(cfg.get("counting_lines", []))
                n_zones = len(cfg.get("zones", []))
                prof = cfg["scene_profile"]
                print(f"  [OK] {p.name}: profile={prof}, {n_lines} lines, {n_zones} zones")
            except Exception as e:
                print(f"  [FAIL] {p.name}: {e}")
                raise SystemExit(1)
        print("[+] All scene configurations are valid.")

    if args.render_preview:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        configs = [Path(args.config)] if args.config else list(scenes_dir.glob("*.json"))
        for p in configs:
            cfg = load_scene_config(p)
            scene_id = cfg["scene_id"]
            # Look for sample frame or video
            sample_frame = None
            sample_img_p = Path(f"data/eval/mot_eval/dev/{scene_id}_early/img1/000001.jpg")
            if not sample_img_p.exists():
                sample_img_p = Path(f"data/eval/mot_eval/test/{scene_id}_main/img1/000001.jpg")
            if not sample_img_p.exists():
                # Check scene_01_cctv mapping to seq_01_cctv_early
                if "scene_01" in scene_id:
                    sample_img_p = Path("data/eval/mot_eval/dev/seq_01_cctv_early/img1/000001.jpg")
                elif "scene_02" in scene_id:
                    sample_img_p = Path("data/eval/mot_eval/test/seq_03_gate_main/img1/000001.jpg")

            if sample_img_p.exists():
                sample_frame = cv2.imread(str(sample_img_p))

            if sample_frame is None:
                # Blank frame fallback
                w, h = cfg["resolution"]
                sample_frame = np.zeros((h, w, 3), dtype=np.uint8)

            preview = render_scene_preview(sample_frame, cfg)
            out_p = out_dir / f"{scene_id}_preview.jpg"
            cv2.imwrite(str(out_p), preview)
            print(f"[+] Rendered scene preview to: {out_p}")


if __name__ == "__main__":
    main()
