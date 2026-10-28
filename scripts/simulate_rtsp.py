"""RTSP stream simulation helper using mediamtx and ffmpeg (Issue #69 / W12-6)."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def check_rtsp_prerequisites() -> dict[str, bool]:
    """Check availability of external binaries required for RTSP streaming."""
    return {
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "mediamtx": shutil.which("mediamtx") is not None,
    }


def build_ffmpeg_rtsp_cmd(
    video_path: str | Path,
    rtsp_url: str = "rtsp://localhost:8554/traffic",
) -> list[str]:
    """Construct FFmpeg command line arguments to stream local MP4 as RTSP feed.

    Args:
        video_path: Path to existing video file.
        rtsp_url: Target RTSP stream destination URL.

    Returns:
        List of command line string tokens.

    Raises:
        FileNotFoundError: If video file does not exist on disk.
    """
    p = Path(video_path)
    if not p.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    return [
        "ffmpeg",
        "-re",
        "-stream_loop",
        "-1",
        "-i",
        str(p),
        "-c",
        "copy",
        "-f",
        "rtsp",
        rtsp_url,
    ]


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for RTSP stream simulation."""
    parser = argparse.ArgumentParser(
        description="Simulate RTSP stream from MP4 file via mediamtx & ffmpeg"
    )
    parser.add_argument(
        "--video",
        type=str,
        default="data/raw/scene_01_cctv/video.mp4",
        help="Path to input MP4 video file",
    )
    parser.add_argument(
        "--url",
        type=str,
        default="rtsp://localhost:8554/traffic",
        help="Target RTSP URL",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print diagnostic check and command without executing",
    )

    args = parser.parse_args(argv)

    prereqs = check_rtsp_prerequisites()
    print("[*] Checking RTSP Prerequisites:")
    print(f"  - ffmpeg available:   {prereqs['ffmpeg']}")
    print(f"  - mediamtx available: {prereqs['mediamtx']}")

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"[!] Warning: Video path does not exist on disk: {video_path}")
        if not args.dry_run:
            return 1
        cmd = [
            "ffmpeg", "-re", "-stream_loop", "-1",
            "-i", str(video_path), "-c", "copy", "-f", "rtsp", args.url,
        ]
    else:
        cmd = build_ffmpeg_rtsp_cmd(video_path, args.url)

    print(f"[*] FFmpeg Command: {' '.join(cmd)}")

    if args.dry_run:
        print("[+] Dry-run completed successfully.")
        return 0

    if not prereqs["ffmpeg"]:
        print("[!] Error: ffmpeg executable is required to stream RTSP feed.")
        return 1

    print("[*] Launching RTSP feed...")
    try:
        res = subprocess.run(cmd, check=False)
        return int(res.returncode)
    except KeyboardInterrupt:
        print("\n[*] RTSP stream stopped by user.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
