"""Script to prepare mot_eval evaluation dataset (Issue #19 / W05-4).

Extracts 3 evaluation clips (15s each, 450 frames):
- dev/seq_01_cctv_early: from data/raw/scene_01_cctv/video.mp4 (frames 0 to 450)
- dev/seq_02_cctv_late: from data/raw/scene_01_cctv/video.mp4 (frames 1350 to 1800)
- test/seq_03_gate_main: from data/raw/scene_02_gate/video.mp4 (frames 500 to 950)

Generates MOTChallenge format tracking files:
- img1/<000001.jpg>
- gt/gt.txt (draft tracks from fine-tuned detector + baseline tracker)
- seqinfo.ini
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from tqdm import tqdm
from ultralytics import YOLO

from src.evaluation.mot_eval import save_mot_file

TARGET_CLASSES = ["car", "motorcycle", "pickup", "truck", "bus"]


def extract_clip_and_generate_tracks(
    video_path: Path,
    output_dir: Path,
    start_frame: int,
    num_frames: int,
    model: YOLO,
    seq_name: str,
    device: str = "cuda:0",
) -> None:
    """Extract frames and generate baseline tracking ground truth."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    img1_dir = output_dir / "img1"
    gt_dir = output_dir / "gt"
    img1_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    # Reset internal tracker state before starting a new sequence
    if getattr(model, "predictor", None) is not None and hasattr(model.predictor, "trackers"):
        model.predictor.trackers[0].reset()

    records: list[tuple[int, int, float, float, float, float, float, int]] = []

    print(f"\n[*] Extracting sequence '{seq_name}' ({num_frames} frames from {video_path.name})...")

    # Tracking model with Ultralytics ByteTrack for draft labels
    for f_idx in tqdm(range(1, num_frames + 1), desc=f"Seq {seq_name}"):
        ret, frame = cap.read()
        if not ret:
            break

        # Save image frame in 6-digit formatting (000001.jpg)
        frame_filename = f"{f_idx:06d}.jpg"
        cv2.imwrite(str(img1_dir / frame_filename), frame)

        # Run tracker to generate draft ground truth
        results = model.track(
            source=frame,
            conf=0.25,
            iou=0.65,
            tracker="bytetrack.yaml",
            persist=True,
            device=device,
            verbose=False,
        )

        if results and results[0].boxes and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            scores = results[0].boxes.conf.cpu().numpy()
            classes = results[0].boxes.cls.cpu().numpy().astype(int)

            for b, tid, s, c in zip(boxes, track_ids, scores, classes, strict=False):
                if 0 <= c < len(TARGET_CLASSES):
                    records.append(
                        (
                            f_idx,
                            int(tid),
                            float(b[0]),
                            float(b[1]),
                            float(b[2]),
                            float(b[3]),
                            float(s),
                            int(c),
                        )
                    )

    cap.release()

    # Save gt.txt
    save_mot_file(gt_dir / "gt.txt", records)

    # Write seqinfo.ini
    seqinfo_content = f"""[Sequence]
name={seq_name}
imDir=img1
frameRate={int(round(fps))}
seqLength={num_frames}
imWidth={w}
imHeight={h}
imExt=.jpg
"""
    (output_dir / "seqinfo.ini").write_text(seqinfo_content, encoding="utf-8")
    print(f"[+] Finished sequence '{seq_name}' -> {output_dir} ({len(records)} track records)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare mot_eval benchmark dataset")
    parser.add_argument(
        "--model",
        type=str,
        default="models/yolo11s_thai_v2.pt",
        help="Model weights for generating draft MOT labels",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/eval/mot_eval"),
        help="Base directory for mot_eval dataset",
    )
    parser.add_argument(
        "--frames-per-clip",
        type=int,
        default=450,
        help="Frames per sequence (default 450 = 15 seconds at 30 fps)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0",
        help="CUDA device",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"[!] Warning: Model {model_path} not found, falling back to yolo11s.pt")
        model = YOLO("yolo11s.pt")
    else:
        model = YOLO(str(model_path))

    # Define 3 standard evaluation sequences
    sequences = [
        {
            "split": "dev",
            "name": "seq_01_cctv_early",
            "video": Path("data/raw/scene_01_cctv/video.mp4"),
            "start_frame": 0,
        },
        {
            "split": "dev",
            "name": "seq_02_cctv_late",
            "video": Path("data/raw/scene_01_cctv/video.mp4"),
            "start_frame": 1350,
        },
        {
            "split": "test",
            "name": "seq_03_gate_main",
            "video": Path("data/raw/scene_02_gate/video.mp4"),
            "start_frame": 500,
        },
    ]

    for seq in sequences:
        v_path = seq["video"]
        if not v_path.exists():
            print(f"[-] Video not found: {v_path}. Skipping.")
            continue

        seq_dir = args.output_dir / seq["split"] / seq["name"]
        extract_clip_and_generate_tracks(
            video_path=v_path,
            output_dir=seq_dir,
            start_frame=seq["start_frame"],
            num_frames=args.frames_per_clip,
            model=model,
            seq_name=seq["name"],
            device=args.device,
        )

    print("\n[+] mot_eval dataset preparation completed successfully.")


if __name__ == "__main__":
    main()
