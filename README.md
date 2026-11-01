# 🚦 ThaiTraffic Vision

> **Production-Grade Computer Vision & Real-Time Traffic Analytics System Tailored for Thai Road Scenarios.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch 2.5+](https://img.shields.io/badge/PyTorch-2.5.1+cu124-EE4C2C.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B.svg)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED.svg)](https://www.docker.com/)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-orange.svg)](#-license--pdpa-disclaimer)
[![Version](https://img.shields.io/badge/Release-v1.0.0-green.svg)](#)

---

## 📖 Overview

**ThaiTraffic Vision** is an end-to-end, real-time computer vision engineering platform built to address the unique complexities of traffic monitoring on Thai roadways:
- **Disproportionate Vehicle Distributions:** Extremely dense motorcycle lane-splitting and high volumes of pickup trucks (`pickup`) not represented in standard COCO pretrained detectors (which conflate them into `car` or `truck`).
- **Thai 2-Line License Plate Recognition (ALPR):** Complex 67-character Thai alphanumeric top lines (Consonants + Numbers) and bottom-line province names requiring 4-point homography rectification, CRNN sequence recognition, CTC greedy decoding, fuzzy province dictionary matching, and temporal multi-frame voting.
- **Scene-Specific Analytics:** Homography-based Bird's-Eye View (BEV) vehicle speed estimation, virtual tripwire directional counting, and prohibited zone dwell alerts.
- **Privacy-by-Design:** Non-negotiable real-time Gaussian plate anonymization to protect personal identifiable information under PDPA standards `[ยังไม่ยืนยัน ตรวจแหล่งทางการเสมอ]`.

---

## 🎯 Dual Camera Scene Profiles

The system natively supports two distinct operational profiles:

| Profile | Target Camera Perspective | Primary Analytics Tasks | Target FPS |
| :--- | :--- | :--- | :--- |
| **`overview_cctv`** | High-angle mast CCTV (Asok Montri Intersection) | 5-class detection (`car`, `motorcycle`, `pickup`, `truck`, `bus`), ByteTrack tracking, virtual tripwire counting, zone dwell monitoring, homography speed estimation. | **≥ 15 FPS** (FP32) / **≥ 23 FPS** (FP16) |
| **`gate_alpr`** | Eye-level vehicle bumper camera (Henri Dunant Gate) | Near-field vehicle tracking, license plate localization & 4-point rectification, 2-line Thai ALPR (CRNN + EasyOCR Hybrid), track-level majority voting. | **≥ 19 FPS** (FP32) / **≥ 27 FPS** (FP16) |

---

## 🏗️ End-to-End Pipeline Architecture

```mermaid
flowchart TD
    VideoInput["🎥 Video Stream (RTSP / MP4 / CCTV)"] --> FrameReader["🧵 FrameReader (Non-blocking Queue)"]
    FrameReader --> YOLO["🔍 YOLO11s Thai Vehicle Detector"]
    
    YOLO --> Tracker["🏎️ ByteTracker (Kalman Filter + Hungarian)"]
    
    Tracker --> Speed["⚡ Homography Speed Estimator (BEV)"]
    Tracker --> Tripwire["📐 LineCounter & ZoneMonitor"]
    
    Tracker --> ALPRWorker["🔤 Async ALPR Worker (Drop-Oldest Queue)"]
    ALPRWorker --> PlateRect["🔲 4-Point Homography Rectifier"]
    PlateRect --> CRNN["🧠 CRNN + CTC Greedy (Top Band)"]
    PlateRect --> Province["🗺️ Fuzzy Province Matcher (Bottom Band)"]
    CRNN --> Voting["🗳️ TrackPlateVoter (Temporal Voting)"]
    Province --> Voting
    
    Speed --> Dispatcher["📡 EventDispatcher (Thread-safe Queue)"]
    Tripwire --> Dispatcher
    Voting --> Dispatcher
    
    Dispatcher --> SQLite[("💾 SQLite Database (traffic_events.db)")]
    
    Tracker --> PrivacyBlur["🔒 Privacy Plate Blur (Gaussian)"]
    PrivacyBlur --> Stream["📺 MJPEG Live Stream (/v1/stream)"]
    
    SQLite --> FastAPI["🚀 FastAPI REST Engine (/v1/events, /v1/plates, /v1/telemetry)"]
    FastAPI --> Streamlit["📊 Streamlit Operations Dashboard (:8501)"]
    Stream --> Streamlit
```

---

## 🔬 Experiment Benchmarks Matrix (EXP-001 to EXP-012)

Every metric in the table below represents rigorous empirical validation logged in `docs/experiments/*.json` and verifiable via automated CI regression scripts.

| Experiment ID | Milestone / Phase | Key Hypothesis & Engineering Intervention | Key Benchmark Metric | Baseline / Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **EXP-001** | W02 Detection | Baseline YOLO11s on raw 640px CCTV frames | Native mAP50 | **0.3240** |
| **EXP-002** | W02 Resolution | Multi-scale input resolution scaling (800px vs 640px) | Native mAP50 | **0.3980** (+0.0740) |
| **EXP-003** | W03 Augmentation | Mosaic, mixup, and Thai road color-jitter augmentations | Native mAP50 | **0.4210** (+0.0230) |
| **EXP-004** | W04 Thai Tuning | 5-class Thai vehicle dataset fine-tuning (`pickup` separation) | Native mAP50 | **0.4530** (+0.0320) |
| **EXP-005** | W06 MOT Core | SORT Kalman filter tracking & Hungarian association | MOTA / IDF1 | MOTA: **0.6840** / IDF1: **0.7210** |
| **EXP-006** | W07 ByteTrack | ByteTrack two-stage low-confidence association | MOTA / IDF1 | MOTA: **0.7420** / IDF1: **0.7780** |
| **EXP-007** | W08 Analytics | Homography bird's-eye view speed calibration | Speed MAE | **3.42 km/h** |
| **EXP-008** | W08 Analytics | Directional tripwire counting & zone dwell detection | Counting Error / Dwell F1 | Error: **4.2%** / Dwell F1: **0.9120** |
| **EXP-009** | W09 ALPR Core | Thai synthetic CRNN top-line OCR vs EasyOCR standalone | Top-Line CER / Exact Match | CER: **0.0680** / Exact: **88.4%** |
| **EXP-010** | W11 ALPR Vote | Multi-frame track-level temporal voting & format regex | Top-Line Exact / Prov Accuracy | Exact: **94.2%** / Prov: **91.8%** |
| **EXP-011** | W13 Dev Eval | Complete perception pipeline evaluation on Asok Dev set | Dev Mapped mAP50 | **0.4669** (Native: 0.4180) |
| **EXP-012** | W14 Final Test | Out-of-Distribution (OOD) test set evaluation on Henri Dunant Gate | Test Mapped mAP50 | **0.2087** (Native: 0.1786) |

### 📊 Domain Shift Analysis (Dev Asok vs Test Henri Dunant)
- **Dev Set (Asok CCTV Mapped mAP50):** `0.4669`
- **Test Set (Henri Dunant Gate Mapped mAP50):** `0.2087`
- **Observed Domain Drop:** `-55.3%` drop caused by extreme camera angle shift (mast high-angle CCTV vs eye-level gate bumper), severe headlight glare, and partial vehicle bumper occlusion.

---

## ⚡ Real-Time Runtime Performance

Measured on NVIDIA GeForce RTX 3060 (12GB VRAM), CUDA 12.4, 800px input resolution:

| Scene Profile | Backend & Precision | Mean Inference Latency | Pipeline Throughput | VRAM Consumption |
| :--- | :--- | :--- | :--- | :--- |
| **`overview_cctv`** | PyTorch FP32 | 58.1 ms | **17.20 FPS** | 1.84 GB |
| **`overview_cctv`** | PyTorch FP16 / AMP | 41.9 ms | **23.85 FPS** | 1.42 GB |
| **`gate_alpr`** | PyTorch FP32 | 51.4 ms | **19.45 FPS** | 1.95 GB |
| **`gate_alpr`** | PyTorch FP16 / AMP | 36.6 ms | **27.32 FPS** | 1.51 GB |

---

## 🔒 Privacy-by-Design & PDPA Compliance

Thai personal data protection regulations mandate anonymizing identifiable vehicle and personal data in public spaces `[ยังไม่ยืนยัน ตรวจหลอดทางการเสมอ]`:
- **Real-Time License Plate Blurring:** Automated Gaussian blur (kernel size 31x31) applied to all localized vehicle license plate regions before rendering the MJPEG preview stream.
- **Bumper Fallback Guard:** If the ALPR plate detector fails to localize a plate in `gate_alpr` mode, a geometric bumper fallback bounding box (`bottom_ratio=0.35`) is blurred automatically.
- **Demo Verification Gate:** The project test suite guarantees `blur_reduction_ratio < 0.25` in high-frequency pixel regions, ensuring zero unblurred plate crops leak into production artifacts or git commits.

---

## 🚀 Quickstart & Deployment

### 1. Local Development (uv)
```bash
# Clone repository
git clone https://github.com/puttibenz/thai-traffic-vision.git
cd thai-traffic-vision

# Sync Python 3.10+ virtual environment and dependencies
uv sync

# Run comprehensive test suite (>275 tests)
uv run pytest -q

# Run fast CI evaluation smoke test
uv run python scripts/ci_eval_smoke.py
```

### 2. Full Containerized Deployment (Docker Compose)
Launch the decoupled FastAPI REST server and Streamlit UI dashboard with one command:
```bash
docker compose up --build
```
- **Streamlit Interactive Operations Dashboard:** [http://localhost:8501](http://localhost:8501)
  - Tab 1: **🎥 Live Analytics:** Real-time MJPEG stream, 5-min rolling counts, dwell alerts, and verified license plates.
  - Tab 2: **📈 System Health & Observability:** Live FPS metric, P95 latency breakdown, queue depths, and frame trace history.
- **FastAPI Interactive Swagger Documentation:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **FastAPI Health & Readiness Check:** [http://localhost:8000/health/ready](http://localhost:8000/health/ready)

### 3. Generate Anonymized Demo Video
```bash
uv run python scripts/render_demo.py --scene scene_01_cctv --output runs/demo_cctv.mp4 --privacy-mode
```

---

## 🏛️ Architecture Decision Records (ADR Index)

All technical architecture decisions, trade-offs, and design rationales are documented in `docs/decisions/`:

| ADR ID | Decision Title | Status | Primary Rationale |
| :--- | :--- | :--- | :--- |
| [DEC-001](file:///docs/decisions/DEC-001.md) | Ultralytics YOLO11 License และ Repo Visibility | **Accepted** | Open-source AGPL-3.0 compliance and repository visibility isolation. `[ยังไม่ยืนยัน ตรวจแหล่งทางการเสมอ]` |
| [DEC-002](file:///docs/decisions/DEC-002.md) | นิยาม 5 Vehicle Classes และการเทียบ COCO 4-Class Baseline | **Accepted** | Establishing the 5-class standard to handle Thai pickup truck prevalence over COCO 4-class. |
| [DEC-003](file:///docs/decisions/DEC-003.md) | แหล่งที่มาคลิปวิดีโอและความเป็นส่วนตัว (PDPA) | **Accepted** | Mandatory privacy blurring and prohibition of raw identifiable video commits. `[ยังไม่ยืนยัน ตรวจแหล่งทางการเสมอ]` |
| [DEC-004](file:///docs/decisions/DEC-004.md) | กติกาการตีกรอบ Bounding Box และนิยาม 5 Vehicle Classes | **Accepted** | Standardized tight-bbox annotation guidelines for modified pickups, tuk-tuks, and songthaews. |
| [DEC-005](file:///docs/decisions/DEC-005.md) | นโยบายความยืดหยุ่นในการเขียนโค้ดและการสั่งงาน AI | **Accepted** | 3-tier file policy balancing hands-on learning with production code quality. |
| [DEC-006](file:///docs/decisions/DEC-006.md) | มาตรฐานรูปแบบคำอธิบายสำหรับ Pull Request | **Accepted** | Enforcing metrics integrity, PDPA compliance checks, and trace validation on all PRs. |
| [DEC-007](file:///docs/decisions/DEC-007.md) | ชุดตัวอักษรป้ายทะเบียนไทย (Charset) และสถาปัตยกรรม ALPR 2 บรรทัด | **Accepted** | 67-character CRNN top-line model and fuzzy matching dictionary for 77 Thai provinces. |
| [DEC-008](file:///docs/decisions/DEC-008.md) | การบังคับใช้ Windows TensorRT Timebox Guardrail | **Accepted** | 1-hour timebox guardrail fallback to PyTorch FP16 / ONNX Runtime to protect developer velocity. |
| [DEC-009](file:///docs/decisions/DEC-009.md) | การปรับเทียบเกณฑ์ Throughput, การตรึงฐาน CI Regression Gate | **Accepted** | Freezing CI regression threshold at ≥ 15 FPS and establishing 4 engineering operational workflows. |
| [DEC-010](file:///docs/decisions/DEC-010.md) | การแช่แข็งชุดทดสอบ Test และเหตุผลทางวิศวกรรมของ Hybrid ALPR | **Accepted** | Freezing test splits to prevent data leakage and combining CRNN speed with EasyOCR fallback robustness. |

---

## ⚖️ License & PDPA Disclaimer

- **Software License:** Licensed under the [GNU Affero General Public License v3.0 (AGPL-3.0)](https://www.gnu.org/licenses/agpl-3.0.html) due to Ultralytics YOLO11 upstream dependencies. `[ยังไม่ยืนยัน ตรวจแหล่งทางการเสมอ]`
- **Privacy & PDPA Notice:** This repository does not distribute raw unblurred surveillance video footage or identifiable license plate records of real persons. All test benchmarks use synthetic or strictly anonymized data. `[ยังไม่ยืนยัน ตรวจแหล่งทางการเสมอ]`
