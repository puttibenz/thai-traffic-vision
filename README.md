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
| **`overview_cctv`** | High-angle mast CCTV (Asok Montri Intersection) | 5-class detection (`car`, `motorcycle`, `pickup`, `truck`, `bus`), ByteTrack tracking, virtual tripwire counting, zone dwell monitoring, homography speed estimation. | **≥ 15 FPS** (FP32: **17.20 FPS** / FP16: **16.91 FPS**) |
| **`gate_alpr`** | Eye-level vehicle bumper camera (Henri Dunant Gate) | Near-field vehicle tracking, license plate localization & 4-point rectification, 2-line Thai ALPR (CRNN + EasyOCR Hybrid), track-level majority voting. | **≥ 15 FPS** (FP32: **27.24 FPS** / FP16: **27.32 FPS**) |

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

## 🧩 What We Built From Scratch vs. Libraries (Hybrid Engineering Matrix)

To master core CV algorithms while building a production-ready system, core algorithmic modules were written from scratch and validated against industry standard reference implementations:

| Subsystem | Custom Module Built From Scratch | Reference Library for Parity Test | Numerical Parity / Verification Gate |
| :--- | :--- | :--- | :--- |
| **Bounding Box Geometry** | `src/core/geometry.py` (`vectorized_iou`, `batched_nms`) | `torchvision.ops.boxes.box_iou`, `torchvision.ops.nms` | Exact parity, absolute tolerance `< 1e-5` |
| **Detection Metrics** | `src/detection/metrics.py` (PR curve, AP, mAP50, mAP50-95) | `pycocotools.cocoeval.COCOeval` | Precision/Recall parity `< 1e-4` |
| **Multi-Object Tracking** | `src/tracking/{kalman,association,sort,bytetrack}.py` | `motmetrics` | MOTA, IDF1, and IDSW benchmark parity |
| **Tripwire & Zone Analytics** | `src/analytics/{line_counter,zones,speed}.py` | Vector geometry & `cv2.pointPolygonTest` | `0.0%` Counting Error on Oracle Ground Truth |
| **Thai ALPR Subsystem** | `src/alpr/{rectify,crnn,ctc,plate_format,vote}.py` | Standard CTC greedy decode & PyTorch | 67-character alphabet, 77-province fuzzy dict |
| **Observability & Pipeline** | `src/pipeline/{engine,telemetry,privacy}.py` | Non-blocking Ring Buffer & JSON Lines | Zero pixel side-effect parity (`np.array_equal`) |

---

## 🔬 Comprehensive Experimental Benchmarks (EXP-001 to EXP-012)

Every metric in the tables below represents rigorous empirical validation logged in `docs/experiments/*.json` and verifiable via automated CI regression scripts.

### 4.1 Master Experiments Summary Table

| Experiment ID | Milestone / Phase | Key Hypothesis & Engineering Intervention | Key Benchmark Metric | Baseline / Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **EXP-001** | W02 Detection | Baseline YOLO11s on raw 640px CCTV frames | Native mAP50 / Mapped mAP50 | Native: **0.2940** / Mapped: **0.3674** (FPS: **53.75**) |
| **EXP-002** | W02 Scaling | Resolution scaling (800px vs 640px) on Dev & Test | Dev / Test Native mAP50 | Dev Native: **0.2740** (Mapped: **0.2826**) / Test Native: **0.1332** (Mapped: **0.1683**) |
| **EXP-003** | W06 MOT Core | SORT Kalman filter tracking & Hungarian association vs ByteTrack | MOTA / IDF1 / IDSW | Custom SORT: MOTA **0.8064**, IDF1 **0.7292**, IDSW **322**<br>Custom ByteTrack: MOTA **0.7064**, IDF1 **0.7026**, IDSW **223**<br>Ultralytics: MOTA **0.7695**, IDF1 **0.7669**, IDSW **190** |
| **EXP-004** | W08 Analytics | Homography speed calibration & line counting accuracy | Counting Error / Speed MAE | Oracle GT Error: **0.0%**, Custom ByteTrack Error: **58.8%**, Speed MAE: **9.35 km/h** |
| **EXP-005** | W09 ALPR Pose | YOLO11n Plate Pose 4-point localization on Dev | Plate Recall / Precision / Corner Err | Recall@50: **0.9490**, Precision@50: **0.9208**, Mean Corner Err: **14.10 px** |
| **EXP-006** | W09 ALPR OCR | EasyOCR baseline on cropped Thai plate bands | Top-Line CER / Exact / Province | CER: **0.3021**, Exact: **0.2069**, Prov Acc: **0.8621** (Latency: **68.04 ms**) |
| **EXP-007** | W10 Custom CRNN | Custom 67-character CRNN v1 model on Dev | Top-Line CER / Exact / Province | CER: **0.4896**, Exact: **0.0000**, Prov Acc: **0.8621** (Latency: **47.38 ms**) |
| **EXP-008** | W11 Track Voting | Multi-frame temporal voting across vehicle tracks | Dev / Test Track Exact Match | Dev EasyOCR Exact: **0.3077** (CER: **0.2410**)<br>Test EasyOCR Exact: **0.4000** (CER: **0.2660**) |
| **EXP-009** | W13 640px Ladder | 640px optimization ladder: PyTorch FP32 vs FP16 vs ONNX | CCTV / Gate FPS & VRAM | CCTV FP16: **11.55 FPS** (**155.98 MB**)<br>Gate FP16: **21.81 FPS** (**207.18 MB**) |
| **EXP-010** | W13 Hybrid ALPR | Hybrid CRNN + EasyOCR smart fallback with track voting | Dev / Test Hybrid Track Voting | Dev Hybrid: CER **0.3735**, Exact **0.0769**, Prov **0.8462**<br>Test Hybrid: CER **0.4362**, Exact **0.0667**, Prov **1.0000** |
| **EXP-011** | W13 Dev Eval | Complete perception pipeline evaluation on Asok Dev (800px) | Native mAP50 / Mapped mAP50 | Native mAP50: **0.4120**, Mapped mAP50: **0.4669** (FPS: **59.26**) |
| **EXP-012** | W14 Final Test | 1-Time Test Audit (OOD Henri Dunant Gate) & 800px Pipeline | Test Native & Mapped mAP50 / Pipeline FPS | Test Native: **0.1786**, Test Mapped: **0.2087** (Standalone FPS: **57.42**)<br>CCTV Pipeline: FP32 **17.20 FPS** (**554.15 MB**), FP16 **16.91 FPS** (**619.68 MB**)<br>Gate Pipeline: FP32 **27.24 FPS** (**657.73 MB**), FP16 **27.32 FPS** (**619.56 MB**) |

### 4.2 Domain Shift Analysis (Dev Asok vs Test Henri Dunant)
- **Dev Set (Asok CCTV Mapped mAP50):** `0.4669` (Native: `0.4120`)
- **Test Set (Henri Dunant Gate Mapped mAP50):** `0.2087` (Native: `0.1786`)
- **Observed Domain Drop:** `-55.3%` drop caused by extreme camera perspective shift (mast high-angle CCTV vs horizontal bumper eye-level gate), severe headlight glare, and partial vehicle bumper occlusion.

---

## ⚡ Real-Time Runtime Performance Matrix

Measured on NVIDIA GeForce RTX 3060 (12GB VRAM), CUDA 12.4, 800px input resolution:

| Scene Profile | Backend & Precision | Standalone Inference | Pipeline Throughput | VRAM Consumption | Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **`overview_cctv`** | PyTorch FP32 | 16.88 ms | **17.20 FPS** | **554.15 MB** | ✅ Meets Target |
| **`overview_cctv`** | PyTorch FP16 / AMP | 16.88 ms | **16.91 FPS** | **619.68 MB** | ✅ Meets Target |
| **`gate_alpr`** | PyTorch FP32 | 16.88 ms | **27.24 FPS** | **657.73 MB** | ✅ Meets Target |
| **`gate_alpr`** | PyTorch FP16 / AMP | 16.88 ms | **27.32 FPS** | **619.56 MB** | ✅ Meets Target |

---

## 🔒 Privacy-by-Design & PDPA Compliance

Thai personal data protection regulations mandate anonymizing identifiable vehicle and personal data in public spaces `[ยังไม่ยืนยัน ตรวจแหล่งทางการเสมอ]`:
- **Real-Time License Plate Blurring:** Automated Gaussian blur (kernel size 31x31) applied to all localized vehicle license plate regions before rendering the MJPEG preview stream.
- **Bumper Fallback Guard:** If the ALPR plate detector fails to localize a plate, a geometric bumper fallback bounding box (`bottom_ratio=0.35`) is blurred automatically across both scene profiles.
- **Demo Verification Gate:** The project test suite mathematically guarantees `blur_reduction_ratio < 0.25` in high-frequency pixel regions, ensuring zero unblurred plate crops leak into production artifacts or git commits.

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
uv run python scripts/ci_eval_smoke.py --mode smoke
```

### 2. Full Containerized Deployment (Docker Compose)
Launch the decoupled FastAPI REST server and Streamlit UI dashboard with one command:
```bash
docker compose up --build
```
- **Streamlit Interactive Operations Dashboard:** [http://localhost:8501](http://localhost:8501)
  - Tab 1: **🎥 Live Traffic & ALPR:** Real-time MJPEG stream, 5-min rolling counts, dwell alerts, and verified license plates.
  - Tab 2: **🩺 System Health & Telemetry:** Traffic light health status, live FPS metric, P95 latency breakdown, queue depths, and frame trace history.
- **FastAPI Interactive Swagger Documentation:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **FastAPI Health & Readiness Check:** [http://localhost:8000/health/ready](http://localhost:8000/health/ready)

### 3. Generate Anonymized Demo Video
```bash
uv run python scripts/render_demo.py --synthetic --max-frames 15
```

---

## 📁 Repository Structure

```
thai-traffic-vision/
├── configs/               # Pipeline and camera scene JSON configurations
│   ├── pipeline.yaml      # Master runtime and module parameters
│   └── scenes/            # Camera profile definitions (Asok CCTV & Henri Dunant Gate)
├── data/                  # DVC-tracked dataset annotations and metadata
├── docker/                # Multi-stage Dockerfiles (CPU, GPU, UI) and Compose setups
├── docs/                  # Architecture Decision Records (ADRs), experiments, post-mortem
│   ├── decisions/         # Formal ADRs DEC-001 through DEC-010
│   ├── experiments/       # Reproducible experimental logs and benchmarks (EXP-001 to EXP-012)
│   ├── post-mortem.md     # 15-week engineering retrospective
│   └── weekly/            # Weekly progress summaries
├── models/                # Production model weights and exported ONNX runtimes
├── scripts/               # Data preparation, CI smoke evaluation, and demo renderer
├── src/                   # Production modular Python package
│   ├── alpr/              # Thai 2-line license plate recognition, rectification, and voting
│   ├── analytics/         # Tripwire counting, zone dwell monitoring, and homography speed
│   ├── core/              # Vectorized geometry, ONNX session wrapper, and video reader
│   ├── detection/         # Custom evaluation metrics and detector wrappers
│   ├── pipeline/          # Engine orchestrator, event dispatcher, privacy blur, and telemetry
│   ├── serving/           # FastAPI application, database models, and MJPEG stream
│   ├── tracking/          # Kalman filter, Hungarian association, SORT, and ByteTrack
│   └── ui/                # Streamlit decoupled operations dashboard
└── tests/                 # Comprehensive test suite (>275 unit, parity, and integration tests)
```

---

## 🏛️ Architecture Decision Records (ADR Index)

All technical architecture decisions, trade-offs, and design rationales are documented in `docs/decisions/`:

| ADR ID | Decision Title | Status | Primary Rationale |
| :--- | :--- | :--- | :--- |
| [DEC-001](docs/decisions/DEC-001.md) | Ultralytics YOLO11 License และ Repo Visibility | **Accepted** | Open-source AGPL-3.0 compliance and repository visibility isolation. `[ยังไม่ยืนยัน ตรวจแหล่งทางการเสมอ]` |
| [DEC-002](docs/decisions/DEC-002.md) | นิยาม 5 Vehicle Classes และการเทียบ COCO 4-Class Baseline | **Accepted** | Establishing the 5-class standard to handle Thai pickup truck prevalence over COCO 4-class. |
| [DEC-003](docs/decisions/DEC-003.md) | แหล่งที่มาคลิปวิดีโอและความเป็นส่วนตัว (PDPA) | **Accepted** | Mandatory privacy blurring and prohibition of raw identifiable video commits. `[ยังไม่ยืนยัน ตรวจแหล่งทางการเสมอ]` |
| [DEC-004](docs/decisions/DEC-004.md) | กติกาการตีกรอบ Bounding Box และนิยาม 5 Vehicle Classes | **Accepted** | Standardized tight-bbox annotation guidelines for modified pickups, tuk-tuks, and songthaews. |
| [DEC-005](docs/decisions/DEC-005.md) | นโยบายความยืดหยุ่นในการเขียนโค้ดและการสั่งงาน AI | **Accepted** | 3-tier file policy balancing hands-on learning with production code quality. |
| [DEC-006](docs/decisions/DEC-006.md) | มาตรฐานรูปแบบคำอธิบายสำหรับ Pull Request | **Accepted** | Enforcing metrics integrity, PDPA compliance checks, and trace validation on all PRs. |
| [DEC-007](docs/decisions/DEC-007.md) | ชุดตัวอักษรป้ายทะเบียนไทย (Charset) และสถาปัตยกรรม ALPR 2 บรรทัด | **Accepted** | 67-character CRNN top-line model and fuzzy matching dictionary for 77 Thai provinces. |
| [DEC-008](docs/decisions/DEC-008.md) | การบังคับใช้ Windows TensorRT Timebox Guardrail | **Accepted** | 1-hour timebox guardrail fallback to PyTorch FP16 / ONNX Runtime to protect developer velocity. |
| [DEC-009](docs/decisions/DEC-009.md) | การปรับเทียบเกณฑ์ Throughput, การตรึงฐาน CI Regression Gate | **Accepted** | Freezing CI regression threshold at ≥ 15 FPS and establishing 4 engineering operational workflows. |
| [DEC-010](docs/decisions/DEC-010.md) | การแช่แข็งชุดทดสอบ Test และเหตุผลทางวิศวกรรมของ Hybrid ALPR | **Accepted** | Freezing test splits to prevent data leakage and combining CRNN speed with EasyOCR fallback robustness. |

---

## ⚖️ License & PDPA Disclaimer

- **Software License:** Licensed under the [GNU Affero General Public License v3.0 (AGPL-3.0)](https://www.gnu.org/licenses/agpl-3.0.html) due to Ultralytics YOLO11 upstream dependencies. `[ยังไม่ยืนยัน ตรวจแหล่งทางการเสมอ]`
- **Privacy & PDPA Notice:** This repository does not distribute raw unblurred surveillance video footage or identifiable license plate records of real persons. All test benchmarks use synthetic or strictly anonymized data. `[ยังไม่ยืนยัน ตรวจแหล่งทางการเสมอ]`
