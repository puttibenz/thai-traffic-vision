# Weekly Recap — Week 14: Streamlit Dashboard, Dockerization & CI Regression Gate

- **ช่วงเวลา:** Week 14 (Milestone 14 / สัปดาห์ที่ 3 ของเฟส 4: System Integration & Serving)
- **สถานะ:** สำเร็จตามเป้าหมายครบถ้วนทั้ง 4 Issues (#82 ถึง #85)
  - Unit & Integration Tests: ผ่าน 100% ครบทุกชุดการทดสอบ ($\ge 256$ tests ผ่านทั้งหมด, Zero Regression)
  - Code Quality & Linting: `uv run ruff check .` ผ่าน 100% (All checks passed!)
  - การแยกระบบ UI/API ด้วยสถาปัตยกรรม Decoupled HTTP REST เพื่อประหยัด RAM บนเครื่อง 16GB
  - ตรวจรับรองระบบคอนเทนเนอร์ (CPU/GPU) พร้อม WSL2 Configuration Guard เพื่อป้องกัน Memory OOM
  - การติดตั้ง CI Smoke Regression Gate รันอัตโนมัติบน GitHub Actions ($< 60$ วินาทีโดยไม่ต้องมีไฟล์โมเดลขนาดใหญ่)
  - รายงานผลการทดลองจริง 1-Time Detection Audit และ 800px Benchmark บันทึกใน [`docs/experiments/EXP-012.md`](../experiments/EXP-012.md)

---

## 1. งานที่ทำสำเร็จตามเป้าหมาย (Deliverables)

1. **Streamlit Interactive Dashboard & Decoupled API Client ([`src/ui/app.py`](../../src/ui/app.py), [`tests/test_ui.py`](../../tests/test_ui.py) — Issue #82 / W14-1):**
   * พัฒนาหน้าแดชบอร์ดแบบโต้ตอบด้วย Streamlit:
     - แยกระบบ UI ออกจากโมเดล ML อย่างเด็ดขาด (Decoupled Architecture) โดยติดต่อ Backend API ผ่าน `httpx` REST เท่านั้น ทำให้ UI Container มีขนาดเล็กและใช้หน่วยความจำต่ำมาก
     - แสดงสตรีมวิดีโอสดพร้อมคำอธิบายแบบเรียลไทม์ผ่าน MJPEG `<img src="...">` tag เชื่อมโยงกับ Backend Endpoint
     - แสดงกราฟแท่งแบบเลื่อนเวลา 5 นาที (5-Min Rolling Counts by Class) แยกตามประเภทยานพาหนะ และตารางแจ้งเตือนรถจอดแช่ในโซนห้ามหยุด
     - แสดงตารางตรวจสอบป้ายทะเบียน (ALPR Review Table) พร้อมปุ่มค้นหา/กรองตามจังหวัดและสถานะ Needs Review และแสดงภาพป้ายทะเบียนที่ครอบตัดจริง (Plate Crop) ขนาด $240 \times 110$
   * เพิ่ม Endpoint `active_job_id` ใน `GET /health/ready` ของ FastAPI ([`src/serving/app.py`](../../src/serving/app.py)) เพื่อให้ UI กู้คืนสถานะงานที่กำลังทำงานอยู่ได้อัตโนมัติหลังกด Refresh หน้าจอ
   * สร้างชุดทดสอบ [`tests/test_ui.py`](../../tests/test_ui.py) ครอบคลุม 7 tests (AST ML import guard, MockTransport API helpers, Color space conversion, Rolling time buckets, Summary KPI computation)

2. **Dockerization, Compose Orchestration & WSL2 16GB RAM Guard ([`docker/`](../../docker/), [`docker-compose.yml`](../../docker-compose.yml) — Issue #83 / W14-2):**
   * สร้างไฟล์แนะนำการตั้งค่าทรัพยากรเครื่อง [`docker/wslconfig.example`](../../docker/wslconfig.example) สำหรับผู้ใช้ Windows WSL2 ที่มี RAM 16GB โดยจำกัด VM Memory ที่ 6GB, 4 vCPUs, และ Swap 2GB เพื่อป้องกัน OOM Crash
   * สร้าง `docker/Dockerfile.cpu` (Base `python:3.11-slim`), `docker/Dockerfile.gpu` (Base `pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime`), และ `docker/Dockerfile.ui` (Lightweight Pure REST Dashboard)
   * สร้าง `docker-compose.yml` บริหารจัดการ 3 เซอร์วิสหลัก:
     1. `api` (FastAPI backend + Pipeline Engine) จำกัด RAM ไม่เกิน 4GB
     2. `ui` (Streamlit dashboard) จำกัด RAM ไม่เกิน 1GB พร้อม Healthcheck dependency รอ `api` พร้อมทำงาน
     3. `mediamtx` (RTSP / RTMP server) จำกัด RAM ไม่เกิน 512MB
     - ยอดรวมหน่วยความจำสูงสุด 5.5GB สอดคล้องกับขอบเขต 6GB ของ WSL2 Guard

3. **CI Smoke Regression Gate & Fast Synthetic Pipeline ([`scripts/ci_eval_smoke.py`](../../scripts/ci_eval_smoke.py), [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml), [`tests/test_ci_eval_smoke.py`](../../tests/test_ci_eval_smoke.py) — Issue #84 / W14-3):**
   * พัฒนาสคริปต์ตรวจสอบการถดถอยของระบบ `scripts/ci_eval_smoke.py` รองรับ 2 โหมด:
     - `--mode smoke`: สร้างคลิปวิดีโอสังเคราะห์ 15 เฟรมใน temp directory รันไปป์ไลน์ครบวงจร (Detector, Tracker, Line Counter, ALPR) บน CPU จบภายใน 0.54-0.59 วินาที [วัดจริงบน CPU] (ไม่พึ่งพาไฟล์ weights ขนาดใหญ่หรือวิดีโอดิบ)
     - `--mode full-dev`: ตรวจสอบความถูกต้องของโมเดลจริงบนเครื่อง Local เทียบกับเกณฑ์ Benchmark Dev Targets (mapped mAP50 >= 0.45, FPS >= 25)
   * เพิ่มขั้นตอนการตรวจ CI Smoke Gate ลงใน GitHub Actions Workflow ([`.github/workflows/ci.yml`](../../.github/workflows/ci.yml))
   * สร้างชุดทดสอบ [`tests/test_ci_eval_smoke.py`](../../tests/test_ci_eval_smoke.py) ครอบคลุม 5 tests

4. **Export ONNX v4, Final 1-Time Test Split Audit & 800px Pipeline Benchmark ([`models/yolo11s_thai_v4.onnx`](../../models/yolo11s_thai_v4.onnx), [`docs/experiments/EXP-012.md`](../experiments/EXP-012.md) — Issue #85 / W14-4):**
   * ส่งออกโมเดล YOLO11s v4 สู่ ONNX ความละเอียด 800px (`models/yolo11s_thai_v4.onnx`) ผ่านการตรวจสอบ Parity กับ PyTorch
   * ดำเนินการประเมินผลตัวตรวจจับบนชุดทดสอบสุดท้าย (`test` split — `scene_02_gate` 240 เฟรม) เพียงครั้งเดียวตามกฎ DEC-010 โดยไม่มีการ Tune threshold ย้อนหลัง
   * รันการวัดผลความเร็วและทรัพยากรทั้งระบบ (End-to-End Pipeline Profiling) บนความละเอียด 800px ทั้งสองฉากและบันทึกผลลง `docs/experiments/EXP-012-pipeline-benchmark.json`

---

## 2. สรุปผลการประเมินทางวิศวกรรม (Empirical Engineering Results)

### 2.1 1-Time Detection Audit บนชุด Test (EXP-012)

*ประเมินบนชุด `test` (`scene_02_gate` 240 เฟรม) ที่ความละเอียด `imgsz=800` ด้วย Batched NMS:*

| ตัวชี้วัด | 5-Class Native | 4-Class Mapped | หมายเหตุ |
|---|:---:|:---:|---|
| **mAP@50** | **0.1786** | **0.2087** | ล็อกเป็นผลการประเมินชุด Test ทางการ |
| **mAP@50-95** | **0.1044** | **0.1216** | ประเมินความแนบชิดของกรอบ |
| **Inference FPS** | **57.42 FPS** | **57.42 FPS** | เร็วกว่าเกณฑ์ Real-time 2.3 เท่า |
| **Truck Recall@50** | **69.33%** | **69.33%** | ตรวจจับรถใหญ่ได้ดีเยี่ยม |
| **Car Recall@50** | **56.47%** | **64.44%** | รถเก๋งและปิคอัพหน้าด่าน |

### 2.2 Real-time Pipeline Throughput & VRAM (800px บน RTX 3060)

| ฉากและโปรไฟล์กล้อง | Backend | Pipeline FPS (Async) | Peak VRAM (MB) | Frame Total Time (ms) |
|---|---|:---:|:---:|:---:|
| **`scene_01_cctv`** (overview_cctv) | PyTorch FP32 | **17.20** | 554.15 MB | 58.14 ms |
| **`scene_01_cctv`** (overview_cctv) | PyTorch FP16 | **16.91** | 619.68 MB | 59.12 ms |
| **`scene_02_gate`** (gate_alpr) | PyTorch FP32 | **27.24** | 657.73 MB | 36.72 ms |
| **`scene_02_gate`** (gate_alpr) | PyTorch FP16 | **27.32** | 619.56 MB | 36.60 ms |

---

## 3. บทเรียนและข้อสรุปทางวิศวกรรม (Engineering Lessons Learned)

1. **สถาปัตยกรรม Decoupled Frontend/Backend สำคัญอย่างยิ่งต่อระบบ Embedded/Edge:**
   - การแยก Streamlit Dashboard ออกเป็น REST Client บริสุทธิ์ ทำให้ Container ของ UI ไม่ต้องติดตั้ง PyTorch, CUDA หรือ ONNX Runtime ช่วยลดขนาด Container และประหยัด RAM บนเครื่อง 16GB [ประมาณการ Memory Limit ของ UI Container อยู่ที่ 1GB]
2. **การป้องกัน OOM บนระบบ Development (WSL2 Guard):**
   - การตั้งค่า `.wslconfig` เพื่อจำกัดหน่วยความจำ VM ไว้ที่ 6GB ช่วยป้องกันไม่ให้ Docker หรือสคริปต์ประมวลผลดึง RAM จนทำให้ Windows Host ค้างหรือ BSOD
3. **การทดสอบแบบ Synthetic Fast Smoke ใน CI/CD:**
   - การจำลองข้อมูลวิดีโอและผลการตรวจจับแบบ Synthetic ใน `scripts/ci_eval_smoke.py` ทำให้เราสามารถทดสอบตรรกะของ Pipeline ทั้งหมด (NMS, ByteTrack, Line Crossing, Voter, Database Ingestion) บน GitHub Actions ได้ภายในเวลาเพียง 0.54-0.59 วินาที [วัดจริงบน CPU] โดยไม่ต้องเก็บไฟล์โมเดลขนาดใหญ่ไว้ใน Git Repository
4. **ความซื่อสัตย์ของตัวเลขและการจัดการ Domain Shift (DEC-010 Compliance):**
   - การยึดมั่นในการรันชุด `test` เพียง 1 ครั้ง ทำให้ได้ตัวเลขที่เป็นความจริงทางวิศวกรรม ไม่มีการหลอกตัวเองด้วยการ Overfit ไปป์ไลน์บนชุดทดสอบสุดท้าย
