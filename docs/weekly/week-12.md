# Weekly Recap — Week 12: Threaded Pipeline Engine + FastAPI + SQLite + RTSP Simulation

- **ช่วงเวลา:** Week 12 (สัปดาห์แรกของเฟส 4: System Integration & Serving — Milestone 12)
- **สถานะ:** สำเร็จตามเป้าหมายครบถ้วนทั้ง 6 Issues (#64 ถึง #69)
  - Unit & Integration Tests ผ่าน 100% (เพิ่มใหม่ 36 tests, รวมทั้งโปรเจกต์ 225/225 tests ผ่านทั้งหมด, Zero Regression)
  - Code Quality & Linting: `uv run ruff check src/ tests/ scripts/` ผ่าน 100% (All checks passed!)
  - โครงสร้างระบบสตรีมมิ่ง วิดีโอไปป์ไลน์ เธรดแยกสำหรับ ALPR ฐานข้อมูล SQLite และ REST API / MJPEG Live Stream พร้อมใช้งานครบวงจร

---

## 1. งานที่ทำสำเร็จตามเป้าหมาย (Deliverables)

1. **Threaded FrameReader with Drop-Oldest Queue ([`src/core/video.py`](../../src/core/video.py) — Issue #64 / W12-1):**
   * ออกแบบคลาส `FrameReader` ทำงานบน Thread แยกพร้อมคิวขนาดคงที่ (`max_queue_size`) ใช้นโยบาย Drop-Oldest เมื่อคิวเต็ม เพื่อรักษา Real-time Low Latency
   * รองรับ Pacing ควบคุมความเร็วการอ่านเฟรมตาม FPS ของวิดีโอ (สำหรับจำลอง Real-time playback)
   * รองรับ Auto-reconnect อัตโนมัติด้วย Exponential Backoff เมื่อสตรีมขาดหาย สำหรับ URL จำพวก `rtsp://` และ `http://`
   * สร้างชุดทดสอบ [`tests/test_video.py`](../../tests/test_video.py) ครอบคลุม 7 tests (Deterministic read, Drop-oldest, Exhaustion, Reconnect guard)

2. **SQLite Database & SQLModel Persistence ([`src/serving/schemas.py`](../../src/serving/schemas.py), [`src/serving/db.py`](../../src/serving/db.py) — Issue #65 / W12-2):**
   * ออกแบบ Data Models ด้วย `SQLModel`: `Job` (สถานะงาน), `CrossingEvent` (การตัดเส้นนับรถ), `StopEvent` (การจอดรถในโซน), และ `PlateRead` (ผลอ่านป้ายทะเบียนระดับ Track)
   * พัฒนาฟังก์ชัน Database Engine & Session Generator รองรับ SQLite Concurrency (`StaticPool` และ `check_same_thread=False` สำหรับ In-Memory / Threaded Worker)
   * พัฒนา CRUD Helpers สำหรับ Upsert `PlateRead` ตาม `(job_id, track_id)` เมื่อผลการโหวตมีการเปลี่ยนแปลง และ Query ข้อมูลแบบ Filter / Pagination
   * สร้างชุดทดสอบ [`tests/test_db.py`](../../tests/test_db.py) ครอบคลุม 7 tests (Lifecycle, Unified events query, Repeated upserts idempotency, Time & class filtering, Missing job handling)

3. **Privacy Blurring & In-Memory Event Dispatcher ([`src/pipeline/privacy.py`](../../src/pipeline/privacy.py), [`src/pipeline/events.py`](../../src/pipeline/events.py) — Issue #66 / W12-3):**
   * พัฒนาฟังก์ชัน `blur_plates()` ทำ GaussianBlur พิกัดป้ายทะเบียนบนเฟรมภาพเพื่อคุ้มครองข้อมูลส่วนบุคคลตามหลัก PDPA `[ยังไม่ยืนยัน ตรวจแหล่งทางการเสมอ]`
   * พัฒนา `compute_bumper_fallback_box()` ทำนายโซนกันชนล่าง 35% สำหรับมุมกล้อง `gate_alpr` ในกรณีที่ยังตรวจจับพิกัดป้ายไม่พบ
   * พัฒนา `EventDispatcher` ทำหน้าที่รับ Event จาก Video Pipeline และส่งต่อลงฐานข้อมูล SQLite แบบ Non-blocking ผ่าน Internal Queue พร้อมฟังก์ชัน `flush(timeout)` แบบมีกำหนดเวลา
   * สร้างชุดทดสอบ [`tests/test_pipeline_units.py`](../../tests/test_pipeline_units.py) ครอบคลุม 6 tests (Coordinate fallback, ROI blur modification, Inverted/OOB boxes, Dispatcher persistence, Bounded queue drop, Kernel sanitization)

4. **Real-time Pipeline Engine with Async ALPR Worker ([`configs/pipeline.yaml`](../../configs/pipeline.yaml), [`src/pipeline/engine.py`](../../src/pipeline/engine.py) — Issue #67 / W12-4):**
   * กำหนดค่าคอนฟิกเริ่มต้นสำหรับ Pipeline Engine ใน `configs/pipeline.yaml`
   * ออกแบบสถาปัตยกรรม 2-Thread Pipeline:
     - **Main Processing Loop:** อ่านเฟรมจาก `FrameReader` $\to$ รัน Vehicle Detector (`YOLO` + `batched_nms`) $\to$ อัปเดต ByteTracker $\to$ วิเคราะห์ Scene Analytics (Line Counter / Zone Monitor) $\to$ ส่ง Crop เข้า ALPR Queue $\to$ วาด Overlay $\to$ ทำ Privacy Blur ด้วยพิกัดที่ Clamp ขอบภาพอย่างแม่นยำ $\to$ อัปเดต Live Frame Buffer สำหรับ MJPEG
     - **Async ALPR Worker Loop:** ดึง Crop รถจากคิว $\to$ ทำ Rectify & OCR (`CRNN` / `EasyOCR`) $\to$ ส่ง Observation เข้า `TrackPlateVoter` $\to$ อัปเดตผลโหวตลง SQLite ทันทีที่มีการเปลี่ยนแปลง
   * มีกลไก Graceful Shutdown แบบ Drain ALPR Queue ให้ประมวลผลงานค้างจนหมดก่อนปิดระบบ
   * สร้างชุดทดสอบ [`tests/test_engine.py`](../../tests/test_engine.py) ครอบคลุม 6 tests (Missing configs, Zero detections, Deterministic flow, Early stop, Gate profile, Real models & YOLO/CRNN pipeline smoke test)

5. **FastAPI Service & MJPEG Live Streaming Server ([`src/serving/stream.py`](../../src/serving/stream.py), [`src/serving/app.py`](../../src/serving/app.py) — Issue #68 / W12-5):**
   * พัฒนาโมดูล `stream.py` เข้ารหัส JPEG และสร้าง Multipart Stream Generator (`multipart/x-mixed-replace`)
   * พัฒนา REST Endpoints บน FastAPI:
     - `GET /health` & `GET /health/ready`: ตรวจสอบสถานะ Server และความพร้อมของ Pipeline
     - `POST /v1/jobs`: สั่งเริ่มประมวลผลวิดีโอ/สตรีม พร้อม **Single-Job Concurrency Guard (HTTP 409 Conflict)** เพื่อป้องกัน GPU VRAM ล้น
     - `GET /v1/jobs/{job_id}` & `DELETE /v1/jobs/{job_id}`: ตรวจสอบสถานะและสั่งหยุดประมวลผล พร้อมบันทึกจำนวน `processed_frames` ล่าสุดลงฐานข้อมูล
     - `GET /v1/events` & `GET /v1/plates`: ดึงข้อมูลเหตุการณ์และการอ่านป้ายทะเบียน
     - `GET /v1/stream/{job_id}`: ถ่ายทอดสดวิดีโอแบบ MJPEG พร้อม Overlay และ Privacy Blurring
   * สร้างชุดทดสอบ [`tests/test_api.py`](../../tests/test_api.py) ครอบคลุม 8 tests

6. **End-to-End Pipeline Integration & RTSP Simulation ([`scripts/simulate_rtsp.py`](../../scripts/simulate_rtsp.py), [`tests/test_integration_pipeline.py`](../../tests/test_integration_pipeline.py) — Issue #69 / W12-6):**
   * สร้างสคริปต์ `simulate_rtsp.py` สำหรับสตรีมวิดีโอผ่าน FFmpeg ไปยัง MediaMTX RTSP Server พร้อมรันโปรเซสจริงและมีโหมด `--dry-run`
   * พัฒนา End-to-End Integration Tests ตรวจสอบการทำงานประสานกันตั้งแต่สร้าง Job $\to$ ดู Live Stream $\to$ ดึง Event/Plate $\to$ ลบ Job อย่างสมบูรณ์
   * สร้างชุดทดสอบ [`tests/test_integration_pipeline.py`](../../tests/test_integration_pipeline.py) ครอบคลุม 2 tests

---

## 2. ผลการตรวจสอบและยืนยันระบบ (System Verification Summary)

| รายการตรวจสอบ | คำสั่งที่ใช้ | ผลลัพธ์ที่ได้ | สถานะ |
| :--- | :--- | :--- | :---: |
| **All Test Suites** | `uv run pytest -q` | **225 passed, 0 failed** (16.65s) | ผ่าน |
| **Week 12 Unit/Integ Tests** | `uv run pytest tests/test_video.py tests/test_db.py tests/test_pipeline_units.py tests/test_engine.py tests/test_api.py tests/test_integration_pipeline.py -v` | **36 passed, 0 failed** | ผ่าน |
| **Code Formatting & Linting** | `uv run ruff check src/ tests/ scripts/` | **All checks passed!** | ผ่าน |
| **RTSP Helper Dry-Run** | `uv run python scripts/simulate_rtsp.py --dry-run` | **Exit code 0** (Command generated correctly) | ผ่าน |

---

## 3. บทเรียนเชิงวิศวกรรม (Engineering Takeaways)

1. **การแก้ปัญหา Bottleneck ด้วย Decoupled Multithreading:**
   - การรัน OCR/ALPR ในลูปเดียวกับ Tracking จะทำให้ Frame Rate ของระบบตกลงเหลือไม่เกิน 5–10 FPS ส่งผลให้ Track ขาดตอน (Lost Tracks) และนับรถพลาด การแยก OCR เข้า Async Worker Thread ผ่าน Bounded Queue ช่วยให้ Tracking Loop รักษาความเร็ว 30+ FPS ได้อย่างมีเสถียรภาพ
2. **SQLite In-Memory Concurrency ในสภาพแวดล้อม Multi-threaded:**
   - SQLite แบบ In-Memory (`:memory:`) โดยค่าเริ่มต้นจะแยกฐานข้อมูลคนละตัวตามแต่ละ Thread การนำไปใช้ร่วมกับ FastAPI TestClient และ Background Worker ต้องใช้ `StaticPool` พร้อม `connect_args={"check_same_thread": False}` เพื่อแชร์ State เดียวกันอย่างถูกต้อง
3. **การจัดการ Coordinate Contracts ข้ามโมดูล:**
   - การส่ง Bounding Box ระหว่าง Detection $\to$ Cropping $\to$ ALPR $\to$ Visualization ต้องควบคุมการทำ Boundary Clamping อย่างเคร่งครัด หากตัด Crop ด้วยพิกัดที่ Clamp แล้ว แต่คำนวณตำแหน่งกลับบนภาพรวมโดยใช้พิกัดดิบ จะเกิดอาการกรอบเบลอเหลื่อมจากป้ายจริงเมื่อรถอยู่ชิดขอบภาพ
4. **การป้องกัน Out of Memory (OOM) ด้วย Concurrency Guard:**
   - โมเดล Computer Vision (YOLOv8 + CRNN) มีการใช้ VRAM ของ GPU อย่างจำกัด (ระบบเป้าหมาย VRAM 8GB) การป้องกันไม่ให้ผู้ใช้เปิด Job วิเคราะห์หลายตัวพร้อมกันผ่าน HTTP 409 Conflict ช่วยรับประกันความเสถียรของระบบระดับ Production
5. **Privacy by Design:**
   - การเบลอป้ายทะเบียนอัตโนมัติบนไลฟ์สตรีมก่อนส่งผ่าน MJPEG ช่วยให้ระบบปฏิบัติตามข้อกำหนดความปลอดภัยข้อมูลส่วนบุคคล (PDPA) ได้ตั้งแต่ระดับต้นทาง `[ยังไม่ยืนยัน ตรวจแหล่งทางการเสมอ]`
