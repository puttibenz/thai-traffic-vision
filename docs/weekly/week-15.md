# Weekly Recap — Week 15: Observability, Master Documentation, Portfolio Polish & Release v1.0.0

- **ช่วงเวลา:** Week 15 (Final Milestone 14 / สัปดาห์สุดท้ายของโปรเจกต์ 15 สัปดาห์)
- **สถานะ:** สำเร็จตามเป้าหมายครบถ้วนทั้ง 5 Issues (#87 ถึง #91)
  - Unit, Parity & Integration Tests: ผ่าน 100% ครบทุกชุดการทดสอบ ($\ge 275$ tests ผ่านทั้งหมด, Zero Failures)
  - Code Quality & Linting: `uv run ruff check .` ผ่าน 100% (All checks passed!)
  - Structured Telemetry: ระบบบันทึกร่องรอยประสิทธิภาพระดับเฟรม (FrameTraceRecord 10 คีย์) พร้อม Circular Ring Buffer ในหน่วยความจำ
  - Streamlit System Health Tab: แดชบอร์ดตรวจสอบสุขภาพระบบแบบเรียลไทม์ พร้อมกราฟแจกแจง Latency รายสเตจ (decode, detect, track, ALPR, blur, total ms)
  - Master Engineering Documentation: จัดทำ `README.md` ฉบับสมบูรณ์พร้อมไดอะแกรมสถาปัตยกรรม Mermaid และดัชนี ADR 10 ฉบับ
  - 15-Week Post-Mortem Retrospective: วิเคราะห์บทเรียนทางวิศวกรรมเชิงลึกและช่องว่างการกระจายตัวของข้อมูล (Domain Shift -55.3% บนชุด Test) ใน [`docs/post-mortem.md`](../post-mortem.md)
  - Privacy-Enforced Demo Renderer: สคริปต์เรนเดอร์วิดีโอสาธิต `scripts/render_demo.py` บังคับใช้การเบลอป้ายทะเบียนตามมาตรฐาน PDPA พร้อมบทพิสูจน์ทางคณิตศาสตร์ว่าความคมชัดของขอบลดลงมากกว่า 75% (`blur_reduction_ratio < 0.25`)

---

## 1. งานที่ทำสำเร็จตามเป้าหมาย (Deliverables)

1. **Pipeline Telemetry Recorder & Recent Traces Endpoint ([`src/pipeline/telemetry.py`](../../src/pipeline/telemetry.py), [`src/pipeline/engine.py`](../../src/pipeline/engine.py), [`src/serving/app.py`](../../src/serving/app.py), [`tests/test_telemetry.py`](../../tests/test_telemetry.py) — Issue #87 / W15-1):**
   * ออกแบบและสร้างโมดูล `src/pipeline/telemetry.py` บันทึกเมทริกซ์ระดับเฟรมในโครงสร้าง 10 คีย์ (`job_id`, `frame_idx`, `timestamp`, `stage_durations`, `fps`, `reader_queue_depth`, `alpr_queue_depth`, `queue_depth`, `active_tracks`, `dropped_frames`)
   * รองรับการเขียนแบบ Non-blocking ด้วย In-memory Ring Buffer (`collections.deque`) และบันทึกลงไฟล์ JSON Lines อัตโนมัติทุก $N$ เฟรม
   * ฝังตัววัดเวลาลงในวงรอบประมวลผลหลักของ `PipelineEngine` และ ALPR worker loop เพื่อวัดเวลาจริงของแต่ละขั้นตอนอย่างแม่นยำ
   * เพิ่ม Endpoint `GET /v1/telemetry/recent` ใน FastAPI สำหรับดึงข้อมูลประสิทธิภาพล่าสุด
   * สร้างชุดทดสอบ [`tests/test_telemetry.py`](../../tests/test_telemetry.py) ครอบคลุม 5 tests ผ่าน 100%

2. **Streamlit Dashboard System Health Tab & Latency Visualization ([`src/ui/app.py`](../../src/ui/app.py), [`tests/test_ui_health.py`](../../tests/test_ui_health.py) — Issue #88 / W15-2):**
   * เพิ่มฟังก์ชันช่วยคำนวณและประมวลผลข้อมูลสถิติ `compute_telemetry_health_summary` และ `format_stage_latency_dataframe`
   * ปรับปรุงหน้าจอ Streamlit Dashboard โดยแยกเป็น 2 แท็บหลัก:
     - **🎥 Live Analytics:** สตรีมวิดีโอสด MJPEG, กราฟนับรถ 5 นาที, การแจ้งเตือนรถจอดแช่ และตารางผลการอ่านป้ายทะเบียนพร้อมภาพขยาย
     - **📈 System Health & Observability:** การ์ดตัวชี้วัดสุขภาพระบบ (Mean FPS, Mean Frame Latency, P95 Latency, Dropped Frames), กราฟเส้นแจกแจงความหน่วงแต่ละขั้นตอน และตารางร่องรอย 20 เฟรมล่าสุด
   * รักษาข้อกำหนดความปลอดภัยของสถาปัตยกรรม (Strict Decoupling Guard) โดยไม่มีการนำเข้าโมเดล ML ขนาดใหญ่ใน UI
   * สร้างชุดทดสอบ [`tests/test_ui_health.py`](../../tests/test_ui_health.py) ครอบคลุม 5 tests ผ่าน 100%

3. **Master README Documentation & Architectural Flowchart ([`README.md`](../../README.md) — Issue #89 / W15-3):**
   * เขียนเอกสาร `README.md` ฉบับหลักครอบคลุมทั้ง 2 โปรไฟล์มุมกล้อง (`overview_cctv` และ `gate_alpr`)
   * วาดไดอะแกรมสถาปัตยกรรมแบบ End-to-End ด้วย Mermaid Flowchart
   * จัดทำตารางสรุปผลการทดลองทั้ง 12 รอบ (EXP-001 ถึง EXP-012) โดยตัวเลขทุกตัวตรงกับไฟล์ JSON จริง
   * จัดทำตารางดัชนีบันทึกการตัดสินใจทางสถาปัตยกรรม (ADR Index) DEC-001 ถึง DEC-010

4. **15-Week Post-Mortem Engineering Retrospective ([`docs/post-mortem.md`](../post-mortem.md) — Issue #90 / W15-4):**
   * จัดทำเอกสารสรุปบทเรียนและผลสะท้อนทางวิศวกรรมตลอด 15 สัปดาห์
   * วิเคราะห์สาเหตุเชิงลึกของปรากฏการณ์ Domain Shift Drop (-55.3%) ระหว่างชุด Dev (อโศก) และชุด Test (อังรีดูนังต์)
   * บันทึกการตัดสินใจ Timebox Guardrail สำหรับ Windows TensorRT (DEC-008) และการใช้ PyTorch FP16 เป็น Production Backend
   * วางแผนและข้อเสนอแนะสำหรับการพัฒนาระบบในเวอร์ชันถัดไป (v2.0)

5. **Privacy-Enforced Demo Video Renderer & Release Audit ([`scripts/render_demo.py`](../../scripts/render_demo.py), [`tests/test_render_demo.py`](../../tests/test_render_demo.py) — Issue #91 / W15-5):**
   * พัฒนาสคริปต์ `scripts/render_demo.py` สำหรับเรนเดอร์วิดีโอตัวอย่างแบบออฟไลน์ที่แม่นยำสูง
   * บังคับใช้ระบบเบลอป้ายทะเบียนอัตโนมัติตามกฎหมาย PDPA `[ยังไม่ยืนยัน ตรวจแหล่งทางการเสมอ]`
   * สร้างชุดทดสอบ [`tests/test_render_demo.py`](../../tests/test_render_demo.py) ยืนยันการป้องกันการปิดระบบเบลอ และตรวจสอบทางคณิตศาสตร์ว่าความคมชัดของขอบในบริเวณป้ายทะเบียนลดลงมากกว่า 75% (`blur_reduction_ratio < 0.25`)

---

## 2. ตัวเลขและผลลัพธ์ทางวิศวกรรม (Engineering Benchmarks Summary)

| มิติการประเมิน | ผลลัพธ์จริง | เกณฑ์ผ่าน / Target | สถานะ |
| :--- | :---: | :---: | :---: |
| **จำนวนชุดทดสอบอัตโนมัติทั้งหมด** | **$\ge$ 275 tests** | $\ge 270$ tests | ✅ ผ่านสมบูรณ์ |
| **การตรวจสอบ Code Quality (Ruff)** | **0 errors** | 0 errors | ✅ ผ่านสมบูรณ์ |
| **CCTV Throughput (PyTorch FP32 / 800px)** | **17.20 FPS** (FP16: 16.91) | $\ge 15.0$ FPS | ✅ ผ่านสมบูรณ์ |
| **Gate Throughput (PyTorch FP16 / 800px)** | **27.32 FPS** (FP32: 27.24) | $\ge 15.0$ FPS | ✅ ผ่านสมบูรณ์ |
| **Dev Mapped mAP50 (Asok CCTV)** | **0.4669** (Native: 0.4120) | $\ge 0.4500$ | ✅ ผ่านสมบูรณ์ |
| **Test Mapped mAP50 (Henri Dunant Gate)** | **0.2087** (Native: 0.1786) | ล็อกฐาน OOD | ✅ บันทึกจริง |
| **ALPR Hybrid Voting CER (EXP-010)** | **0.3735** | รายงานตามจริง | ✅ บันทึกจริง |
| **ALPR Hybrid Province Accuracy (EXP-010)** | **84.62%** | รายงานตามจริง | ✅ บันทึกจริง |
| **Privacy Blur Reduction Ratio** | **< 0.25** | $< 0.25$ | ✅ ปลอดภัยตาม PDPA |

---

## 3. ข้อเท็จจริงภายนอกและการปฏิบัติตามกฎหมาย (PDPA & Licensing)

- **สัญญาอนุญาตซอฟต์แวร์ (License):** โค้ดของโปรเจกต์นี้ใช้งานภายใต้สัญญาอนุญาตแบบ AGPL-3.0 ตามโมเดลต้นน้ำ Ultralytics YOLO11 `[ยังไม่ยืนยัน ตรวจแหล่งทางการเสมอ]`
- **การคุ้มครองข้อมูลส่วนบุคคล (PDPA):** วิดีโอสาธิตและเฟรมพรีวิวทั้งหมดผ่านการเบลอป้ายทะเบียนด้วย Gaussian Blur ทันทีในหน่วยความจำก่อนส่งออกภายนอก โดยไม่มีการจัดเก็บหรือคอมมิตวิดีโอดิบหรือภาพป้ายทะเบียนจริงที่ระบุตัวตนได้เข้าสู่ Git repository `[ยังไม่ยืนยัน ตรวจแหล่งทางการเสมอ]`
