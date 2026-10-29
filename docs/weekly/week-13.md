# Weekly Recap — Week 13: Hardware Optimization: PyTorch FP16, ONNX Runtime & TensorRT

- **ช่วงเวลา:** Week 13 (Milestone 13 / สัปดาห์ที่ 2 ของเฟส 4: System Integration & Serving)
- **สถานะ:** สำเร็จตามเป้าหมายครบถ้วนทั้ง 6 Issues (#71 ถึง #76)
  - Unit & Integration Tests ผ่าน 100% (เพิ่มใหม่ 16 tests, รวมทั้งโปรเจกต์ 241/241 tests ผ่านทั้งหมด, Zero Regression)
  - Code Quality & Linting: `uv run ruff check src/ tests/ scripts/` ผ่าน 100% (All checks passed!)
  - การทำ Hardware Optimization ครบทุกระดับ (PyTorch FP32 Baseline, PyTorch FP16, ONNX Runtime GPU, TensorRT Windows Guardrail ตาม DEC-008)
  - ผลการทดลองจริงบันทึกใน [`docs/experiments/EXP-009.md`](../experiments/EXP-009.md) และ [`docs/experiments/EXP-009-benchmark.json`](../experiments/EXP-009-benchmark.json)

---

## 1. งานที่ทำสำเร็จตามเป้าหมาย (Deliverables)

1. **Export YOLO11 & CRNN Models to ONNX Format ([`scripts/export_models.py`](../../scripts/export_models.py) — Issue #71 / W13-1):**
   * พัฒนาสคริปต์ส่งออกโมเดลสู่มาตรฐาน ONNX:
     - `export_yolo_to_onnx`: ส่งออก YOLO11s Native Vehicle Detector (`models/yolo11s_thai_v2.onnx`) และ YOLO11n-pose Plate Keypoint Detector (`models/yolo11n_plate_pose_v1.onnx`) ด้วย `dynamic=True`, `opset=17`, และ `simplify=True`
     - `export_crnn_to_onnx`: ส่งออก Custom PyTorch CRNN สู่ FP32 ONNX (`models/crnn_thai_v1.onnx`) และ FP16 Half-Precision ONNX (`models/crnn_thai_v1_fp16.onnx`) พร้อม dynamic batch (และ fixed width 160 ตามสัญญาของ `preprocess_plate_band`)
   * มีฟังก์ชันตรวจสอบความเที่ยงตรงด้วย Cosine Similarity $\ge 0.99$ เทียบระหว่าง PyTorch Tensor output กับ ONNX Session output
   * สร้างชุดทดสอบ [`tests/test_onnx_export.py`](../../tests/test_onnx_export.py) ครอบคลุม 5 tests (CRNN export, Cosine similarity, CLI dry-run, Pose export, Output paths)

2. **Implement ONNX Runtime & FP16 Half-Precision Inference Wrappers ([`src/core/onnx_runner.py`](../../src/core/onnx_runner.py) — Issue #72 / W13-2):**
   * พัฒนาคลาส `ONNXSessionWrapper` สำหรับบริหารจัดการ Session ของ ONNX Runtime:
     - รองรับ `CUDAExecutionProvider` โดยมีระบบ Auto-fallback กลับสู่ `CPUExecutionProvider` อย่างปลอดภัยพร้อม Log เตือนเมื่อ DLL ไม่พร้อมใช้งาน
     - จัดการ Dtype alignment อัตโนมัติ (แปลง `float32` $\leftrightarrow$ `float16` ตาม Model input signature)
     - รองรับ Multithread Reentrant Safety
   * สร้างชุดทดสอบ [`tests/test_onnx_runner.py`](../../tests/test_onnx_runner.py) ครอบคลุม 6 tests (Init missing file, Input shape check, Run inference, Fallback warning, Dtype auto-align, Thread safety)

3. **Integrate Hardware Acceleration Backends into Pipeline Engine ([`configs/pipeline.yaml`](../../configs/pipeline.yaml), [`src/alpr/plate_detector.py`](../../src/alpr/plate_detector.py), [`src/pipeline/engine.py`](../../src/pipeline/engine.py) — Issue #73 / W13-3):**
   * เพิ่มบล็อกคอนฟิก `runtime:` ใน `configs/pipeline.yaml` (`backend: "pytorch_fp32"`, `device: "cpu"`, `detector_onnx_path`, `plate_pose_onnx_path`, `crnn_onnx_path`)
   * ปรับปรุง `PlatePoseDetector` ใน `src/alpr/plate_detector.py` ให้รองรับโมเดล ONNX พร้อมระบุ `task="pose"` ชัดเจนเพื่อรักษา Keypoints และรองรับ `half: bool = False`
   * ปรับปรุง `PipelineEngine` ใน `src/pipeline/engine.py` รองรับ `backend_override` และ `device_override` สลับระหว่าง PyTorch FP32, PyTorch FP16, ONNX FP32, ONNX FP16 แบบไร้รอยต่อ
   * เพิ่มชุดทดสอบใน [`tests/test_engine.py`](../../tests/test_engine.py) (+2 tests: Config backend loading, Runtime backend switching)

4. **TensorRT FP16 Engine Exploration & Windows Guardrail Protocol ([`scripts/build_tensorrt.py`](../../scripts/build_tensorrt.py), [`docs/decisions/DEC-008.md`](../decisions/DEC-008.md) — Issue #74 / W13-4):**
   * พัฒนาสคริปต์ `scripts/build_tensorrt.py` พร้อมฟังก์ชัน `--check-env` สำรวจสภาพแวดล้อม CUDA/TensorRT
   * ตรวจสอบฮาร์ดแวร์จริงพบ NVIDIA GeForce RTX 3060 บน Windows 11 ที่ไม่มี TensorRT SDK ติดตั้งไว้ล่วงหน้า
   * บันทึกการตัดสินใจทางสถาปัตยกรรม [`docs/decisions/DEC-008.md`](../decisions/DEC-008.md) บังคับใช้ Cut List Rule #3 (Timebox $\le 90$ นาที, ป้องกัน DLL Hell บน Windows, ใช้ `pytorch_fp16` และ `onnx_fp16` เป็น Primary Engine)

5. **Build Detailed Stage Profiler & Pipeline Benchmark Tool ([`scripts/benchmark_pipeline.py`](../../scripts/benchmark_pipeline.py) — Issue #75 / W13-5):**
   * พัฒนาเครื่องมือ Stage Profiler วัดเวลาแบบ Percentile (p50, p90, p95, p99, mean, max) ครอบคลุม 5 สเตจ:
     1. Decode (Video frame read)
     2. Detect (Vehicle detector + Batched NMS)
     3. Track + Analytics (ByteTrack + Lines + Zones + Speed)
     4. ALPR (Plate detector crop + 4-point rectify + CRNN OCR + Track voting)
     5. Draw + Privacy (Overlay + Privacy blur + JPEG encoding)
   * วัด Peak GPU VRAM และประเมิน Accuracy Parity (mAP50, mAP50-95, Plate CER) อัตโนมัติ
   * สร้างชุดทดสอบ [`tests/test_benchmark.py`](../../tests/test_benchmark.py) ครอบคลุม 3 tests (Stats empty, Stats percentiles, Single config looping smoke)

6. **Execute Optimization Ladder Benchmark, Verify Accuracy Parity, Log EXP-009 & Milestone Review ([`docs/experiments/EXP-009.md`](../experiments/EXP-009.md), [`docs/experiments/EXP-009-benchmark.json`](../experiments/EXP-009-benchmark.json) — Issue #76 / W13-6):**
   * ดำเนินการรัน Benchmark ครบทุก Backend (`pytorch_fp32`, `pytorch_fp16`, `onnx_fp32`, `onnx_fp16`) ข้ามทั้ง 2 ฉาก (`scene_01_cctv` และ `scene_02_gate`)
   * บันทึกตัวเลขผลลัพธ์จริงลง `docs/experiments/EXP-009-benchmark.json` และจัดทำรายงานวิเคราะห์ใน `docs/experiments/EXP-009.md`

---

## 2. สรุปผลการประเมินทางวิศวกรรม (Empirical Engineering Results)

### 2.1 Throughput & VRAM Summary (RTX 3060 GPU)

| Backend | Scene Profile | Throughput (FPS) | Peak VRAM (MB) | Parity Status |
|---|---|:---:|:---:|:---:|
| `pytorch_fp32` (Baseline) | `overview_cctv` | 11.18 | 153.86 | ✅ Baseline |
| `pytorch_fp16` | `overview_cctv` | **11.55** | 155.98 | ✅ Pass ($\Delta \text{mAP50} = +0.0007$) |
| `pytorch_fp32` (Baseline) | `gate_alpr` | 19.16 | 224.22 | ✅ Baseline |
| `pytorch_fp16` | `gate_alpr` | **21.81** | **207.18** | ✅ Pass ($\Delta \text{CER} = 0.0000$) |
| `onnx_fp16` (CPU Fallback) | `gate_alpr` | 3.36 | **55.53** | ✅ Pass ($\Delta \text{CER} = 0.0000$) |

### 2.2 Accuracy Parity Matrix

* **Detection Parity:** Baseline mAP@50 = `0.3053` $\to$ `pytorch_fp16` = `0.3060` ($\Delta = +0.0007 \le 0.01$)
* **OCR Parity:** Baseline Plate CER = `0.4896` $\to$ `pytorch_fp16` = `0.4896`, `onnx_fp16` = `0.4896` ($\Delta = 0.0000 \le 0.01$)

---

## 3. ผลการตรวจสอบและยืนยันระบบ (System Verification Summary)

| รายการตรวจสอบ | คำสั่งที่ใช้ | ผลลัพธ์ที่ได้ | สถานะ |
| :--- | :--- | :--- | :---: |
| **All Test Suites** | `uv run pytest -q` | **241 passed, 0 failed** in ~39s | ผ่าน |
| **Code Linting & Types** | `uv run ruff check src/ tests/ scripts/` | **All checks passed!** | ผ่าน |
| **ONNX Export Artifacts** | `scripts/export_models.py` | โมเดล ONNX 4 ไฟล์สร้างเสร็จและ $> 100\text{ KB}$ | ผ่าน |
| **TensorRT Environment Guard** | `scripts/build_tensorrt.py --check-env` | ตรวจสอบพร้อม Fallback ตาม DEC-008 | ผ่าน |
| **Stage Profiler Tool** | `tests/test_benchmark.py` | 3/3 tests passed | ผ่าน |
| **Data Integrity Verification** | JSON $\leftrightarrow$ Markdown numbers check | ตัวเลขใน `EXP-009.md` ตรงกับ `EXP-009-benchmark.json` 100% | ผ่าน |
