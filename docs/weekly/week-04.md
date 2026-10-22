# Weekly Recap — Week 4: YOLO11 Fine-Tuning & Systematic Error Analysis

- **ช่วงเวลา:** Week 4 (เฟส 1: Vehicle Detection — Milestone 3)
- **สถานะ:** สำเร็จตาม Exit Criteria ครบถ้วน (บันทึก EXP-002, Error Analysis >= 50 ตัวอย่าง, Error-Driven Iteration, และ Final Test Evaluation สำเร็จ 100%)

---

## 1. งานที่ทำสำเร็จตามเป้าหมาย (Deliverables)

1. **สคริปต์เทรนโมเดลตรวจจับ ([scripts/train_det.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/scripts/train_det.py) — Issue #11 / W04-1):**
   - รองรับการ Fine-tune YOLO11 (`yolo11n` และ `yolo11s`) บน 5 คลาสไทย ([configs/data/vehicles.yaml](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/configs/data/vehicles.yaml))
   - บันทึกความสามารถในการทำซ้ำ (Reproducibility): `seed=42`, AMP, DVC data hash (`2139d13e4f49c68b14c1ff502ea1ec0c.dir`), และ SHA-256 ของไฟล์ weights (`best.pt`) ลงใน MLflow
2. **สคริปต์ประเมินผลเปรียบเทียบ ([scripts/eval_det.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/scripts/eval_det.py) — Issue #12 / W04-2):**
   - ใช้งาน Custom Batched NMS (`src/core/geometry.py`) และ 101-point COCO Interpolated AP (`src/detection/metrics.py`)
   - ประเมินผลเปรียบเทียบทั้ง 4 โมเดลบนชุด `dev` (240 เฟรม) พร้อมวัด Throughput (FPS) และ Latency บน GPU
3. **โมดูลและสคริปต์วิเคราะห์ข้อผิดพลาดเชิงระบบ ([det_error_analysis.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/src/evaluation/det_error_analysis.py) & [scripts/error_analysis.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/scripts/error_analysis.py) — Issue #13 / W04-3):**
   - จัดหมวดหมู่ข้อผิดพลาดอัตโนมัติ 4 หมวดหมู่ตามหลัก TIDE (`class_confusion`, `localization_error`, `background_fp`, `missed_gt_fn`)
   - คัดกรองและวาดภาพตีกรอบเปรียบเทียบ GT vs Prediction สำหรับตัวอย่างข้อผิดพลาดสูงสุด 50 ตัวอย่างลงใน `data/processed/error_analysis/dev/`
   - Unit tests ผ่าน 100% ([tests/test_error_analysis.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/tests/test_error_analysis.py))
4. **การทดลองปรับปรุงโมเดลจาก Error Analysis และวัดผล Final ([scripts/train_det.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/scripts/train_det.py) — Issue #14 / W04-4):**
   - ปรับแก้ปัญหา Scale Mismatch และ Class Imbalance: ลด `mosaic=0.3`, ปิด Mosaic ไวขึ้นด้วย `close_mosaic=20`, เพิ่ม `scale=0.7` และ `cls=1.0` ในรุ่น `yolo11s_thai_v2.pt`
   - ยกระดับ Overall mAP@50 บน `dev` ขึ้นเป็น **0.2740** และ Recall ของ `pickup` กระโดดขึ้นเป็น **53.2%**
   - วัดผล Final บนชุด `test` (`scene_02_gate`, 240 เฟรม) เพียงครั้งเดียวตามหลัก Zero Data Leakage
5. **DVC Pipeline Integration ([dvc.yaml](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/dvc.yaml)):**
   - ผูกสเตจ `train_det` และ `eval_det` ตรวจสอบความถูกต้องและทำซ้ำได้ 100%

---

## 2. บทเรียนเชิงวิศวกรรม (Engineering Takeaways)

- **ทำไมการดู Error Analysis ถึงสำคัญกว่าการจูน Hyperparameters แบบสุ่ม:**
  จากชุดข้อมูลที่เตรียมใน Week 3 พบว่าชุด `train` มีวัตถุขนาดเล็กถึง 81.67% หากเปิด Mosaic Augmentation 100% ตามค่าเริ่มต้น จะยิ่งย่อขนาดวัตถุจนโมเดลไม่คุ้นเคยกับภาพมุม CCTV จริงที่วัตถุมีขนาดกลาง-ใหญ่ เมื่อสคริปต์ Error Analysis ฟ้องว่า 44.9% ของข้อผิดพลาดคือ Missed GT ขนาด Medium/Large การปรับลด Mosaic และเพิ่ม Scale ทำให้ Recall ของรถกระบะกระโดดขึ้นทันที
- **ความสำคัญของการควบคุม Scene-level Split:**
  การแยก `overview_cctv` (มุมสูง) อยู่ใน `dev` และ `gate_alpr` (มุมเจาะ) อยู่ใน `test` ช่วยให้ระบบสะท้อนความสามารถในการรับมือกับมุมกล้องจริงได้อย่างยุติธรรม โดยไม่หลงกลตัวเลขที่สูงเกินจริงจากการสุ่มภาพเฟรมติดกัน
