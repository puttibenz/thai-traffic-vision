# Weekly Recap — Week 5: Multi-Object Tracking (Kalman Filter & SORT Tracker)

- **ช่วงเวลา:** Week 5 (เฟส 2: Tracking & Scene Analytics — Milestone 4)
- **สถานะ:** สำเร็จตาม Exit Criteria ครบถ้วน (Unit/Parity Tests ผ่าน 100%, MOTA 0.7846, IDF1 0.7230, บันทึก EXP-003 ลง MLflow)

---

## 1. งานที่ทำสำเร็จตามเป้าหมาย (Deliverables)

1. **8-State Linear Kalman Filter ([src/tracking/kalman.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/src/tracking/kalman.py) — Issue #16 / W05-1):**
   - พัฒนาคลาส `KalmanBoxFilter` ด้วย NumPy ล้วนบนสถานะ 8 มิติ $\mathbf{x} = [c_x, c_y, a, h, v_{cx}, v_{cy}, v_a, v_h]^T$
   - ใช้ Scale-Adaptive Noise Covariance ตามมาตรฐาน DeepSORT/ByteTrack
   - ตัวแปลงพิกัด `xyxy_to_xyah` และ `xyah_to_xyxy` พร้อมระบบป้องกันการหารด้วยศูนย์ ($h \to 0$)
   - ผ่าน Unit tests 100% ([tests/test_kalman.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/tests/test_kalman.py))
2. **Hungarian Data Association Module ([src/tracking/association.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/src/tracking/association.py) — Issue #17 / W05-2):**
   - คำนวณ Pairwise Cost Matrix $C = 1.0 - \text{IoU}$ ร่วมกับ `iou_matrix`
   - แก้ปัญหา Bipartite Matching ด้วย `scipy.optimize.linear_sum_assignment`
   - รองรับ Class-Aware Gating เพื่อป้องกันการจับคู่ข้ามคลาสของรถ
   - ผ่าน Unit tests 100% ([tests/test_association.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/tests/test_association.py))
3. **SortTracker & Track Lifecycle Management ([src/tracking/sort.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/src/tracking/sort.py) — Issue #18 / W05-3):**
   - บริหารจัดการสถานะ Track ครบวงจร: `Tentative` $\to$ `Confirmed` ($\ge 3$ hits) $\to$ `Lost` $\to$ `Removed` ($> 30$ frames)
   - รองรับการรับเข้า Detections จาก YOLO11 และกู้คืน Track เดิมเมื่อรถโผล่ออกมาจากการถูกบดบัง
   - ผ่าน Unit & Integration tests 100% ([tests/test_sort.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/tests/test_sort.py))
4. **MOT Metrics Evaluator, Benchmark Dataset & EXP-003 ([src/evaluation/mot_eval.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/src/evaluation/mot_eval.py) & [scripts/eval_mot.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/scripts/eval_mot.py) — Issue #19 / W05-4):**
   - พัฒนาโมดูลคำนวณ MOTA, IDF1, IDSW, FP, FN ด้วย NumPy/SciPy พร้อม Reference Parity Test เทียบกับ `motmetrics` ตรงกัน 100% ([tests/test_mot_eval.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/tests/test_mot_eval.py))
   - สร้างชุดข้อมูล `data/eval/mot_eval` แบ่ง `dev` (2 คลิป CCTV) และ `test` (1 คลิป Gate) ตามหลัก Scene-level split
   - ผลการประเมิน Custom SORT บน `dev`: **MOTA = 0.7846**, **IDF1 = 0.7230**, ความเร็วส่วน Tracker **90.3 FPS**
   - บันทึกผลการทดลองใน [`docs/experiments/EXP-003.md`](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/docs/experiments/EXP-003.md) และ MLflow (`ThaiTraffic-Tracking`)

---

## 2. บทเรียนเชิงวิศวกรรม (Engineering Takeaways)

- **ความต่างระหว่าง MOTA กับ IDF1:**
  MOTA ให้ความสำคัญกับความถูกต้องรายเฟรม (หักคะแนนจาก FP, FN และ ID Switches) ส่วน IDF1 ให้ความสำคัญกับความสม่ำเสมอของ Track ID ข้ามเวลาผ่าน Global Bipartite Matching ในโปรเจกต์นี้ Custom SORT ทำ MOTA ได้สูงมาก (0.7846) และผ่านเป้า IDF1 ที่ 0.7230
- **ความสำคัญของ Scale-Adaptive Covariance:**
  หากใช้ค่าคงที่ $P, Q, R$ แบบเดิม กล่องรถที่อยู่ไกลกล้องจะแกว่งอย่างรุนแรงเมื่อทำนายล่วงหน้า การปรับแปรผันตาม $h$ ทำให้กล่องมีเสถียรภาพสูงมาก
