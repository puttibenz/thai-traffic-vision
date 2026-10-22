# Weekly Recap — Week 2: Custom Detection Core & Evaluation Metrics

- **ช่วงเวลา:** Week 2 (เฟส 1: Vehicle Detection Core)
- **สถานะ:** สำเร็จตาม Exit Criteria (Parity Tests ผ่าน 100%)

---

## 1. งานที่ทำสำเร็จ
1. **Custom Detection Core ([geometry.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/src/core/geometry.py)):**
   - ฟังก์ชันแปลงพิกัดกรอบ: `xyxy_to_xywh`, `xywh_to_xyxy`, `xyxy_to_cxcywh`, `cxcywh_to_xyxy`
   - `scale_boxes`: ถอด Letterbox padding, สเกลด้วย gain, และ clip ขอบภาพให้อยู่ในขอบเขตจริง
   - `iou_matrix`: คำนวณ Pairwise IoU แบบ Vectorized ด้วย NumPy broadcasting (ไม่มี Nested loop)
   - `nms` และ `batched_nms`: อัลกอริทึม NMS และ Class-aware NMS ด้วย Coordinate offset trick
2. **Custom Evaluation Metrics ([metrics.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/src/detection/metrics.py)):**
   - Greedy matching จับคู่ TP/FP จาก IoU เรียงตามความมั่นใจ
   - สร้าง Precision-Recall Curve แบบสะสม
   - คำนวณ Average Precision ด้วย 101-point COCO interpolation (`compute_ap`)
   - คำนวณ `evaluate_class_ap` (AP@50, AP@75, AP@50-95) และ `compute_map`
3. **Reference Parity Tests & Integration:**
   - [test_geometry.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/tests/test_geometry.py): เทียบ NMS ของตัวเองกับ `torchvision.ops.nms` ตรงกัน 100%
   - [test_det_metrics.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/tests/test_det_metrics.py): เทียบ mAP ของตัวเองกับ `pycocotools` บน `det_eval v0` ได้ค่าคลาดเคลื่อน $\le 0.005$
   - Refactor [eval_baseline.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/scripts/eval_baseline.py) เพื่อใช้ Core & Metrics ที่เขียนเองแทน Library สำเร็จรูป

---

## 2. บทเรียนเชิงวิศวกรรม
- **ความต่างของการปัดเศษใน 101-point COCO:** ต้อง interpolate จุด Precision ที่ $R \ge r$ ย้อนกลับจากขวาไปซ้าย เพื่อให้ได้ Envelope curve ที่ถูกต้องตรงกับ COCO eval
- **Empty GT Handling:** `pycocotools` จะข้ามคลาสที่ไม่มี Ground truth ในการหาค่าเฉลี่ย mAP ดังนั้นจึงต้องมี option `ignore_empty_gt` เพื่อให้ parity test ตรงกัน
