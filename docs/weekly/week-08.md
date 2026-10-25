# Weekly Recap — Week 8: Thai License Plate Pose Detection & 4-Point Keypoint Rectification

- **ช่วงเวลา:** Week 8 (สัปดาห์แรกของเฟส 3: Thai ALPR — Milestone 7)
- **สถานะ:** สำเร็จตามเป้าหมายครบถ้วนทั้ง 5 Issues (#33 ถึง #37)
  - Unit Tests ผ่าน 100% (113/113 tests ผ่าน, 2 skipped)
  - Plate Detection Recall @ 0.50 = **94.90%** (ผ่านเกณฑ์ Exit Criteria $\ge 90.0\%$)
  - บันทึกการทดลองลง [docs/experiments/EXP-005.md](file:///c:/Users/Samak/Desktop/thai-traffic-vision/docs/experiments/EXP-005.md) และ MLflow (`ThaiTraffic-ALPR`)

---

## 1. งานที่ทำสำเร็จตามเป้าหมาย (Deliverables)

1. **Dataset Preparation & Config for Plate Pose ([configs/data/plates_pose.yaml](file:///c:/Users/Samak/Desktop/thai-traffic-vision/configs/data/plates_pose.yaml) & [scripts/prepare_plate_pose.py](file:///c:/Users/Samak/Desktop/thai-traffic-vision/scripts/prepare_plate_pose.py) — Issue #33 / W08-1):**
   * ออกแบบและสร้างไฟล์คอนฟิก `plates_pose.yaml` (1 คลาส `license_plate` + 4 Keypoints `[TL, TR, BR, BL]`, `flip_idx: [1, 0, 3, 2]`)
   * นำเข้าชุดข้อมูลจริงจาก `C:\Users\Samak\Desktop\roboflow` (275 ภาพ, 837 กรอบป้ายทะเบียน) และแก้ปัญหา Random Frame Data Leakage ของต้นฉบับด้วยการจัดเรียงตามลำดับเฟรมจริง (`1_mp4-<frame_idx>`) และแบ่งเป็น Contiguous Temporal Blocks พร้อม Buffer Gap
   * ตัดภาพ Vehicle Context Crops รอบป้ายทะเบียน (ขยายสัดส่วนป้ายเป็น 20%–40% ของภาพ) และสุ่มทำ Homography Perspective Jitter ในชุด `train` ได้ข้อมูลทั้งหมด 809 ภาพ (`train`: 606, `dev`: 98, `test`: 105)
2. **4-Point Ordering, Perspective Rectification & Fallbacks ([src/alpr/rectify.py](file:///c:/Users/Samak/Desktop/thai-traffic-vision/src/alpr/rectify.py) — Issue #34 / W08-2):**
   * พัฒนาฟังก์ชัน `order_points(pts)` จัดเรียงมุมตามเข็มนาฬิกา `[TL, TR, BR, BL]` อย่างทนทานต่อการหมุนและการสลับดัชนี
   * ฟังก์ชัน `is_valid_quad(pts)` ตรวจสอบ Convexity และพื้นที่สี่เหลี่ยมด้วย 2D Cross Product และ Shoelace Formula
   * ฟังก์ชัน `warp_plate(image, pts)` ดัดระนาบ Perspective กลับเป็นภาพหน้าตรงขนาดมาตรฐาน $240 \times 110$ px ด้วย `cv2.warpPerspective`
   * กลไก Multi-tier Fallback: ตรวจสอบ Keypoints $\to$ Fallback 1: Contour (`approxPolyDP`) $\to$ Fallback 2: Axis-aligned BBox
3. **Horizontal 2-Line Split & Sharpness Quality Gate ([src/alpr/rectify.py](file:///c:/Users/Samak/Desktop/thai-traffic-vision/src/alpr/rectify.py) — Issue #35 / W08-3):**
   * ฟังก์ชัน `split_plate_bands`: หั่นป้ายออกเป็น 2 แถบ (แถบบน 0%–65% สำหรับเลขทะเบียน, แถบล่าง 62%–100% สำหรับชื่อจังหวัด) โดยมีระยะ Overlap เล็กน้อยเพื่อป้องกันสระขาด พร้อมรองรับการย่อขนาด (เช่น $160 \times 48$)
   * ฟังก์ชัน `compute_sharpness` และ `is_blur`: คำนวณ Variance of Laplacian คัดกรองภาพเบลอทิ้งก่อนเข้า OCR
4. **Comprehensive Unit & Geometric Parity Tests ([tests/test_rectify.py](file:///c:/Users/Samak/Desktop/thai-traffic-vision/tests/test_rectify.py) — Issue #36 / W08-4):**
   * สร้างชุดทดสอบ 16 ข้อ ครอบคลุมการเรียงมุมที่หมุนเอียงองศาต่างๆ ($0^\circ, 15^\circ, 30^\circ, 45^\circ$), การสลับลำดับพิกัด 24 รูปแบบ, มิติและความสมบูรณ์ของการดัดภาพ, การหั่นแถบบน/ล่าง, และการจำลอง Fallback / Blur filter
   * ชุดทดสอบทั้งหมดของโปรเจกต์ผ่าน 113/113 tests (100% regression free)
5. **Plate Pose Training, Benchmark & Phase 3 Kickoff ([scripts/train_plate_pose.py](file:///c:/Users/Samak/Desktop/thai-traffic-vision/scripts/train_plate_pose.py), [scripts/eval_plate_pose.py](file:///c:/Users/Samak/Desktop/thai-traffic-vision/scripts/eval_plate_pose.py) & [docs/experiments/EXP-005.md](file:///c:/Users/Samak/Desktop/thai-traffic-vision/docs/experiments/EXP-005.md) — Issue #37 / W08-5):**
   * เทรน `yolo11n-pose.pt` บน RTX 2070 ได้โมเดล `models/yolo11n_plate_pose_v1.pt` (Latency 4.4 ms / ~227 FPS)
   * ประเมินผลบน `dev` split: **Plate Detection Recall @ 0.50 = 94.90%** (ผ่านเกณฑ์ Exit Criteria $\ge 90.0\%$), Mean Corner Error = 16.67 px, และอัตรา Rectification ตรงโหมด Keypoints สูงถึง 97%
   * ผูกสเตจ `prepare_plate_pose`, `train_plate_pose`, `eval_plate_pose` ลงใน `dvc.yaml`

---

## 2. บทเรียนเชิงวิศวกรรม (Engineering Takeaways)

- **การรับมือกับ Random Frame Split ในข้อมูลสาธารณะ:**
  Dataset ป้ายทะเบียนบน Roboflow มักตัดเฟรมต่อเนื่องจากวิดีโอเดียวกันแล้วสุ่มแจกจ่ายข้าม `train`, `valid`, `test` ซึ่งหากนำมาใช้ตรงๆ จะเกิด Data Leakage รุนแรง การดึงชื่อเฟรมมาจัดเรียงใหม่ตามลำดับเวลาจริงแล้วแบ่งเป็น Temporal Blocks พร้อมเว้น Buffer Gap 5–10 เฟรม เป็นมาตรฐานวิศวกรรมที่จำเป็นอย่างยิ่งในงาน Video Computer Vision
- **ความสำคัญของ Perspective Augmentation กับงาน Keypoint Detection:**
  หากเทรนโมเดลด้วยภาพป้ายที่หน้าตรงเพียงอย่างเดียว โมเดล Pose จะมีแนวโน้มทำนายมุม 4 มุมเป็นสี่เหลี่ยมมุมฉากเสมอ การทำ Controlled Homography Jitter ในขั้นตอน Data Preparation ช่วยให้หัวทำนาย Keypoints เรียนรู้ลักษณะเรขาคณิตของการเอียงในโลกจริง ส่งผลให้สามารถหา 4 มุมป้ายบนรถที่จอดเอียงหรือเลี้ยวได้อย่างแม่นยำ
