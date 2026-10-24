# Weekly Recap — Week 6: ByteTrack Two-Stage Association & 3-Way MOT Benchmark

- **ช่วงเวลา:** Week 6 (เฟส 2: Tracking & Scene Analytics — Milestone 5)
- **สถานะ:** สำเร็จตาม Exit Criteria ครบถ้วน (Unit Tests ผ่าน 100%, ID Switches ลดลงเหลือ 223 ครั้ง [-30.7%], IDF1 = 0.7026, บันทึก EXP-003 ลง MLflow)

---

## 1. งานที่ทำสำเร็จตามเป้าหมาย (Deliverables)

1. **ByteTracker Architecture & Two-Stage Association ([src/tracking/bytetrack.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/src/tracking/bytetrack.py) — Issue #21 / W06-1):**
   - พัฒนาคลาส `ByteTracker` รองรับการจับคู่ 3 ขั้นตอน:
     - **Stage 1:** จับคู่ Track Pool (`Confirmed` + `Lost`) กับ High-confidence detections (`score >= high_thresh`) พร้อมรองรับ Score-fused Hungarian matching
     - **Stage 2:** จับคู่เฉพาะ Active Track Pool ที่หลุดจาก Stage 1 กับ Low-confidence detections (`low_thresh <= score < high_thresh`) ด้วย Pure Geometric IoU ($\ge 0.50$) เพื่อกู้คืนยานพาหนะที่ถูกบดบังชั่วคราว
     - **Stage 3:** จับคู่ Tentative Track Pool กับ High-confidence detections ที่เหลือจาก Stage 1 (ห้าม Tentative จับคู่กับ Low-confidence detections เพื่อป้องกัน Ghost tracks)
     - **Lifecycle Management:** สร้าง Track ใหม่เฉพาะจาก High-confidence detections ที่เหลือจาก Stage 3, ละทิ้ง Low-confidence detections ที่เหลือทันที, และตัด Track ที่เกิน `max_age` ออก
2. **Comprehensive Unit & Simulation Tests ([tests/test_bytetrack.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/tests/test_bytetrack.py) — Issue #22 / W06-2):**
   - สร้างชุดทดสอบ 6 รูปแบบ ครอบคลุมการจำลองการถูกบัง (Occlusion recovery เมื่อคะแนนดร็อปเหลือ 0.18), การปฏิเสธ Low-score noise, การกัน Tentative tracks ออกจาก Stage 2, Class-aware gating, Score fusion tie-breaking, และ Track aging/reset
   - ผ่าน Unit tests ทั้งหมด 100% ควบคู่กับชุดทดสอบเดิมรวม 88 tests
3. **MOT Benchmark Script & 3-Way Comparative Evaluation ([scripts/eval_mot.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/scripts/eval_mot.py) — Issue #23 / W06-3):**
   - พัฒนาระบบ Caching Detections ลงดิสก์ (`.cached_dets.pkl`) เพื่อรัน YOLO Inference เพียงรอบเดียวต่อคลิป
   - รองรับการประเมิน 3 อัลกอริทึมในคำสั่งเดียว (`--tracker all`): **`Custom SORT` vs `Custom ByteTrack` vs `Ultralytics ByteTrack`**
   - ผลการทดลองบนชุด `dev` (900 เฟรม):
     - **Custom ByteTrack:** MOTA = 0.7064, **IDF1 = 0.7026**, **IDSW = 223 ครั้ง (ลดลง 30.7% จาก SORT)**, FN = 1,320 (ลดลง 61.6%), Tracker Speed = **76.4 FPS** (Latency 13.13 ms)
     - บันทึกรายงานผลการทดลองฉบับเต็มใน [`docs/experiments/EXP-003.md`](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/docs/experiments/EXP-003.md) และส่งข้อมูลเข้าสู่ MLflow experiment `ThaiTraffic-Tracking`
4. **Engineering Review & Exit Criteria Verification (Issue #24 / W06-4):**
   - ผ่านเกณฑ์ Exit Criteria ทั้งหมดของ Week 6:
     - [x] ID Switches ลดลงอย่างมีนัยสำคัญ: จาก 322–408 ครั้งใน SORT เหลือ **223 ครั้ง** (-30.7% ถึง -45.3%)
     - [x] IDF1 รักษาระดับ $\ge 0.70$ (ทำได้ **0.7026**)
     - [x] Tracker Throughput $\ge 60$ FPS (ทำได้ **76.4 FPS** บน CPU)
     - [x] Code Quality: ผ่าน `ruff check` และ `ruff format` 100%

---

## 2. บทเรียนเชิงวิศวกรรม (Engineering Takeaways)

- **การแยกบทบาทระหว่าง Stage 1 และ Stage 2 ในการป้องกัน Noise:**
  หากนำแทร็กที่อยู่ในสถานะ `LOST` (หายไปหลายเฟรมและมีความแปรปรวนในตำแหน่งสูง) ไปจับคู่กับ Low-confidence detections ใน Stage 2 แทร็กจะดริฟต์ไปจับคู่กับสิ่งรบกวนบนถนน (เงา, เส้นจราจร, พื้นผิว) ส่งผลให้เกิด False Positives มหาศาล การจำกัด Stage 2 ให้เฉพาะแทร็กที่เพิ่ง Active ในเฟรมก่อนหน้าเท่านั้น และใช้ IoU threshold ที่เข้มงวด ($\ge 0.50$) คือกลไกสำคัญที่ทำให้ ByteTrack ทำงานได้อย่างมีเสถียรภาพ
- **Trade-off ระหว่าง Precision และ Recall ใน Two-Stage Association:**
  Two-stage association ทำให้ False Negatives (รถที่หลุดการตรวจจับ) ลดลงอย่างมากถึง 61.6% (กู้คืนรถได้กว่า 2,100 วัตถุ-เฟรม) แต่ต้องแลกมาด้วย False Positives ที่เพิ่มขึ้นเล็กน้อยจากกล่องคะแนนต่ำ การปรับจูนจุดทำงานที่ `high_thr=0.30, low_thr=0.15` ให้จุดสมดุลที่ดีที่สุดระหว่าง MOTA (0.7064) และ IDF1 (0.7026)
