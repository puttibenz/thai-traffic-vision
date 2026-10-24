# Weekly Recap — Week 7: Scene Analytics & Phase 2 Final Gate

- **ช่วงเวลา:** Week 7 (สัปดาห์สุดท้ายของเฟส 2: Tracking & Scene Analytics — Milestone 6)
- **สถานะ:** สำเร็จตามเป้าหมาย (Unit Tests ผ่าน 100% [99/99 tests], บันทึก EXP-004 ครบทั้ง dev และ test split, ปิดเฟส 2 พร้อมติด tag `v0.2-analytics`)

---

## 1. งานที่ทำสำเร็จตามเป้าหมาย (Deliverables)

1. **Scene Configuration Tool & Schema ([scripts/configure_scene.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/scripts/configure_scene.py) — Issue #26 / W07-1):**
   * ออกแบบและสร้าง JSON Schema สำหรับ `configs/scenes/scene_01_cctv.json` (`overview_cctv`) และ `scene_02_gate.json` (`gate_alpr`)
   * พัฒนาสคริปต์ตรวจสอบความถูกต้องและเรนเดอร์ภาพพรีวิวเส้นนับ, โซน Polygon, และตาราง Homography
2. **LineCounter Module ([src/analytics/line_counter.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/src/analytics/line_counter.py) — Issue #27 / W07-2):**
   * คำนวณจุดอ้างอิงกึ่งกลางล้อล่าง (`bottom-center`) จากพิกัดกรอบรถ
   * ตรวจสอบการตัดกันด้วย Segment Intersection และแยกทิศทาง `inbound` vs `outbound` ด้วยเครื่องหมายของ 2D Cross Product
   * ป้องกันการนับซ้ำด้วย Hysteresis Deadband และ Majority Class Voting ตลอดอายุของ Track
3. **ZoneMonitor Module ([src/analytics/zones.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/src/analytics/zones.py) — Issue #28 / W07-3):**
   * ตรวจสอบ Point-in-Polygon ด้วย `cv2.pointPolygonTest`
   * คำนวณเวลาสะสม Dwell Time (ตาม `frame_idx / fps`) และตรวจจับรถจอดแช่/ชะลอตัวผิดปกติ (`ZoneAlert`)
   * รองรับทั้งการตรวจสอบความเร็วจริง (m/s) และความเร็วบนภาพ (px/s) พร้อมระบบ Grace Period ป้องกันกรอบรถกระพริบหลุดขอบโซน
4. **Homography SpeedEstimator Module ([src/analytics/speed.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/src/analytics/speed.py) — Issue #29 / W07-4):**
   * แปลงพิกัดภาพ $(u, v)$ เป็นพิกัดระนาบถนนจริง $(X, Y)$ หน่วยเมตร ด้วย 4-Point Homography
   * คำนวณความเร็วแบบ Windowed Displacement ผสานกับ Moving Median และ Exponential Moving Average (EMA) เพื่อตัดสัญญาณรบกวนจากการสั่นของ Bounding Box
5. **Comprehensive Unit & Geometric Parity Tests ([tests/test_analytics.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/tests/test_analytics.py) — Issue #30 / W07-5):**
   * ผ่าน Unit Tests 11 ชุดใหม่ ครอบคลุมทั้งกรณีปกติ, Edge cases, และการจำลองรถวิ่งความเร็วคงที่ 60 km/h
   * ชุดทดสอบทั้งหมดของทั้งโปรเจกต์ผ่าน 99/99 tests (100%)
6. **Scene Analytics Benchmark & Phase 2 Final Gate ([scripts/eval_analytics.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/scripts/eval_analytics.py) & [docs/experiments/EXP-004.md](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/docs/experiments/EXP-004.md) — Issue #31 / W07-6):**
   * วัดผลบน `dev` (`seq_01_cctv_early`, `seq_02_cctv_late`) และเปิดทดสอบชุด `test` (`seq_03_gate_main`)
   * **Oracle GT Parity:** อัลกอริทึมนับรถถูกต้อง **100% (Error 0.0%)** บน Ground Truth tracks
   * **Speed Accuracy:** ทำค่า Speed MAE ได้ **9.35 km/h** (ผ่านเกณฑ์ความสำเร็จ $\le 10$ km/h)
   * บันทึกผลการทดลองลง MLflow (`ThaiTraffic-Analytics`)

---

## 2. บทเรียนเชิงวิศวกรรม (Engineering Takeaways)

- **การแยกแยะต้นตอของ Counting Error (Algorithm vs Tracking Quality):**
  การประเมินแบบ 2 มิติ (Oracle GT vs Tracker) ช่วยให้เราพิสูจน์ได้อย่างชัดเจนว่าลอจิกการคำนวณทางเรขาคณิตใน `line_counter.py` นั้นสมบูรณ์แบบ (Error 0.0%) และความคลาดเคลื่อนที่เกิดขึ้นในระบบจริงมาจากปรากฏการณ์ ID Switch ของ Tracker เมื่อรถมอเตอร์ไซค์ถูกบดบังชั่วคราว การใช้ ByteTrack ช่วยลดปัญหานี้ได้ดีกว่า SORT ถึงหลายเท่าตัว
- **การตัด Jitter ในการวัดความเร็ว:**
  การวัดความเร็วจากพิกัด Bounding Box ในภาพจากกล้องมุมสูงมีความไวต่อการสั่นของกรอบมาก หากวัดแบบ Frame-to-Frame ความเร็วจะแกว่งอย่างรุนแรง การใช้ Windowed Displacement ข้าม 5 เฟรม ควบคู่กับ Median Filter และ EMA ช่วยให้เส้นกราฟความเร็วเรียบและสอดคล้องกับความเร็วจริงบนถนน
