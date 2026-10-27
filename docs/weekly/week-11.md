# Weekly Recap — Week 11: Track-Level Voting & Thai Plate Format Validator

- **ช่วงเวลา:** Week 11 (สัปดาห์สุดท้ายของเฟส 3: Thai ALPR — Milestone 11)
- **สถานะ:** สำเร็จตามเป้าหมายครบถ้วนทั้ง 5 Issues (#58 ถึง #62)
  - Unit Tests ผ่าน 100% (เพิ่มใหม่ 28 tests, รวมทั้งโปรเจกต์ 189/189 tests ผ่านทั้งหมด, Zero Regression)
  - บันทึกผลการทดลองลง [`docs/experiments/EXP-008.md`](../experiments/EXP-008.md) และ MLflow (`ThaiTraffic-ALPR`)
  - อัปเดต DVC Pipeline เชื่อมต่อ Stage `eval_alpr_voting` ใน [`dvc.yaml`](../../dvc.yaml)
  - ปิดเฟส 3 (Thai ALPR) อย่างเป็นทางการ พร้อมเตรียมติด Git Tag `v0.3-alpr`

---

## 1. งานที่ทำสำเร็จตามเป้าหมาย (Deliverables)

1. **Thai Plate Format Validator & Positional Heuristic Corrector ([`src/alpr/plate_format.py`](../../src/alpr/plate_format.py) — Issue #58 / W11-1):**
   * พัฒนา `is_valid_thai_plate()` ตรวจสอบไวยากรณ์ป้ายทะเบียนรถยนต์ไทยทั้งแบบมาตรฐานพยัญชนะ 2 ตัว (`[1-9]?[ก-ฮ]{2}[1-9][0-9]{0,3}`) และป้ายประมูลพยัญชนะเดี่ยว (`^[1-9]?[ก-ฮ]{1}[1-9][0-9]{0,3}`) ตามชุดตัวอักษร 52 ตัวใน DEC-007 `[ยังไม่ยืนยัน ตรวจแหล่งทางการเสมอ]`
   * พัฒนา `correct_plate_text()` ตัด Noise ขอบป้ายดำซ้าย/ขวา (เช่น เลข `1` เกินใน `"13กก5659"` $\to$ `"3กก5659"`), แก้ไขตัวเลขที่สับสนในโซนพยัญชนะ (`0 -> อ`, `8 -> ฮ`), และแก้ไขพยัญชนะที่สับสนในโซนตัวเลขท้าย (`ร -> 5`, `อ -> 0`) พร้อมคืนค่า Format Bonus
   * พัฒนา `format_plate_display()` จัดวรรคช่องว่างมาตรฐานสำหรับการแสดงผล (เช่น `"3กธ 5415"`, `"ฌบ 445"`)
2. **Track-Level Quality-Weighted Consensus Voting ([`src/alpr/vote.py`](../../src/alpr/vote.py) — Issue #59 / W11-2):**
   * ออกแบบ Dataclasses `FramePlateObservation` และ `TrackVoteResult`
   * พัฒนาฟังก์ชัน `compute_frame_weight()` ถ่วงน้ำหนักด้วย OCR Confidence, Normalized Laplacian Sharpness (เพดาน 2.0x), และ Format Bonus
   * พัฒนาคลาส `TrackPlateVoter` รองรับการทำงานแบบ Streaming/Online Consensus ด้วยอัลกอริทึม **2-Step Hybrid Voting**:
     - ขั้นที่ 1: จัดกลุ่มตามโครงสร้างชนิดตัวอักษรและหาโครงสร้างที่ได้น้ำหนักรวมสูงสุด
     - ขั้นที่ 2: โหวตตัวอักษรทีละตำแหน่ง (Character-wise Weighted Consensus) เพื่อกู้คืนตัวอักษรที่ถูกต้องจากแต่ละเฟรม
     - ส่วนจังหวัด: ทำ Weighted Majority Consensus ร่วมกับ Closed-Set 77 จังหวัด
3. **Comprehensive Unit Tests ([`tests/test_plate_format.py`](../../tests/test_plate_format.py), [`tests/test_vote.py`](../../tests/test_vote.py) — Issue #60 / W11-3):**
   * สร้างชุดทดสอบใหม่ 28 ข้อ ครอบคลุม Regex ทุกหมวดป้าย, การตัดขอบป้าย, Positional Fixes, Single-frame, Multi-frame consensus, Tie-breaking, Empty observations, และ Memory leak FIFO pruning
   * รันชุดทดสอบทั้งระบบ 189/189 tests ผ่าน 100%
4. **Track-Level ALPR Evaluation Pipeline ([`scripts/eval_alpr_voting.py`](../../scripts/eval_alpr_voting.py) & [`dvc.yaml`](../../dvc.yaml) — Issue #61 / W11-4):**
   * พัฒนาสคริปต์ประเมินผลเปรียบเทียบ 3 โหมด (All-Frames, Single-Frame Best Sharpness, และ Track-level Weighted Voting)
   * ผูกสเตจ `eval_alpr_voting` ลงใน `dvc.yaml`
5. **Phase 3 Final Exit Benchmark ([`docs/experiments/EXP-008.md`](../experiments/EXP-008.md) — Issue #62 / W11-5):**
   * ประเมินผลครบทั้ง `dev` (29 ภาพ, 13 tracks) และ `test` (39 ภาพ, 15 tracks — One-shot Phase Gate):
     - **บนชุด `dev` (EasyOCR):** Track Voting ช่วยลด Plate CER จาก `0.2771` (Single-Frame Sharpest) เหลือ **`0.2410`** และดัน Exact Match เพิ่มขึ้นเป็น **2 เท่า** (จาก 15.38% สู่ **30.77%**)
     - **บนชุด `dev` (Custom CRNN):** Track Voting ช่วยลด Plate CER จาก `0.5181` เหลือ **`0.4699`**
     - **บนชุด `test` (EasyOCR):** Track Voting ลด Plate CER เหลือ **`0.2660`** และทำ Exact Match **40.00%** พร้อม Province Accuracy **100.00%**
     - **บนชุด `test` (Custom CRNN):** Plate CER อยู่ที่ **`0.5106`** พร้อม Province Accuracy **100.00%**

---

## 2. บทเรียนเชิงวิศวกรรม (Engineering Takeaways)

1. **พลังของ Temporal Consensus เหนือภาพเดี่ยว:**
   - การประมวลผลบนวิดีโอมีข้อได้เปรียบมหาศาลเหนือภาพนิ่ง เพราะข้อมูลความผิดพลาดของ OCR มักเกิดแบบสุ่มในบางเฟรม (เช่น แสงสะท้อน หรือโมชันเบลอ) การรวมผลโหวตโดยถ่วงน้ำหนักความคมชัดจึงสามารถกรองความผิดพลาดของเฟรมแย่ๆ ออกไปได้เกือบทั้งหมด
2. **บทบาทของ Domain Grammar ในฐานะ Error Correction:**
   - การใส่กฎไวยากรณ์ป้ายทะเบียนไทย (Regex + Positional Rules) ช่วยแก้บั๊กขอบกรอบป้ายดำที่ตัดไม่ขาด (เส้นแนวตั้งที่ถูกอ่านเป็นเลข `1`) ได้อย่างมีประสิทธิภาพโดยไม่ต้องฝึกโมเดลใหม่
3. **การส่งไม้ต่อสู่ Phase 4 (Production Pipeline):**
   - คลาส `TrackPlateVoter` ออกแบบมาให้รับ Observation ทีละเฟรมและคืนค่าผลลัพธ์ทันที (`Online inference`) ซึ่งพร้อมนำไปเชื่อมต่อเข้ากับ Threaded Pipeline ใน `src/pipeline/engine.py` ของ Week 12 ได้ทันทีโดยไม่ต้องเขียนตรรกะใหม่
