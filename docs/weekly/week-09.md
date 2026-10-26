# Weekly Recap — Week 9: Thai OCR Data, Synthetic Generator & Baseline OCR

- **ช่วงเวลา:** Week 9 (สัปดาห์ที่ 2 ของเฟส 3: Thai ALPR — Milestone 8)
- **สถานะ:** สำเร็จตามเป้าหมายครบถ้วนทั้ง 6 Issues (#39 ถึง #44)
  - Unit & Parity Tests ผ่าน 100% (133/133 tests ผ่านทั้งหมด, Zero Regression)
  - บันทึกการตัดสินใจเชิงสถาปัตยกรรมลง [`docs/decisions/DEC-007.md`](../decisions/DEC-007.md)
  - บันทึกผลการทดลองลง [`docs/experiments/EXP-006.md`](../experiments/EXP-006.md) และ MLflow (`ThaiTraffic-ALPR`)
  - สร้างชุดข้อมูลจริง `data/eval/plates.csv` (110 ป้ายรถยนต์คมชัด 100% Verified Ground Truth) และชุดข้อมูลสังเคราะห์ 1,000 ป้าย

---

## 1. งานที่ทำสำเร็จตามเป้าหมาย (Deliverables)

1. **Architecture Decision on Charset & Normalization Contract ([`docs/decisions/DEC-007.md`](../decisions/DEC-007.md) — Issue #39 / W09-1):**
   * กำหนดชุดตัวอักษรมาตรฐานบรรทัดบน 52 ตัวอักษร (ตัวเลข `0–9` 10 ตัว + พยัญชนะไทยที่ใช้จริง 42 ตัว โดยตัด `ฃ, ฅ` ที่เลิกใช้ออกอย่างถาวร) สำหรับเป็น Output Space ขนาด 53 คลาส (รวม `<blank>` token) ในโมเดล CRNN Week 10
   * กำหนดข้อตกลง Space-Free Normalization (`"1กข 1234"` $\to$ `"1กข1234"`) ในการเทรนและคำนวณ CER เพื่อไม่ให้โมเดลเสียคะแนนฟรีจากการกะระยะช่องว่าง
   * กำหนด Closed-set 77 จังหวัดทางการของไทยสำหรับแถบล่าง
2. **Synthetic Thai License Plate Generator ([`src/alpr/synth.py`](../../src/alpr/synth.py) — Issue #40 / W09-2):**
   * สร้างฟังก์ชันเรนเดอร์ภาพป้าย 2 บรรทัดเต็มใบขนาด $240 \times 110$ px พร้อมกรอบป้าย หัวน็อต และหั่นด้วย `split_plate_bands()` ได้ `top_band` ($160 \times 48$) และ `bottom_band` ($160 \times 32$) ที่มีลักษณะรอยต่อเหมือนภาพจริง
   * เพิ่ม Domain Augmentations: Perspective jitter, Motion/Gaussian blur, Shadow gradient, Gaussian noise, Brightness/Contrast variation พร้อมการควบคุม Seed แบบ Deterministic
3. **OCR Evaluation Metrics: CER & Exact Match ([`src/evaluation/ocr_eval.py`](../../src/evaluation/ocr_eval.py) — Issue #41 / W09-3):**
   * พัฒนาฟังก์ชันคำนวณ Levenshtein Edit Distance ด้วย Dynamic Programming แบบประหยัดหน่วยความจำ $O(\min(M, N))$
   * พัฒนาฟังก์ชันคำนวณ Normalized Character Error Rate (CER), Exact Match Rate (EM), และ Fuzzy Match 77 จังหวัด
4. **Real Plates Ground Truth & Pre-labeling Pipeline ([`scripts/prepare_plate_eval.py`](../../scripts/prepare_plate_eval.py) & `data/eval/plates.csv` — Issue #42 / W09-4):**
   * คัดกรองเฉพาะป้ายรถยนต์ 2 บรรทัด (`kpt_ar >= 1.60`, `rect.sharpness >= 45.0`) จาก `data/processed/plates_pose` รวม 110 ภาพ (`dev`: 29, `test`: 39, `train`: 42) ไร้ Data Leakage ข้าม Split และตัดป้ายมอเตอร์ไซค์ 3 บรรทัดรวมถึงภาพเบลออ่านไม่ออกออก 100%
   * ผูกเฉลย Ground Truth ที่ผ่านการตรวจเทียบภาพจริง 100% (Exact `(frame_idx, crop_idx)` Mapping) ปราศจาก Rule Shadowing หรือ Label Noise
   * เรนเดอร์ Contact Sheet ตรวจทานด้วยตาพร้อมฟอนต์ไทยคมชัด (`data/eval/plates_contact_sheet.jpg`) ผ่าน Pillow
   * ปั๊มชุดข้อมูลสังเคราะห์ 1,000 ภาพใน `data/processed/synth_plates/`
5. **Unit & Parity Tests ([`tests/test_synth.py`](../../tests/test_synth.py) & [`tests/test_ocr_eval.py`](../../tests/test_ocr_eval.py) — Issue #43 / W09-5):**
   * เพิ่มชุดทดสอบใหม่ 18 ข้อ ครอบคลุม Charset, การสุ่มสร้างข้อความ, มิติภาพ, Levenshtein Distance, สระ/วรรณยุกต์ไทย, และ Batch Evaluation
   * ยอดรวมชุดทดสอบทั้งหมดในโปรเจกต์ผ่าน 133/133 tests (100% Passed)
6. **Baseline OCR Benchmark & DVC Integration ([`scripts/eval_ocr_baseline.py`](../../scripts/eval_ocr_baseline.py) & [`docs/experiments/EXP-006.md`](../experiments/EXP-006.md) — Issue #44 / W09-6):**
   * ประเมินผล EasyOCR บนชุด `dev` (29 ภาพ): **Plate CER = 30.21%**, **Exact Match = 20.69%**, **Province Acc = 86.21%**, **Full Plate Exact Match = 20.69%**, **Latency = 68.04 ms** (Allowlist CER = 31.77%, Latency = 55.86 ms)
   * ตรวจสอบข้อจำกัดของ PaddleOCR PP-OCRv4 ที่ไม่มี Pretrained Thai Weights ในตัว
   * ผูกสเตจ `prepare_plate_eval` และ `eval_ocr_baseline` ลงใน [`dvc.yaml`](../../dvc.yaml)

---

## 2. บทเรียนเชิงวิศวกรรม (Engineering Takeaways)

- **ความล้มเหลวของ General-Purpose OCR กับป้ายทะเบียนเฉพาะทาง:**
  EasyOCR ซึ่งเทรนมาสำหรับเอกสารทั่วไป ไม่สามารถอ่านป้ายทะเบียนไทยได้ดี (CER อยู่ที่ 30.21% และ Full Plate Exact Match เพียง 20.69%) เนื่องจากฟอนต์ป้ายทะเบียนไทยมีลักษณะเฉพาะ (ไม่มีหัวกลม สัดส่วนกว้างกว่าปกติ) ทำให้ตัวอักษรมักถูกอ่านผิดพลาด นี่คือเหตุผลทางวิศวกรรมที่หนักแน่นว่าทำไมเราจึงต้องพัฒนาโมเดล **CRNN + CTC** ที่เทรนบนโดเมนป้ายไทยโดยตรงใน Week 10
- **คุณค่าของ Space-Free Normalization ในการฝึก CTC:**
  การบังคับให้สตริงของเลขทะเบียนเป็นแบบไร้ช่องว่าง (เช่น `"1กข1234"`) ช่วยลดความคลุมเครือของพื้นที่ว่างระหว่างหมวดอักษรกับตัวเลข ทำให้ CTC Decoder โฟกัสเฉพาะรูปร่างของพยัญชนะและตัวเลขได้อย่างมีประสิทธิภาพสูงสุด
