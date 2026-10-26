# Weekly Recap — Week 10: Custom CRNN Architecture & CTC Loss/Decoder

- **ช่วงเวลา:** Week 10 (สัปดาห์ที่ 3 ของเฟส 3: Thai ALPR — Milestone 9)
- **สถานะ:** สำเร็จตามเป้าหมายครบถ้วนทั้ง 6 Issues (#46 ถึง #51)
  - Unit & Parity Tests ผ่าน 100% (เพิ่มใหม่ 28 tests, รวมทั้งโปรเจกต์ 161/161 tests ผ่านทั้งหมด, Zero Regression)
  - บันทึกผลการทดลองลง [`docs/experiments/EXP-007.md`](../experiments/EXP-007.md) และ MLflow (`ThaiTraffic-ALPR`)
  - อัปเดต DVC Pipeline เชื่อมต่อ Stage `train_crnn` และ `eval_crnn` ใน [`dvc.yaml`](../../dvc.yaml)

---

## 1. งานที่ทำสำเร็จตามเป้าหมาย (Deliverables)

1. **CTC Loss & Greedy Decoder Utilities ([`src/alpr/ctc.py`](../../src/alpr/ctc.py) — Issue #46 / W10-1):**
   * พัฒนา `encode_text_batch()` สำหรับแปลงชุดข้อความป้ายทะเบียนเป็น 1D Tensor Targets และ Target Lengths ป้อนเข้า `torch.nn.CTCLoss` (1-based indexing โดยจอง index 0 ให้กับ `<blank>`)
   * พัฒนา `ctc_greedy_decode()` ถอดรหัส Log-probabilities ขนาด $(T=40, B, C=53)$ ด้วยตรรกะ Argmax $\to$ ยุบ Token ที่ซ้ำติดกัน $\to$ ตัด Blank token $\to$ แปลงรหัสสู่ตัวอักษร 52 ตัวตาม DEC-007
   * พัฒนา `ctc_greedy_decode_with_conf()` คำนวณค่าความเชื่อมั่นระดับตัวอักษรและระดับคำด้วยการรวบรวม Max-probability ในช่วงที่มีการเปล่งเสียง (Contiguous Emissions)
2. **Custom CRNN PyTorch Architecture ([`src/alpr/crnn.py`](../../src/alpr/crnn.py) — Issue #47 / W10-2):**
   * พัฒนาฟังก์ชัน `preprocess_plate_band()` แปลงภาพสี/ขาวดำ OpenCV เป็น Tensor ขนาด $(B, 1, 48, 160)$ ชนิด `float32` ช่วงค่า $[0.0, 1.0]$ อย่างปลอดภัย
   * ออกแบบและสร้างสถาปัตยกรรม **CRNN** (5-Stage Conv-BN-ReLU + Asymmetric MaxPool ยุบความสูงภาพ $48 \to 1$ และลดทอนความกว้าง $160 \to 40$ steps, Map-to-Sequence, 2-Layer Bidirectional LSTM hidden=256, และ Linear Head ออก 53 คลาส) พร้อม Log-Softmax
3. **Decoupled 77-Province Closed-Set Matcher ([`src/alpr/province.py`](../../src/alpr/province.py) — Issue #48 / W10-3):**
   * พัฒนา `match_thai_province()` ตัว Dispatcher อเนกประสงค์ที่รองรับทั้งโหมด Text (คำนวณ Levenshtein distance ร่วมกับการแปลงตัวย่อ เช่น "กทม" สู่ 77 จังหวัดทางการ) และโหมด Logits (Softmax argmax 77 คลาส)
   * สร้างสถาปัตยกรรม `ProvinceClassifier` สำหรับภาพแถบล่างขนาด $(B, 1, 32, 160)$ ออกสู่ 77 คลาสจังหวัด
4. **Curriculum Training Pipeline ([`scripts/train_crnn.py`](../../scripts/train_crnn.py) — Issue #49 / W10-4):**
   * ออกแบบและพัฒนาระบบฝึกอบรมแบบ 2 ขั้นตอน (Curriculum Learning):
     - **Stage 1 (Synthetic Pre-training):** ฝึกอบรมบนข้อมูลสังเคราะห์ 3,000 ภาพ เพื่อเรียนรู้โครงสร้าง Glyph และ CTC Alignment
     - **Stage 2 (Real Domain Adaptation with Replay Mix):** Fine-tune บนภาพถ่ายป้ายจริงในชุด Train ร่วมกับการสุ่มตัวอย่าง Replay สังเคราะห์ใหม่ทุก Epoch เพื่อป้องกัน Catastrophic Forgetting
   * ติดตั้ง Data Augmentation หลากหลาย (Random Contrast/Brightness, Stroke Dilation/Erosion, Motion/Gaussian Blur, CLAHE, Noise, Cutout, Translation) และ CosineAnnealingLR
   * ผูกการบันทึก Checkpoint ที่ได้ Dev CER ต่ำสุดสู่ `models/crnn_thai_v1.pt` และส่ง Metric เข้า MLflow อัตโนมัติ
5. **Comprehensive Unit & Parity Tests ([`tests/test_ctc.py`](../../tests/test_ctc.py), [`tests/test_crnn.py`](../../tests/test_crnn.py), [`tests/test_province.py`](../../tests/test_province.py) — Issue #50 / W10-5):**
   * สร้างชุดทดสอบใหม่ 28 ข้อ ครอบคลุม Happy Path, Edge Cases (ภาพว่าง, 0 detections, Blank-only sequence, Repeated tokens, All-blank sequences, Batch size 1), และ Error Contract Cases
   * รันชุดทดสอบทั้งระบบ 161/161 tests ผ่านฉลุย 100%
6. **ALPR Benchmark vs Baseline & DVC Stages ([`scripts/eval_crnn.py`](../../scripts/eval_crnn.py) & [`docs/experiments/EXP-007.md`](../experiments/EXP-007.md) — Issue #51 / W10-6):**
   * ประเมินผลเปรียบเทียบกับ EasyOCR บนชุด `dev` (29 ภาพป้ายจริง):
     - **Pure CRNN GPU Latency: 5.68 ms** (เร็วกว่า EasyOCR 68.04 ms ถึง 12 เท่า)
     - **End-to-End ALPR Latency: 47.38 ms**
     - **Province Accuracy: 86.21%** (25/29 ป้ายถูกต้องเท่ากับ Baseline)
     - **Plate CER: 0.4896 (48.96%)**
   * บันทึกรายงานเปรียบเทียบใน `docs/experiments/EXP-007.md` และผูก Stage `train_crnn` กับ `eval_crnn` ลงใน [`dvc.yaml`](../../dvc.yaml)

---

## 2. บทเรียนเชิงวิศวกรรม (Engineering Takeaways)

1. **การค้นพบเรื่อง Headless Font Shift บนป้ายทะเบียนจริง:**
   - การทดลองเปรียบเทียบระหว่างฟอนต์ **Tahoma** (มีหัวกลม) กับฟอนต์ **Leelawadee** (ไม่มีหัว) เผยให้เห็นว่าโมเดล OCR ที่เทรนบนฟอนต์มีหัวเพียงอย่างเดียวจะสับสนพยัญชนะไม่มีหัว เช่น อ่าน `ก` เป็น `ภ` หรือ `ช` เป็น `ก`
   - การปรับปรุงตัวสังเคราะห์ข้อมูลให้สุ่มเลือกฟอนต์หลายแบบ (Multi-Font Synthesis) และกระจายพยัญชนะคู่เหมือน (`กก`, `ขข`, `ศศ`) 15% เป็นกุญแจสำคัญในการลด Sim-to-Real Gap
2. **สถาปัตยกรรม CRNN กับความจุในการจดจำภาษา (BiLSTM Language Memorization):**
   - เมื่อข้อมูลจริงในชุด Train มีเพียง 42 ภาพจากรถยนต์ 18 คัน โมเดลมีแนวโน้มจดจำลำดับพยัญชนะที่มีในชุด Train (เช่น `กน`, `กย`, `สด`)
   - สิ่งนี้ยืนยันว่าการทำงานระดับ Single-Frame มีข้อจำกัดทางสถิติ และจำเป็นต้องอาศัย **Track-level Weighted Voting** และ **Thai Plate Format Validator** ในสัปดาห์ที่ 11 เพื่อแก้ปัญหาในระดับภาพรวมของยานพาหนะได้อย่างแท้จริง
