# Weekly Recap — Week 3: Data Pipeline & Dataset Expansion

- **ช่วงเวลา:** Week 3 (เฟส 1: Data Pipeline & Scene-Level Split)
- **สถานะ:** สำเร็จตาม Exit Criteria (`dvc repro prepare_det` reproducible, Zero Data Leakage)

---

## 1. งานที่ทำสำเร็จ
1. **Class Mapping Adapter & External Ingestion ([dataset_utils.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/src/detection/dataset_utils.py) & [ingest_external.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/scripts/ingest_external.py)):**
   - รองรับการแปลง Synonyms ของคลาสรถภายนอก (เช่น Roboflow format) ให้เข้าสู่ 5 คลาสมาตรฐานตาม DEC-002 / DEC-004 และรองรับนามสกุล `.jpg`, `.jpeg`, `.png` ครบถ้วน
   - นำเข้าชุดข้อมูลภายนอกจริงจาก Roboflow `thai-vehicle-2` (CC BY 4.0 `[ยังไม่ยืนยัน ตรวจแหล่งทางการเสมอ]`) เข้าสู่ชุด `train` ได้ 286 เฟรม และแปลง 8 คลาสภายนอก (`bus`, `car`, `motorcycle`, `pickup`, `songthaew`, `truck`, `tuktuk`, `van`) เข้าสู่ 5 คลาสของโปรเจกต์อย่างถูกต้อง
   - มีการ์ดป้องกันการดึงเฟรมจากฉากประเมินผล (`scene_01_cctv` สำหรับ `dev` และ `scene_02_gate` สำหรับ `test`) มาสร้างชุด `train` อย่างเด็ดขาด (`filter_non_eval_scene_dirs`)
2. **ขยายชุดประเมินผลและการ Pre-label คลาส Pickup ([prelabel_det.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/scripts/prelabel_det.py)):**
   - แยกชุด `data/eval/det_eval_v1_draft` (480 เฟรม: 240 เฟรมจาก `scene_01_cctv` และ 240 เฟรมจาก `scene_02_gate`) ออกจากชุด `data/eval/det_eval` (`v0` จำนวน 120 เฟรม) เพื่อรักษาความสามารถในการทำซ้ำของ `EXP-001`
   - เพิ่มระบบ Heuristic Candidate Assistance สำหรับช่วยตีกรอบร่างคลาส `pickup` (ID 2) โดยติดป้ายสถานะ `[ป้ายร่างจากโมเดล (Draft) — ต้องตรวจแก้ด้วยตา 100% ใน CVAT ก่อนใช้วัดผลจริง]`
3. **Data Preparation Pipeline ([prepare_data.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/scripts/prepare_data.py)):**
   - **64-bit Pure AC Structural pHash:** ตัดพจน์ DC ทิ้งและใช้สัมประสิทธิ์ AC ความถี่ต่ำ 64 ตัวแรกเทียบกับ Median ตัดภาพซ้ำซ้อนในชุด `train` ที่มี Hamming distance $\le 5$ อย่างมีประสิทธิภาพ
   - **Cross-Split Leakage Guard:** ตรวจสอบความแยกขาดของ Scene ID และค่า pHash ระหว่าง `train` vs `dev` vs `test` ป้องกัน Data Leakage 100%
   - **Bounding Box Sanitization:** ตัดขอบเขตพิกัดให้อยู่ใน $[0, 1]$ และกรองกล่องเสื่อมทิ้ง
4. **Dataset Profiling, Dynamic EDA Report & DVC Integration:**
   - รายงานสถิติ Class Imbalance และขนาดกล่อง COCO (Small / Medium / Large) พร้อมบทวิเคราะห์เชิงวิศวกรรมแบบ Dynamic ใน `docs/experiments/EDA-week03.md`
   - ผูกสเตจ `prepare_det` ใน `dvc.yaml` (ติดตามทั้ง `images` และ `labels`) รันซ้ำได้ผลเดิม 100%
5. **Unit Tests:**
   - [test_data_pipeline.py](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/tests/test_data_pipeline.py) ผ่าน 100% (รวม 53 ข้อ ครอบคลุมทั้ง Geometry, Metrics, Pipeline, pHash, Leakage Guard, และ Pickup Heuristic)

---

## 2. บทเรียนเชิงวิศวกรรม
- **pHash ป้องกัน Static CCTV Overfitting:** ในฉากจราจร รถที่ติดไฟแดงมักให้ภาพที่แทบจะเหมือนกันทุกพิกเซล การใช้ pHash ตัดเฟรมที่มี Hamming distance $\le 5$ ช่วยลดความซ้ำซ้อนในชุด Train และประหยัดเวลาการเทรนใน Week 4 ได้อย่างมาก
- **ความสำคัญของ Scene-level Split:** การแยกระดับฉากทำให้แน่ใจว่าค่า mAP บน `dev` และ `test` สะท้อนความสามารถในการรับมือกับสภาพแวดล้อมใหม่ (Generalization) อย่างแท้จริง
