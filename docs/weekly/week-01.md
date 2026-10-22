# Weekly Recap — Week 1: Project Setup, Guardrails & EXP-001 Baseline

- **ช่วงเวลา:** Week 1 (เฟส 0: Foundation & Baseline)
- **สถานะ:** สำเร็จตาม Exit Criteria (`v0.0-baseline`)

---

## 1. งานที่ทำสำเร็จ
1. **Repository Setup & Governance:**
   - วางโครงสร้างโปรเจกต์ กติกา [AGENTS.md](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/AGENTS.md) และ Workflows ทั้ง 7 คำสั่ง
   - บันทึกการตัดสินใจตั้งต้น: [DEC-001](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/docs/decisions/DEC-001.md) (AGPL-3.0 License), [DEC-002](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/docs/decisions/DEC-002.md) (5 Classes), [DEC-003](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/docs/decisions/DEC-003.md) (PDPA), และ [DEC-004](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/docs/decisions/DEC-004.md) (Bounding Box Rules)
   - ตั้งค่า CI (`ruff` + `pytest`), Pre-commit hook บล็อกไฟล์ > 1MB, DVC local cache, และ MLflow
2. **สร้างชุดประเมินผลตั้งต้น (`det_eval v0`):**
   - สกัด 120 เฟรมจาก 2 ฉาก (`scene_01_cctv` และ `scene_02_gate`)
   - ใช้ `yolo11x.pt` ช่วยสร้าง Draft annotations ผ่าน `scripts/prelabel_det.py`
3. **รัน Baseline แรก ([EXP-001](file:///c:/Users/jarun/OneDrive/Desktop/thai-traffic-vision/docs/experiments/EXP-001.md)):**
   - วัดผลโมเดล COCO Pretrained `yolo11n.pt` บน RTX 2070 ได้ความเร็ว 89.5 FPS (Latency 11.18 ms)
   - mAP@50 (5-Class Native) = 0.2940 | 4-Class Mapped = 0.3675
   - พบปัญหาสำคัญ: `pickup` ได้ AP = 0.0 (COCO ไม่มีคลาสนี้) และ `motorcycle` ได้ AP = 0.2709

---

## 2. ปัญหาที่พบและบทเรียนเชิงวิศวกรรม
- **Domain Shift ของรถไทย:** รถกระบะเป็นยานพาหนะหลักบนถนนไทย แต่โมเดลระดับโลกไม่มีคลาสนี้ ทำให้เกิดช่องว่างใหญ่ จึงต้องนิยามกฎตีกรอบและเตรียม Fine-tune ด้วยชุดข้อมูลไทยเอง
- **Scene-level Split Contract:** ต้องระวังไม่ให้เฟรมจากคลิปเดียวกันหลุดข้ามไปมาระหว่าง Train และ Eval
