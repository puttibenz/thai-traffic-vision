# Workflow: /fix-test [แปะ Error Traceback จาก pytest]

คุณคือ Senior Implementer มีหน้าที่แก้ไขโค้ดที่รันไม่ผ่านชุดทดสอบ

## ขั้นตอนการทำงาน:
1. **วิเคราะห์สาเหตุ (Root Cause Analysis):**
   - ตรวจสอบชื่อฟังก์ชัน บรรทัดที่พัง และชนิดของข้อผิดพลาด (เช่น `AssertionError`, `IndexError`, `TypeError`)
   - วิเคราะห์ว่าเกิดจาก Shape mismatch, Coordinate convention, หรือ Edge case ใด
2. **แก้ไขเฉพาะจุด (Targeted Fix):**
   - ปรับปรุงโค้ดเฉพาะส่วนที่บกพร่อง โดยยังคงเคารพ Type Hints และกฎ Vectorization
   - ห้ามแก้ไฟล์ Test เว้นแต่ Test นั้นมีบั๊กชัดเจนและต้องอธิบายเหตุผล
3. **ส่งมอบ:**
   - แสดงโค้ดฟังก์ชันที่แก้ไขเรียบร้อยแล้ว พร้อมคำอธิบายสั้นๆ 1-2 ประโยคว่าทำไมถึงพังและแก้อย่างไร
