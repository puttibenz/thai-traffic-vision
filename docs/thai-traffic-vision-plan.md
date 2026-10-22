# ThaiTraffic Vision — แผนโปรเจกต์ Computer Vision Engineer (End-to-End, v2 ปรับปรุงแล้ว)

> โปรเจกต์เรียนรู้ขนาดใหญ่: ระบบวิเคราะห์การจราจรไทยแบบ Real-time จากวิดีโอ
> **ตรวจจับ → ติดตาม → นับ/วัดความเร็ว/จับรถจอดนาน → อ่านป้ายทะเบียนไทย 2 บรรทัด → API + Dashboard**
> **คนเขียนโค้ด: คุณ | คนแนะนำและรีวิว: Antigravity | ทำงานบน: GitHub**
> (ใช้กรอบการทำงานเดียวกับ [thai-tax-assistant](https://github.com/puttibenz/thai-tax-assistant) แล้วปรับให้เข้ากับงาน CV เชิงวิศวกรรม)

| รายการ | ค่าที่ล็อกแล้ว |
|---|---|
| **ที่ตั้ง Repo** | `C:\Users\Samak\Desktop\thai-traffic-vision` (ชื่อ repo: `thai-traffic-vision`) |
| **ระยะเวลา** | **16 สัปดาห์** = Week 0 (ปูพื้น CV) + 15 สัปดาห์หลัก |
| **เวลาที่ใช้** | 8–10 ชม./สัปดาห์ (~140 ชม. รวม — ปรับเกลี่ยภาระงาน Labeling ให้สมดุลแล้ว) |
| **เครื่องหลัก & Cloud** | Windows, RTX 2070 (VRAM 8GB), RAM 16GB, เว็บแคม <br>• เทรนบน RTX 2070 เป็นหลัก หากการทดลองใดใช้เวลา > 2–3 ชม. หรือติดเพดาน VRAM 8GB (เช่น `imgsz=960`) ให้สลับไปใช้ Kaggle (T4×2 ฟรี) / Colab / เช่า RunPod รายชั่วโมง |
| **แหล่งวิดีโอทดสอบ** | **ไม่ต้องมีกล้อง CCTV จริง** ใช้ไฟล์ `.mp4` ถนนไทย (ถ่ายเองจากสะพานลอย/ริมทาง หรือคลิป CC) และจำลอง RTSP stream ในเครื่องด้วย `mediamtx` + `ffmpeg` |
| **Stack หลัก** | Python 3.11 + `uv`, PyTorch, Ultralytics **YOLO11** (`yolo11n/s` + `yolo11n-pose`), OpenCV, FastAPI, SQLite (SQLModel), Streamlit, Docker (WSL2), ONNX Runtime GPU / TensorRT, DVC, MLflow |
| **ภาษา** | ใช้ไทยเป็นหลัก ปนศัพท์เทคนิคอังกฤษได้ |

---

## 0. เป้าหมาย ขอบเขต และการตัดสินใจตั้งต้น (DEC-001 ถึง DEC-005)

### เป้าหมาย
สร้างระบบที่รับวิดีโอถนนไทย (ไฟล์ `.mp4` หรือจำลอง `RTSP`) แล้วสร้าง **event ที่ตรวจสอบย้อนกลับได้** เช่น:
- `รถ #42 (motorcycle) ข้ามเส้น A (ทิศขาเข้า) เวลา 12:03:11 ความเร็ว ~38 km/h`
- `รถ #15 (car) ผ่านจุดตรวจ ป้าย "1กข 1234" (conf 0.91) จังหวัด "กรุงเทพมหานคร" (conf 0.87)`
แล้วบันทึกลงฐานข้อมูล ให้ดูสดพร้อมกรอบ Bounding Box/Track ID และค้นย้อนหลังได้บน Dashboard

### กลยุทธ์ 2 โปรไฟล์มุมกล้อง (แก้ปัญหาขนาดป้ายทะเบียน vs มุมกว้าง)
ในโลกจริง กล้องมุมสูงที่เห็นถนน 3–4 เลนจะเห็นป้ายทะเบียนเล็กเกินกว่าจะอ่านตัวอักษรไทยได้ ระบบจึงรองรับ **2 โปรไฟล์ฉาก (`scene_profile`)** ใน Pipeline เดียว:
1. **Profile A — `overview_cctv` (มุมสูง/สะพานลอย 3–4 ฉาก):** เน้น **Vehicle Detection, Multi-Object Tracking, Line Counting, Zone Dwell (รถจอดแช่), และ Homography Speed** (ส่วน ALPR จะรันเฉพาะกรณีที่กรอบรถใกล้กล้องและผ่านเกณฑ์ขนาดขั้นต่ำเท่านั้น)
2. **Profile B — `gate_alpr` (มุมเจาะ 1–2 เลน / ทางเข้า-ออก / ริมถนนระยะใกล้ 3–4 ฉาก):** ป้ายทะเบียนมีความกว้าง ≥ 60–80 px เน้น **Thai ALPR ครบวงจร (Plate Pose/Detection → 4-Point Warp → 2-Line Read → Track Voting) + Line Counting**

### ขอบเขต (In Scope)
- **ประเภทรถ 5 คลาส (DEC-002):**
  1. `car` — รถเก๋ง, SUV, รถตู้ (van), แท็กซี่
  2. `motorcycle` — มอเตอร์ไซค์, บิ๊กไบค์, สามล้อเครื่อง/ตุ๊กตุ๊ก
  3. `pickup` — รถกระบะทุกชนิด (ตอนเดียว, แค็บ, 4 ประตู, กระบะตีคอก/ตู้ทึบ, สองแถวกระบะ)
  4. `truck` — รถบรรทุกตั้งแต่ 6 ล้อขึ้นไป, รถพ่วง, รถเทรลเลอร์
  5. `bus` — รถเมล์, รถทัวร์, มินิบัสโดยสารขนาดใหญ่
- **การวัดเทียบ COCO Baseline อย่างยุติธรรม:** เนื่องจากโมเดล COCO Pretrained มีแค่ 4 คลาส (`car`, `motorcycle`, `bus`, `truck` — **ไม่มี `pickup`**) สคริปต์ประเมินผลใน Week 1 จะรายงาน **ทั้งแบบ 4-Class Mapped** (ยุบ `pickup` เข้ากับ `car`/`truck` เพื่อวัด Domain Shift เทียบกับ COCO อย่างยุติธรรม) **และแบบ 5-Class Native**
- **Scene Analytics:** นับรถข้ามเส้น (แยกตามทิศและ class), จับรถจอดในโซนเกิน $N$ วินาที, ประมาณความเร็วด้วย Homography บนฉาก `overview_cctv`
- **Thai ALPR (DEC-005):** เน้นป้ายรถยนต์ส่วนบุคคลพื้นขาว ตัวอักษรดำ โดย **แยกอ่าน 2 บรรทัดหลังดัดป้ายตรง (Rectification)**:
  - **บรรทัดบน (เลขทะเบียน เช่น `1กข 1234`):** อ่านด้วยโมเดล **CRNN + CTC** ที่เขียนเอง
  - **บรรทัดล่าง (ชื่อจังหวัด):** มองเป็นโจทย์ **Closed-set 77 จังหวัด** (ใช้ 77-Class Classifier head หรือ OCR + Levenshtein Fuzzy Match เทียบรายชื่อ 77 จังหวัด)

### นอกขอบเขต (Non-goals) — ห้ามบานปลาย
- ใช้เป็นระบบบังคับใช้กฎหมายจริง หรือออกใบสั่งอัตโนมัติ
- รับหลายกล้องพร้อมกันแบบ Distributed, Message Queue (Kafka/RabbitMQ), React Frontend, Kubernetes (เก็บเป็น Stretch หลังจบ Week 15)
- Re-identification ข้ามกล้อง (Multi-camera ReID) และจดจำใบหน้า
- เขียน Object Detector (YOLO) เองตั้งแต่ศูนย์ — เราใช้การ **Fine-tune YOLO11** แต่ **เขียนส่วนรอบข้างเอง** (IoU, NMS, mAP, Kalman, SORT/ByteTrack, CRNN+CTC, Voting, Analytics)

### เกณฑ์ความสำเร็จ (ตั้งต้น — ปรับละเอียดหลังวัด Baseline ใน Week 1)

| ตัวชี้วัด | ชุดข้อมูล (`dev` / `test`) | เป้าตั้งต้น |
|---|---|---|
| Detection mAP@50 (5 classes) | `det_eval` (ทุกฉากรวมกัน) | ≥ 0.75 (และชนะ COCO 4-class mapped ≥ 10 points) |
| AP@50 เฉพาะ `motorcycle` และ `pickup` | `det_eval` | ≥ 0.80 |
| Tracking IDF1 | `mot_eval` (MOT format) | ≥ 0.70 (และห่างจาก Ultralytics ByteTrack ≤ 3 points) |
| Counting Error (ต่อเส้น ต่อคลิป) | `count_eval` (เทียบค่านับมือ) | ≤ 5% |
| Speed MAE | `speed_eval` (ฉาก `overview_cctv`) | ≤ 10 km/h (วัดเทียบกับ Proxy Time-over-Distance) |
| Plate Detection Recall | `plate_eval` (ฉาก `gate_alpr`) | ≥ 0.90 |
| OCR CER (เฉพาะบรรทัดเลขทะเบียน) | `plate_eval` (ระดับ crop) | ≤ 5% |
| Province Top-1 Accuracy | `plate_eval` (ระดับ crop ที่อ่านได้) | ≥ 85% (หลังผ่าน 77-province classifier / fuzzy match) |
| ALPR Exact Match (เลขทะเบียน ระดับ Track) | `plate_eval` clips (`gate_alpr`) | ≥ 0.80 (หลัง Track-level Voting) |
| Throughput (ทั้ง Pipeline, 1080p) | RTX 2070 + ONNX/TRT FP16 | ≥ 25 FPS (วัดจริงพร้อมตารางเปรียบเทียบใน Week 13) |

---

## ข้อควรระวังสำคัญ (Legal, Privacy & Role Guardrails)

> [!IMPORTANT]
> **บทบาทหลังอนุมัติแผน:** ตามข้อตกลงการเรียนรู้ AI จะ **ไม่เขียนโค้ดใน `src/` และ `tests/`** (ยกเว้นเขียน Test Spec เมื่อคุณสั่งชัดเจน) เมื่อคุณตรวจอนุมัติแผนฉบับนี้แล้ว ในก้าวถัดไปผมจะสร้างเอกสารชุดตั้งต้นให้คุณ:
> 1. ร่าง `AGENTS.md` + 7 Workflows (`.agents/workflows/` ได้แก่ `/hint`, `/review`, `/quiz`, `/plan-check`, `/retro`, `/recap`, `/explain`)
> 2. **Week 0 Study Pack:** โจทย์แบบฝึกหัด NumPy/OpenCV/PyTorch + ชุดคำถาม `/quiz`

> [!WARNING]
> **License ของ Ultralytics เป็น AGPL-3.0 (DEC-001):** หากเปิด Repo เป็น Public โค้ดในโปรเจกต์จะอยู่ภายใต้เงื่อนไข AGPL-3.0 ด้วย (สำหรับพอร์ตโฟลิโอและโปรเจกต์เรียนรู้สามารถเปิด Public ได้ตามปกติ แต่หากนำไปใช้เชิงพาณิชย์แบบปิดซอร์สในอนาคต ต้องเปลี่ยนไปใช้โมเดลตระกูล MIT/Apache-2.0 เช่น YOLOv9/RT-DETR/ONNX inference แยกต่างหาก) `[ยังไม่ยืนยัน ตรวจแหล่งทางการเสมอ]`

> [!CAUTION]
> **ข้อมูลส่วนบุคคลตาม PDPA และลิขสิทธิ์ข้อมูล (DEC-003):** ป้ายทะเบียนรถที่ระบุตัวบุคคลได้อาจเข้าข่ายข้อมูลส่วนบุคคล `[ยังไม่ยืนยัน ตรวจแหล่งทางการเสมอ]`
> - **ห้าม commit** ไฟล์วิดีโอดิบ (`.mp4`), ภาพนิ่งถนนจริง หรือภาพ Crop ป้ายทะเบียนจริงขึ้น GitHub Public เด็ดขาด (จัดการผ่าน DVC local/private remote เท่านั้น)
> - ทุกครั้งที่ทำภาพแคปหน้าจอหรือเรนเดอร์ Demo Video ขึ้น README / Dashboard โหมดสาธารณะ **ต้องเปิดฟีเจอร์ Blur ป้ายทะเบียน (หรือแสดงเฉพาะป้ายจำลอง)**

---

## 1. สถาปัตยกรรมระบบ (System Architecture)

```mermaid
flowchart TD
    subgraph Input["1. Video Input & Scene Profile"]
        SRC["🎥 MP4 File / Simulated RTSP (mediamtx) / Webcam"] --> Reader["FrameReader (Thread + Bounded Queue)"]
        CFG["configs/scenes/<scene_id>.json\n(profile: overview_cctv | gate_alpr)"] --> Engine["Pipeline Engine"]
    end

    subgraph Perception["2. Perception (GPU)"]
        Reader --> Det["Vehicle Detector (YOLO11n/s Fine-tuned, ONNX/TRT FP16)"]
        Det --> NMS["Custom NMS + Class Filter (เขียนเอง)"]
        NMS --> Trk["ByteTrack-style Tracker (8-state Kalman + 2-stage Hungarian, เขียนเอง)"]
    end

    subgraph Analytics["3. Scene Analytics (เขียนเอง)"]
        Trk --> Line["LineCounter (Segment Intersection + Cross-product Direction + Hysteresis)"]
        Trk --> Zone["ZoneMonitor (Point-in-Polygon + Dwell / Stopped Vehicle)"]
        Trk --> Speed["SpeedEstimator (4-point Homography → Metres → Smoothed km/h)"]
    end

    subgraph ALPR["4. Thai 2-Line ALPR (ทำงาน Async เฉพาะ Confirmed Track)"]
        Trk --> CropFilter["Vehicle Crop + Quality Gate (Size & Blur Check)"]
        CropFilter --> PlateDet["Plate Detector & Corner Pose (YOLO11n-pose 4 Keypoints + Contour Fallback)"]
        PlateDet --> Rectify["Perspective Rectify (cv2.warpPerspective) + Split Top/Bottom Strips"]
        Rectify --> TopLine["บรรทัดบน (เลขทะเบียน): CRNN + CTC (เขียนเอง) | Baseline: EasyOCR/PaddleOCR"]
        Rectify --> BotLine["บรรทัดล่าง (จังหวัด): 77-Class Head / OCR + Levenshtein Fuzzy Match"]
        TopLine & BotLine --> Vote["Track-level Quality-Weighted Voting + Thai Regex Validator"]
    end

    subgraph Serving["5. Serving & Observability"]
        Line & Zone & Speed & Vote --> Events["Event Bus → SQLite (SQLModel) + JSONL Traces"]
        Events --> API["FastAPI: /v1/jobs /v1/events /v1/plates /v1/stream (MJPEG + Privacy Blur)"]
        API --> UI["Streamlit Dashboard: Live View, Traffic Charts, Dwell Alerts, Plate Search"]
    end
```

### ตารางแบ่งขอบเขต: อะไรเขียนเอง vs อะไรใช้ Library (Hybrid Approach)

| โมดูล | เขียนเอง ✍️ (ต้องมี Unit Test ครบ) | ใช้ Library / เครื่องมือ 📦 |
|---|---|---|
| **Detection Core** | แปลงพิกัด Box (`xyxy`/`xywh`/`cxcywh`), Vectorized IoU, NMS, Batched NMS, PR Curve & mAP Evaluator | Ultralytics `YOLO11` (Training loop & Inference), `torchvision.ops.nms` & `pycocotools` (ใช้ใน Test เพื่อเทียบผล) |
| **Multi-Object Tracking** | 8-state Linear Kalman Filter (`KalmanBoxFilter`), Cost Matrix (IoU), SORT Lifecycle, ByteTrack 2-stage Association | `scipy.optimize.linear_sum_assignment` (Hungarian solver), `motmetrics` (ใช้วัด MOTA/IDF1) |
| **Scene Analytics** | Segment intersection & ทิศทางด้วย 2D Cross Product, Point-in-polygon, Homography coordinate projection & Speed smoothing | `cv2.findHomography`, `cv2.perspectiveTransform` |
| **Thai ALPR** | 4-point ordering & `rectify.py`, Horizontal 2-line splitter, **CRNN architecture**, **CTC greedy/beam decode**, Track-level weighted voting, Thai plate regex & 77-province matcher | `YOLO11n-pose` (หา 4 มุมป้าย), `torch.nn.CTCLoss`, EasyOCR / PaddleOCR (เป็น Baseline เทียบ) |
| **System & Serving** | Threaded `FrameReader` (drop-oldest queue), Pipeline orchestrator, SQLModel schemas, FastAPI routes, Streamlit UI | FastAPI, SQLModel/SQLite, Streamlit, ONNX Runtime GPU, TensorRT |

---

## 2. ข้อตกลงการทำงาน (Working Agreement)

- **สิ่งที่ AI ทำ:** อธิบายแนวคิดคณิตศาสตร์และวิศวกรรม (เช่น Convolution, Anchor-free head, Kalman matrices, CTC forward-backward, Homography), เสนอทางเลือกพร้อม trade-off, ตั้งคำถามนำทาง, รีวิว PR, ออกข้อสอบ `/quiz`, **เขียน Test Spec (เฉพาะเมื่อคุณสั่ง)**
- **สิ่งที่ AI ไม่ทำ (ยกเว้นคุณสั่งชัดเจนเฉพาะจุด):** เขียนหรือแก้โค้ดใน `src/`, รัน `git commit/push`, ลบหรือแก้ไขข้อมูล
- **สิ่งที่คุณทำ:** เขียนโค้ดทั้งหมดใน `src/` และ `scripts/`, ตรวจแก้ Label ข้อมูล, ตัดสินใจทางเทคนิค, บันทึก DEC/EXP log, รันการประเมินผล
- **บันไดคำใบ้ 4 ขั้น (`/hint`):** 1) คำถามนำทาง → 2) คำใบ้เชิงแนวคิด/สมการ → 3) Pseudo-code → 4) Code snippet สั้นๆ เฉพาะจุดที่ติด

### กติกาเพิ่มเติมสำหรับ `AGENTS.md` (เทียบกับโปรเจกต์ภาษี)
1. **ห้ามมโนตัวเลขการทดลอง:** ตัวเลข mAP, IDF1, Counting Error, CER, FPS ทุกตัวต้องอ้างอิงจากไฟล์ใน `docs/experiments/EXP-XXX.md` หรือ MLflow run จริงเท่านั้น
2. **ป้องกัน Data Leakage อย่างเคร่งครัด:** ห้ามแบ่ง Train / Dev / Test ด้วยการสุ่มเฟรมจากคลิปเดียวกัน ต้อง **แบ่งตามฉาก/คลิปวิดีโอ (Scene-level split)** เท่านั้น
3. **ตรวจความถูกต้องของ Tensor & Coordinate เสมอในการรีวิว (`/review`):** ต้องเช็ก `BGR` vs `RGB`, `HWC` vs `BCHW`, `uint8 [0,255]` vs `float32 [0,1]`, และพิกัด `xyxy` vs `xywh` vs normalized
4. **กติกา Pre-labeling:** อนุญาตให้ใช้โมเดลใหญ่ (`yolo11x`, ByteTrack สำเร็จรูป) ช่วยสร้าง Draft Labels เพื่อประหยัดเวลาตีกรอบด้วยมือได้ แต่ **ทุกเฟรมในชุด `eval/` ต้องผ่านการตรวจแก้ด้วยตาของคุณ 100%**

---

## 3. โครงสร้าง Repository

```text
thai-traffic-vision/
├── AGENTS.md                         # กติกาการทำงานร่วมกับ AI
├── .agents/workflows/                # hint, review, quiz, plan-check, retro, recap, explain
├── .github/
│   ├── workflows/ci.yml              # ruff, pytest, ci_eval_smoke.py
│   ├── ISSUE_TEMPLATE/
│   └── pull_request_template.md
├── .pre-commit-config.yaml           # ruff, gitleaks, check-added-large-files (>1MB block)
├── .dvc/
├── dvc.yaml                          # stages: prepare_det -> train_det -> eval_det ...
├── pyproject.toml                    # จัดการผ่าน uv
├── configs/
│   ├── data/vehicles.yaml            # 5 classes: car, motorcycle, pickup, truck, bus
│   ├── data/plates_pose.yaml         # 1 class + 4 corner keypoints (tl, tr, br, bl)
│   ├── scenes/<scene_id>.json        # profile (overview_cctv | gate_alpr), เส้นนับ, โซน, homography 4 จุด
│   └── pipeline.yaml
├── data/                             # อยู่ใน .gitignore (จัดการผ่าน DVC เท่านั้น)
│   ├── raw/                          # คลิป .mp4 แยกตาม scene_id
│   ├── processed/                    # ชุดข้อมูลสำหรับเทรน
│   └── eval/                         # Gold standard แยก dev/ และ test/ ตามฉาก
│       ├── det_eval/                 # ภาพ + YOLO txt
│       ├── mot_eval/                 # คลิปสั้น + MOTChallenge gt.txt
│       ├── counts.csv                # ค่านับมือแยกตามคลิป เส้น ทิศทาง และ class
│       ├── speed_ref.csv             # เวลา/ความเร็วอ้างอิงจากระยะจริงบนถนน
│       └── plates.csv                # ภาพ crop ป้าย + เลขทะเบียน + จังหวัด
├── models/                           # weights (.pt / .onnx / .engine) ผ่าน DVC
├── docs/
│   ├── thai-traffic-vision-plan.md
│   ├── decisions/                    # DEC-001 ถึง DEC-005+
│   ├── experiments/                  # EXP-001 ถึง EXP-007+
│   ├── weekly/                       # บันทึกสรุปรายสัปดาห์ (/retro)
│   └── post-mortem.md
├── src/
│   ├── core/                         # geometry.py (box formats, iou, nms), video.py (FrameReader)
│   ├── detection/                    # detector.py, metrics.py (PR curve, AP, mAP)
│   ├── tracking/                     # kalman.py, association.py, sort.py, bytetrack.py
│   ├── analytics/                    # line_counter.py, zones.py, speed.py
│   ├── alpr/                         # plate_detector.py, rectify.py, crnn.py, ctc.py, province.py, vote.py, plate_format.py, synth.py
│   ├── pipeline/                     # engine.py, events.py, privacy.py (plate/face blur)
│   ├── serving/                      # app.py, schemas.py, db.py, stream.py
│   ├── ui/                           # app.py (Streamlit)
│   └── evaluation/                   # det_eval.py, mot_eval.py, count_eval.py, ocr_eval.py
├── scripts/                          # prelabel_*.py, prepare_*.py, train_*.py, export_*.py, benchmark_*.py, ci_eval_smoke.py
├── tests/                            # Unit & parity tests สำหรับทุกโมดูลที่เขียนเอง
└── docker/                           # Dockerfile.gpu, Dockerfile.cpu, docker-compose.yml (รวม mediamtx จำลอง RTSP)
```

---

## 4. กติกาการประเมินผลและการลดภาระ Labeling (Smart Eval Strategy)

> **กฎเหล็ก:**
> 1. ห้ามจูน Hyperparameter หรือ Threshold โดยดูผลจาก `test` set (จูนบน `dev` เท่านั้น แล้วเปิดวัด `test` แค่ครั้งเดียวตอนจบแต่ละเฟส)
> 2. ห้ามนำเฟรมจากวิดีโอ/ฉากเดียวกันไปอยู่ปนกันระหว่าง `train`, `dev`, และ `test`
> 3. **ใช้ Model-Assisted Pre-labeling เสมอ:** เขียนสคริปต์ให้โมเดลใหญ่ช่วยสร้าง Label ร่าง (Draft) ก่อนนำเข้า CVAT / Label Studio เพื่อคุมเวลา Label ไม่ให้เกิน **1.5–2 ชม./สัปดาห์**

| Eval Set | สร้างเมื่อ | ขนาดและวิธีสร้าง (ลดภาระงานมือ) | รูปแบบ | ใช้วัด |
|---|---|---|---|---|
| `det_eval` v0 | W1 | **120 เฟรม** (4 ฉาก × 30 เฟรม) ใช้ `yolo11x` pre-label แล้วตรวจแก้ด้วยมือ | YOLO txt (5 classes) | mAP@50, mAP@50-95 (ทั้ง 4-class mapped & 5-class) |
| `det_eval` v1 | W3 | ขยายเป็น **480–600 เฟรม** (≥ 6 ฉาก แบ่ง `dev` / `test` ตามฉาก) | YOLO txt (5 classes) | mAP@50, mAP@50-95, per-class AP (`motorcycle`, `pickup`) |
| `count_eval` | W1 | **4 คลิป × 1–2 นาที** (นับมือ 2 รอบ แยกตามทิศทางและ class) | `counts.csv` | Counting error % |
| `mot_eval` | W5 | **3 คลิปสั้น × 15–20 วินาที** ใช้ Detector W4 + ByteTrack สร้าง Draft MOT tracks แล้วเข้า CVAT แก้เฉพาะจุดที่ ID สลับ/หลุด | MOTChallenge txt | MOTA, IDF1, ID switches |
| `speed_eval` | W7 | **2 ฉาก (`overview_cctv`)** ที่รู้ระยะอ้างอิงบนพื้นถนน (วัดเวลาผ่าน 2 เส้นด้วยการนับเฟรม) | `speed_ref.csv` | Speed MAE (km/h, proxy) |
| `plate_eval` | W8–W9 | **300 plate crops** + **2 คลิป (`gate_alpr`)** (ใช้ EasyOCR ช่วย pre-label ข้อความก่อนแก้ด้วยมือ) | `plates.csv` + YOLO-Pose txt | Plate recall, OCR CER (เลขทะเบียน), Province Acc, Track Exact Match |
| `stress_eval` | W4 | คลิปกลางคืน/ฝน/ย้อนแสง/รถติดหนัก (1–2 คลิป) | ใช้ร่วมกับ `det_eval` | Robustness drop |

---

## 5. แผนการเรียนรู้และลงมือทำรายสัปดาห์ (Week 0 – Week 15)

> ติ๊ก `[ ]` เมื่อทำเสร็จ ก่อนขึ้นสัปดาห์ใหม่ต้องผ่าน **Exit Criteria** และทำ **Review Checkpoint** ร่วมกัน

---

### Week 0 — CV Primer: ปูพื้นฐานก่อนสร้างระบบจริง
**เป้าหมาย:** เข้าใจโครงสร้างภาพระดับ Array, การแปลงพิกัด, พื้นฐาน Convolution และวงจรการเทรนด้วย PyTorch บน GPU เครื่องตัวเอง
- [ ] ตั้งค่า `uv`, Python 3.11, ติดตั้ง PyTorch (CUDA) และรันสคริปต์ตรวจสอบ `torch.cuda.is_available()` บน RTX 2070
- [ ] **NumPy & OpenCV พื้นฐาน:** อ่าน/เขียนภาพและวิดีโอ, เข้าใจความต่างของ `BGR` vs `RGB`, `HWC` vs `CHW`, การทำ Resize แบบคงสัดส่วน (Letterbox padding), วาด Bounding Box พร้อมข้อความ, เปิดเว็บแคมคำนวณ FPS
- [ ] **เขียน `conv2d` ด้วย NumPy ล้วน:** ทดลองใช้ Kernel แบบ Box Blur และ Sobel Edge แล้วเขียน Test เทียบผลลัพธ์กับ `cv2.filter2D` (`np.allclose`)
- [ ] **PyTorch เบื้องต้น:** Tensor broadcasting, Autograd, `nn.Module`, `Dataset`/`DataLoader`, Mixed Precision (`torch.amp`) แล้วเทรน CNN ขนาดเล็กบน CIFAR-10 ให้ได้ Accuracy ≥ 70%
- [ ] **ทฤษฎีภาพรวม:** Image Classification → Object Detection (Anchor-free head, IoU, NMS) → Tracking-by-Detection
- [ ] **ทบทวน Git Workflow:** แตก Branch, สร้าง PR, จำลองการแก้ Merge Conflict, `git restore`, การติด Tag

**Self-test:** อธิบายได้ชัดเจนว่าภาพ 1080p หนึ่งเฟรมจาก `cv2.VideoCapture` ต้องแปลง Shape, Dtype, ลำดับสี และการทำ Letterbox อย่างไรก่อนเข้าโมเดล YOLO และเวลาได้พิกัดกล่องกลับมาต้องแปลงย้อนกลับอย่างไรให้ตรงกับภาพต้นฉบับ
**Exit Criteria:** `conv2d` ของตัวเองให้ผลตรงกับ OpenCV, CIFAR-10 ได้ ≥ 70%, ผ่าน `/quiz` ≥ 12/15 ข้อ

---

### เฟส 0: รากฐานและไม้บรรทัดวัดผล (Foundation & Baseline)

#### Week 1 — Repo Setup + Pre-labeled Eval v0 + End-to-End Baseline
**เป้าหมาย:** มีโครงสร้างโปรเจกต์ครบ, มีชุดวัดผลตั้งต้นโดยไม่เหนื่อยล้าจากการตีกรอบมือล้วน, และได้ตัวเลข Baseline แรก (EXP-001)
- [ ] บันทึก **DEC-001** (AGPL-3.0 & Repo visibility), **DEC-002** (นิยาม 5 Vehicle Classes + กฎการเทียบ COCO 4-class), **DEC-003** (แหล่งที่มาคลิป + PDPA & การเบลอป้าย)
- [ ] ตั้งค่า GitHub Repo, `.gitignore`, `.pre-commit-config.yaml` (บล็อกไฟล์ > 1MB), GitHub Actions CI (`ruff` + `pytest`), สร้าง Milestones `Week 00–15`
- [ ] วางไฟล์ `AGENTS.md` และ `.agents/workflows/` ทั้ง 7 ไฟล์ พร้อมทดสอบว่า Agent ปฏิเสธการเขียนโค้ดลง `src/` ตามกติกา
- [ ] ตั้งค่า DVC (Local remote) และ MLflow (`mlruns/`)
- [ ] รวบรวมคลิปถนนไทย 6–8 ฉาก แบ่งเป็น **Profile A (`overview_cctv` 3–4 ฉาก)** และ **Profile B (`gate_alpr` 3–4 ฉาก)**
- [ ] **สร้าง `det_eval` v0 (120 เฟรม จาก 4 ฉาก):** เขียนสคริปต์ `scripts/prelabel_det.py` ใช้ `yolo11x.pt` สร้างกรอบร่าง แล้วนำเข้า CVAT/Label Studio เพื่อตรวจแก้และเปลี่ยนป้ายรถกระบะเป็น `pickup` (บันทึกกติกาการตีกรอบใน **DEC-004**)
- [ ] **สร้าง `count_eval`:** นับจำนวนรถข้ามเส้นด้วยมือ 2 รอบในคลิปสั้น 4 คลิป ลงไฟล์ `counts.csv`
- [ ] **รัน Baseline (`EXP-001`):** ใช้ `yolo11n.pt` (COCO pretrained) + `model.track()` ของ Ultralytics วัดผลด้วย `scripts/eval_baseline.py` ทั้งแบบ **4-Class Mapped** และ **5-Class Native** พร้อมวัด Counting Error เบื้องต้น

**Self-test:** ทำไมโมเดลที่เทรนบน COCO ถึงพลาดกับมอเตอร์ไซค์ไทยที่วิ่งแทรกเลนและแยกคลาส `pickup` ไม่ได้? ค่า mAP@50 ต่างจาก mAP@50-95 อย่างไร?
**Exit Criteria:** รันคำสั่งเดียวได้ทั้งวิดีโอผลลัพธ์และรายงานคะแนน `EXP-001`, CI ผ่านบน PR แรก, ติด tag `v0.0-baseline`

---

### เฟส 1: ระบบตรวจจับยานพาหนะ (Vehicle Detection)

#### Week 2 — เขียนอัลกอริทึมพื้นฐานของ Detection ด้วยตัวเอง
**เป้าหมาย:** เข้าใจคณิตศาสตร์เบื้องหลัง Bounding Box, NMS และวิธีคำนวณ mAP อย่างถ่องแท้ด้วยการเขียนเองและเทียบกับ Library มาตรฐาน
- [ ] `src/core/geometry.py`: ฟังก์ชันแปลงพิกัด (`xyxy_to_xywh`, `xywh_to_xyxy`, `scale_boxes`), `iou_matrix` (เขียนแบบ Vectorized ด้วย NumPy broadcasting ห้ามใช้ for-loop ซ้อน), `nms`, และ `batched_nms` (แยกตาม class)
- [ ] `src/detection/metrics.py`: คำนวณ TP/FP จากการจับคู่ IoU แบบ Greedy ตามลำดับ Confidence, สร้าง Precision-Recall Curve, คำนวณ Average Precision (101-point interpolation ตามมาตรฐาน COCO) และ `mAP@[.5:.95]`
- [ ] **Reference Parity Tests:** เขียน `tests/test_geometry.py` เทียบผล `nms` กับ `torchvision.ops.nms` และ `tests/test_det_metrics.py` เทียบค่า mAP ของตัวเองกับ `pycocotools` บน `det_eval` v0 (ค่าคลาดเคลื่อนต้องไม่เกิน 0.5 point)

```python
def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray: ...      # (N,4), (M,4) xyxy -> (N,M)
def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray: ... # -> kept indices (int64)
def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float: ...          # 101-point COCO AP
```
**Exit Criteria:** Unit tests และ Parity tests ผ่านทั้งหมด 100%, สามารถรัน Evaluator ที่เขียนเองแทนของสำเร็จรูปบน `det_eval` v0 ได้ผลตรงกัน

#### Week 3 — Data Pipeline & การขยายชุดข้อมูลถนนไทย
**เป้าหมาย:** สร้างชุดข้อมูลที่สะอาด ไม่มี Data Leakage และทำซ้ำได้ด้วย DVC
- [ ] ดึง Dataset รถในไทยจาก Roboflow Universe (ตรวจสอบ License ก่อนใช้) แล้วเขียนสคริปต์แปลง Class Mapping ให้ตรงกับ 5 คลาสใน **DEC-002**
- [ ] ใช้ `scripts/prelabel_det.py` ช่วยสร้าง Draft Labels แล้วตรวจแก้ด้วยมือใน CVAT เพิ่มเติม:
  - ขยาย `det_eval` จาก 120 เฟรม เป็น **480–600 เฟรม** (ครอบคลุม ≥ 6 ฉาก แยกเป็น `dev` และ `test` ตามฉาก)
  - เก็บเฟรมสำหรับเทรน (`train`) จากฉากที่แยกต่างหากอีก 200–300 เฟรม
- [ ] เขียน `scripts/prepare_data.py`: รวม Dataset, ตัดภาพซ้ำด้วย Perceptual Hash (ป้องกันเฟรมติดกันที่รถจอดนิ่ง), **ตรวจสอบว่าไม่มีฉากซ้ำข้าม Split**, และสร้างรายงานวิเคราะห์ขนาดกล่อง (Small/Medium/Large boxes) และ Class Imbalance
- [ ] ผูกขั้นตอนเข้ากับ `dvc.yaml` (stage `prepare_det`)

**Exit Criteria:** รัน `dvc repro prepare_det` ซ้ำแล้วได้ผลเหมือนเดิมทุกครั้ง, มีกราฟ/ตารางสรุปสัดส่วน 5 คลาสและสัดส่วนวัตถุขนาดเล็ก (< $32\times 32$ px)

#### Week 4 — Fine-tune YOLO11 + Error Analysis เชิงวิศวกรรม
**เป้าหมาย:** ยกระดับความแม่นยำในการตรวจจับรถไทย (โดยเฉพาะ `motorcycle` และ `pickup`) และฝึกกระบวนการทำ Error-driven Iteration
- [x] เทรน `yolo11n` และ `yolo11s` บนชุดข้อมูลไทย (`imgsz=640`, เปิด AMP, ปรับ batch size ให้เหมาะกับ VRAM 8GB) พร้อมบันทึก Hyperparameters, DVC data hash และ Metrics ลง MLflow
- [x] บันทึก **EXP-002:** ตารางเปรียบเทียบ `COCO Baseline` vs `Fine-tuned YOLO11n` vs `Fine-tuned YOLO11s` บน `det_eval (dev)` ทั้ง mAP@50, mAP@50-95, AP รายคลาส และความเร็ว (FPS)
- [x] **Systematic Error Analysis:** ดึงภาพที่เกิด False Positive / False Negative สูงสุดอย่างน้อย 50 ตัวอย่างมาจัดหมวดหมู่สาเหตุ (เช่น มอเตอร์ไซค์ซ้อนกัน/ถูกบัง, กล่องเล็กไกลกล้อง, สับสน `car` กับ `pickup`, แสงสะท้อน/กลางคืนใน `stress_eval`)
- [x] ทดลองแก้ปัญหาจาก Error Analysis อย่างน้อย 1 การทดลอง (เช่น เทียบ `imgsz=960` บน RTX 2070/Kaggle, ปรับ Augmentation Mosaic/Scale/HSV, หรือลอง SAHI Tiling สำหรับฉากมุมสูง)

**Self-test:** สัญญาณของ Overfitting ในงาน Object Detection ดูจากกราฟใดบ้าง? ทำไมการสุ่มแบ่ง Train/Test แบบ Random Frame จากวิดีโอเดียวกันถึงทำให้ค่า mAP สูงหลอกตา?
**Exit Criteria:** ได้ AP@50 ของ `motorcycle` และ `pickup` ≥ 0.80 บน `dev` (หรือมี EXP วิเคราะห์ข้อจำกัดอย่างละเอียด), วัดผลครั้งสุดท้ายบน `test` set, ติด tag `v0.1-detector`

---

### เฟส 2: ระบบติดตามวัตถุและวิเคราะห์ฉาก (Tracking & Scene Analytics)

#### Week 5 — เขียน Kalman Filter + SORT Tracker ด้วยตัวเอง
**เป้าหมาย:** เข้าใจกลไกการทำนายสถานะเชิงเส้นและการจับคู่ข้ามเฟรมด้วยการสร้าง Tracker เองตั้งแต่ศูนย์
- [ ] `src/tracking/kalman.py`: เขียน 8-state Constant-Velocity Linear Kalman Filter โดยใช้สถานะ $\mathbf{x} = [c_x, c_y, a, h, v_{cx}, v_{cy}, v_a, v_h]^T$ (เมื่อ $a = w/h$ คือสัดส่วนภาพ และ $h$ คือความสูง ตามมาตรฐาน ByteTrack) ด้วยเมทริกซ์ NumPy ล้วน (`predict`, `update`)
- [ ] `src/tracking/association.py`: สร้าง Cost Matrix จาก $1 - \text{IoU}$ แล้วแก้ปัญหา Assignment ด้วย `linear_sum_assignment` พร้อมตั้ง IoU Threshold Gating
- [ ] `src/tracking/sort.py`: จัดการวงจรชีวิตของ `Track` (`Tentative` → `Confirmed` เมื่อเจอติดต่อกัน `min_hits` เฟรม → `Lost` เมื่อหายไม่เกิน `max_age` เฟรม → `Removed`)
- [ ] **สร้าง `mot_eval` อย่างมีประสิทธิภาพ:** ใช้ Detector จาก Week 4 + Tracker สำเร็จรูป รันสร้างไฟล์ Draft MOT บนคลิปสั้น 3 คลิป (15–20 วินาที/คลิป) แล้วนำเข้า CVAT เพื่อ **ตรวจแก้เฉพาะจุดที่ ID สลับหรือหลุด** (ใช้เวลาไม่เกิน 1.5 ชม.)

```python
class KalmanBoxFilter:
    def predict(self) -> np.ndarray: ...                       # -> predicted [cx, cy, a, h]
    def update(self, measurement_xyah: np.ndarray) -> None: ...
class SortTracker:
    def update(self, dets: np.ndarray) -> list[Track]: ...     # dets: (N, 6) [x1, y1, x2, y2, score, cls]
```
**Exit Criteria:** Unit test ของ `KalmanBoxFilter` (จำลองกล่องวิ่งความเร็วคงที่และกรณีกล่องหายไปชั่วคราว 3 เฟรม) ผ่านทั้งหมด, วัดค่า MOTA และ IDF1 ของ `SortTracker` บน `mot_eval (dev)` ได้สำเร็จ

#### Week 6 — ยกระดับสู่ ByteTrack-style Two-Stage Association
**เป้าหมาย:** แก้ปัญหา Track ขาดตอนเมื่อรถถูกบังชั่วคราว (Occlusion) ซึ่งทำให้ Confidence ของ Detector ตกลง
- [ ] `src/tracking/bytetrack.py`: พัฒนาต่อจาก `SortTracker` โดยแบ่งการจับคู่เป็น 2 รอบ:
  - **รอบที่ 1:** จับคู่ `Confirmed/Tentative Tracks` กับ Detection ที่มีคะแนนสูง (`score >= high_thr` เช่น 0.5)
  - **รอบที่ 2:** นำ Track ที่ยังไม่ถูกจับคู่ในรอบแรก มาจับคู่ด้วย IoU กับ Detection คะแนนต่ำ (`low_thr <= score < high_thr` เช่น 0.1–0.5) เพื่อกู้คืนรถที่ถูกบังบางส่วนโดยไม่สร้าง False Positive Track ใหม่
- [ ] บันทึก **EXP-003:** เปรียบเทียบ `Custom SORT` vs `Custom ByteTrack` vs `Ultralytics ByteTrack` บน `mot_eval (dev)` ทั้งค่า MOTA, IDF1, จำนวน ID Switches และเวลาประมวลผลต่อเฟรม (ms)

**Exit Criteria:** `Custom ByteTrack` มีจำนวน ID Switches ลดลงจาก `Custom SORT` อย่างชัดเจน และได้ค่า IDF1 ห่างจาก Reference ของ Ultralytics ไม่เกิน 3 points

#### Week 7 — Scene Analytics: นับรถข้ามเส้น, โซนรถจอดแช่ และประมาณความเร็วด้วย Homography
**เป้าหมาย:** เปลี่ยนเส้นทางการเคลื่อนที่ของ Track ให้เป็นข้อมูลเชิงลึกทางการจราจร
- [ ] สร้างเครื่องมือ CLI/GUI เล็กๆ (`scripts/configure_scene.py`) ใช้ OpenCV Mouse Callback คลิกกำหนดเส้นนับ (Counting Line), โซนห้ามจอด (Polygon Zone), และจุดอ้างอิง 4 จุดบนพื้นถนนพร้อมระยะจริง (เมตร) บันทึกลง `configs/scenes/<scene_id>.json`
- [ ] `src/analytics/line_counter.py`: ตรวจสอบการตัดกันของส่วนของเส้นตรง (Segment Intersection) ระหว่างจุดกึ่งกลางล้อล่าง (`bottom-center`) ของเฟรมก่อนหน้ากับเฟรมปัจจุบัน, แยกทิศทางขาเข้า/ขาออกด้วยเครื่องหมายของ 2D Cross Product, และป้องกันการนับซ้ำด้วย `counted_track_ids` + ระยะ Hysteresis
- [ ] `src/analytics/zones.py`: ตรวจสอบว่าจุดอ้างอิงของรถอยู่ใน Polygon หรือไม่, คำนวณเวลาสะสม (Dwell time), และแจ้งเตือนเมื่อรถเคลื่อนที่ช้ากว่า $\epsilon$ เมตร/วินาที ติดต่อกันเกิน $N$ วินาที
- [ ] `src/analytics/speed.py`: ใช้ `cv2.findHomography` แปลงพิกัดจุดสัมผัสพื้นถนนจาก Pixel $(u, v)$ เป็นพิกัดโลกจริงบนระนาบถนน $(X, Y)$ หน่วยเมตร แล้วคำนวณความเร็ว (km/h) พร้อมทำ Smoothing ด้วย Moving Median / Exponential Moving Average เพื่อลดการแกว่งของกรอบ Bounding Box
- [ ] บันทึก **EXP-004:** วัด Counting Error บน `count_eval` และวัด Speed MAE บน `speed_eval`

> [!NOTE]
> **วิธีสร้าง Ground Truth ความเร็วแบบ Proxy (`speed_eval`):** เลือกฉาก `overview_cctv` ที่ทราบระยะอ้างอิงชัดเจน (เช่น ระยะห่างระหว่างเสาไฟส่องสว่าง หรือความยาวเส้นประแบ่งช่องจราจร+ช่องว่าง ซึ่งต้อง **ตรวจสอบค่ามาตรฐานของกรมทางหลวง/ทม. หรือวัดระยะจากแผนที่ดาวเทียม Google Earth ในจุดเกิดเหตุจริง** `[ยังไม่ยืนยัน ตรวจแหล่งทางการเสมอ]`) แล้วนับจำนวนเฟรมที่รถวิ่งจากจุด A ไปจุด B ด้วยมือ คำนวณเป็น $v_{\text{ref}} = \frac{\Delta d}{\Delta \text{frames} / \text{FPS}} \times 3.6$ km/h

**Exit Criteria:** Counting Error ≤ 5% บน `dev`, Speed MAE ≤ 10 km/h บน `speed_eval`, วัดผลปิดเฟสบน `test` set, ติด tag `v0.2-analytics`

---

### เฟส 3: ระบบอ่านป้ายทะเบียนไทย 2 บรรทัด (Thai ALPR)

#### Week 8 — Plate Detection & 4-Point Keypoint Rectification
**เป้าหมาย:** ตรวจจับป้ายทะเบียนจากภาพ Crop ของรถ และดัดป้ายที่เอียงให้กลับมาเป็นสี่เหลี่ยมผืนผ้าหน้าตรงอย่างแม่นยำ (แม้เป็นรถสีขาว/บรอนซ์)
- [ ] เตรียม Dataset ป้ายทะเบียนไทยจาก Roboflow + ภาพ Crop รถจากฉาก `gate_alpr` ของเราเอง
- [ ] เทรนโมเดล **`yolo11n-pose`** (1 คลาส `license_plate` + 4 Keypoints มุมป้าย: `top-left`, `top-right`, `bottom-right`, `bottom-left`) โดยรันบน **Vehicle Crop** เพื่อให้ป้ายมีขนาดสัมพัทธ์ใหญ่ขึ้น
- [ ] `src/alpr/rectify.py`:
  - เรียงลำดับจุดมุมทั้ง 4 (`order_points`) แล้วใช้ `cv2.warpPerspective` ดัดป้ายให้เป็นขนาดมาตรฐาน (เช่น $240 \times 110$ px)
  - มี **Fallback mechanism:** หากความเชื่อมั่นของ Keypoints ต่ำกว่าเกณฑ์ ให้ลองหา Contour สี่เหลี่ยม (`approxPolyDP`) หรือใช้ Bounding Box ตรงๆ แทน
  - **หั่นภาพป้ายออกเป็น 2 แถบ (Horizontal Split):** แถบบน (0%–65% ของความสูง → ขนาดเช่น $160 \times 48$ px) สำหรับ **เลขทะเบียน** และแถบล่าง (62%–100% ของความสูง) สำหรับ **ชื่อจังหวัด**
  - **Quality Gate:** คำนวณความคมชัดด้วย Variance of Laplacian (กรองภาพเบลอทิ้งก่อนส่งเข้า OCR)

**Exit Criteria:** Plate Detection Recall ≥ 0.90 บน `plate_eval (dev)` และฟังก์ชัน `rectify.py` ผ่าน Unit Test การเรียงมุมป้ายทุกองศาการเอียง

#### Week 9 — ข้อมูล OCR ไทย, Synthetic Generator & Baseline OCR
**เป้าหมาย:** มีชุดข้อมูลสำหรับเทรนและวัดผลป้ายทะเบียนไทยครบทั้ง 2 บรรทัด พร้อมตัวเลข Baseline จากโมเดลสำเร็จรูป
- [ ] บันทึก **DEC-005:** สรุปชุดตัวอักษรบรรทัดบน (`0–9`, พยัญชนะไทย `ก–ฮ` ที่ใช้จริงบนป้ายทะเบียน) และสถาปัตยกรรมการอ่าน 2 บรรทัดแยกกัน
- [ ] เขียน `src/alpr/synth.py`: สร้างภาพป้ายทะเบียนไทยสังเคราะห์ (Synthetic Data) ด้วยฟอนต์ป้ายทะเบียนไทย พร้อมสุ่มทำ Augmentation (Perspective jitter, Motion blur, Gaussian noise, เงาพาด, ปรับความสว่าง)
- [ ] สร้างชุดวัดผลจริง `data/eval/plates.csv` จำนวน 300+ crops จากฉาก `gate_alpr` (ใช้ EasyOCR ช่วยอ่านร่างก่อนแล้วตรวจแก้ด้วยมือ 100% — **ห้าม commit ภาพจริงขึ้น Git**)
- [ ] เขียน `src/evaluation/ocr_eval.py`: คำนวณ Character Error Rate (CER ด้วย Edit Distance / Levenshtein) และ Exact Match Rate
- [ ] บันทึก **EXP-005:** วัดผล Baseline ด้วย **EasyOCR (ภาษาไทย)** และ **PaddleOCR** บน `plates.csv (dev)`

**Exit Criteria:** ได้ตัวเลข Baseline CER และ Exact Match ใน `EXP-005`, ชุดข้อมูล Synthetic + Real ถูกจัดการผ่าน DVC เรียบร้อย

#### Week 10 — เขียนโมเดล CRNN + CTC Loss/Decoder ด้วยตัวเอง
**เป้าหมาย:** เข้าใจสถาปัตยกรรม Sequence Recognition แบบไม่ต้องพึ่งการตัดทีละตัวอักษร (Segmentation-free OCR)
- [ ] `src/alpr/crnn.py`: เขียนโมเดล **CRNN** ด้วย PyTorch:
  - **CNN Backbone:** แปลงภาพแถบบนของป้าย $(B, 1, H, W)$ ให้ความสูงยุบเหลือ $1$ กลายเป็นลำดับคอลัมน์เชิงพื้นที่ $(B, C, 1, T)$
  - **Map-to-Sequence & BiLSTM:** แปลงเป็น $(T, B, C)$ ส่งเข้า Bidirectional LSTM 2 ชั้น แล้วตามด้วย Linear layer สู่จำนวนคลาส `len(charset) + 1 (blank)`
- [ ] `src/alpr/ctc.py`: เขียน `ctc_greedy_decode` (ยุบตัวอักษรซ้ำที่ติดกันก่อน แล้วค่อยลบ `blank` token ออก) และลองเขียน Prefix Beam Search แบบง่าย (เป็นทางเลือก)
- [ ] **Curriculum Training:** เทรน CRNN ด้วย `torch.nn.CTCLoss` บนข้อมูลสังเคราะห์ (`synth.py`) ก่อน แล้วจึง Fine-tune ด้วยข้อมูลป้ายจริงในชุด Train
- [ ] `src/alpr/province.py`: สร้างโมดูลอ่านบรรทัดจังหวัด (เลือกได้ระหว่างการเทรน Lightweight 77-Class CNN Classifier บนภาพแถบล่าง หรือใช้ Baseline OCR ร่วมกับ Levenshtein Distance จับคู่กับรายชื่อ 77 จังหวัดไทยที่มีการถ่วงน้ำหนักตามความถี่)

```python
class CRNN(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...  # (B, 1, H, W) -> (T, B, num_classes) log_probs
def ctc_greedy_decode(log_probs: torch.Tensor, charset: str, blank_idx: int = 0) -> list[str]: ...
def match_thai_province(raw_text_or_logits: str | np.ndarray) -> tuple[str, float]: ...
```
**Self-test:** ทำไม CTC ถึงต้องมี `blank` token? ถ้าไม่มี `blank` token เวลาเจอเลขทะเบียนที่มีเลขซ้ำติดกัน เช่น `1กข 9988` โมเดลจะมีปัญหาอย่างไรในการแยก `99` กับเลข `9` ตัวเดียวที่กินพื้นที่หลายคอลัมน์?
**Exit Criteria:** Unit test ของ `ctc_greedy_decode` ผ่านครบทุกกรณีขอบเขต, CRNN ที่เขียนเองได้ค่า CER บนบรรทัดเลขทะเบียนชนะหรือสูสีกับ Baseline ที่ดีที่สุดใน `EXP-005`

#### Week 11 — Track-level Voting & Thai Plate Format Validator
**เป้าหมาย:** ผสานผลลัพธ์จากหลายเฟรมของรถคันเดียวกัน เพื่อเปลี่ยนการอ่านที่ผิดพลาดในบางเฟรมให้กลายเป็นผลลัพธ์ระดับ Track ที่แม่นยำสูง
- [ ] `src/alpr/plate_format.py`: เขียน Regex ตรวจสอบรูปแบบป้ายทะเบียนรถยนต์ไทย (เช่น `[1-9]?[ก-ฮ]{2}\s?[1-9][0-9]{0,3}`) พร้อมกติกาแก้ตัวอักษรที่หน้าตาคล้ายกันตามบริบทตำแหน่ง (เช่น ตำแหน่งตัวอักษรนำหน้าถ้าอ่านได้เลข `0` หรือ `8` ที่คล้ายพยัญชนะ หรือตำแหน่งตัวเลขท้าย 4 ตัวถ้าอ่านได้พยัญชนะไทย ให้ปรับแก้หรือลดคะแนน)
- [ ] `src/alpr/vote.py`: รวมผลการอ่านป้ายจากหลายเฟรมของ `track_id` เดียวกัน โดยถ่วงน้ำหนักด้วย $\text{weight}_t = \text{ocr\_conf}_t \times \text{sharpness\_score}_t \times \text{format\_valid\_bonus}_t$ ทั้งในส่วนเลขทะเบียนและจังหวัด
- [ ] บันทึก **EXP-006:** เปรียบเทียบผลลัพธ์แบบ **Single-Frame (Best Sharpness Frame)** vs **Track-level Weighted Voting** ของทั้ง EasyOCR, PaddleOCR และ CRNN บนคลิป `gate_alpr`

**Exit Criteria:** ALPR Exact Match (ระดับ Track) ≥ 0.80 บน `dev`, วัดผลปิดเฟสบน `test` set, ติด tag `v0.3-alpr`

---

### เฟส 4: ระบบ Production, การรีดความเร็ว และการนำไปใช้งาน (Production Engineering)

#### Week 12 — Threaded Pipeline Engine + FastAPI + SQLite + RTSP Simulation
**เป้าหมาย:** ประกอบทุกโมดูลเข้าด้วยกันเป็นบริการหลังบ้านที่ทำงานแบบ Real-time โดยไม่บล็อกกันเอง
- [ ] `src/core/video.py`: เขียน `FrameReader` ที่อ่านเฟรมใน Thread แยก พร้อม `queue.Queue(maxsize=N)` แบบ **Drop-oldest** เมื่อ Consumer ประมวลผลไม่ทัน และมีระบบ Auto-reconnect เมื่อสาย RTSP หลุด
- [ ] ทดสอบจำลอง RTSP Stream ในเครื่องด้วย `mediamtx` + `ffmpeg -re -stream_loop -1 -i sample.mp4 -c copy -f rtsp rtsp://localhost:8554/traffic`
- [ ] `src/pipeline/engine.py` & `privacy.py`:
  - รัน `Detector → Tracker → Analytics` ในลูปหลัก
  - ส่ง Crop ของรถที่ `Confirmed` เข้า **Async ALPR Worker Queue** (ไม่ให้การทำ OCR มาหน่วง FPS ของลูปหลัก)
  - เพิ่มฟังก์ชัน `blur_plates()` สำหรับเบลอป้ายทะเบียนในเฟรมที่จะส่งออกเป็น MJPEG Stream หรือบันทึกวิดีโอเมื่อเปิดโหมด `privacy_mode=True`
- [ ] `src/serving/db.py` & `app.py`: สร้างตาราง SQLModel (`Job`, `CrossingEvent`, `StopEvent`, `PlateRead`) และสร้าง FastAPI Endpoints:
  - `POST /v1/jobs`, `GET /v1/jobs/{id}`, `GET /v1/events`, `GET /v1/plates?q=`, `GET /v1/stream/{job_id}` (MJPEG), `/health`, `/health/ready`

**Exit Criteria:** ยิง API เริ่มงานพร้อม RTSP จำลองหรือไฟล์ MP4 → มี Event บันทึกลง SQLite จริง → เปิดดู MJPEG Stream สดในเบราว์เซอร์ได้, มี Integration Test ผ่านครบ

#### Week 13 — Hardware Optimization: PyTorch FP16 → ONNX Runtime → TensorRT (พร้อม Guardrail บน Windows)
**เป้าหมาย:** รีดประสิทธิภาพบน RTX 2070 และเข้าใจการทำ Model Export & Profiling อย่างเป็นระบบ
- [ ] เขียนสคริปต์ Export โมเดล `YOLO11` และ `CRNN` เป็นไฟล์ `.onnx` (พร้อม Dynamic/Fixed batch & shape)
- [ ] **ไต่บันไดการทำ Optimization (พร้อม Timebox ป้องกันปัญหา DLL บน Windows):**
  1. `PyTorch FP32` (Baseline)
  2. `PyTorch FP16 (AMP)`
  3. `ONNX Runtime GPU (CUDAExecutionProvider FP16)`
  4. `TensorRT FP16 (.engine)` — **ตั้ง Timebox การติดตั้ง TensorRT C++/Python บน Windows ไว้ที่ 90 นาที** หากติดปัญหา CUDA/DLL ตีกันบน Windows ให้ใช้ `ONNX Runtime GPU (FP16)` หรือรัน TensorRT ผ่าน WSL2 Docker Container แทนทันที
- [ ] เขียน `scripts/benchmark_pipeline.py`: วัด FPS รวม, Latency `p50`/`p95` แยกตาม Stage (`Decode`, `Detect`, `Track+Analytics`, `ALPR`, `Draw/Encode`), และปริมาณการใช้ VRAM (MB)
- [ ] บันทึก **EXP-007:** ตารางเปรียบเทียบความเร็วและความแม่นยำ (ตรวจว่าหลังแปลงเป็น FP16 ค่า mAP และ CER เปลี่ยนแปลงไม่เกิน 1 point)

**Exit Criteria:** ได้ตาราง Benchmark ครบทุกขั้นบันไดใน `EXP-007` และทำความเร็ว Pipeline รวมได้ ≥ 25 FPS บน 1080p

#### Week 14 — Streamlit Dashboard + Docker (WSL2 16GB RAM Safe) + CI Regression Gate
**เป้าหมาย:** มีหน้าจอควบคุมและแสดงผลที่ใช้งานได้จริง พร้อมบรรจุลง Container และมีระบบตรวจจับความถดถอยอัตโนมัติใน CI
- [ ] `src/ui/app.py` (Streamlit):
  - เลือกสร้าง/ดูสถานะ Job และสลับโหมด `overview_cctv` / `gate_alpr`
  - แสดงภาพสด (MJPEG) พร้อมสวิตช์เปิด-ปิด **PDPA Privacy Blur**
  - กราฟจำนวนรถรายช่วงเวลาแยกตาม 5 คลาส, ตารางแจ้งเตือนรถจอดแช่, และระบบค้นหาป้ายทะเบียนย้อนหลังพร้อมภาพ Crop
- [ ] **การตั้งค่า WSL2 & Docker สำหรับเครื่อง RAM 16GB:**
  - ตั้งค่าไฟล์ `%USERPROFILE%\.wslconfig` จำกัด `memory=6GB` และ `processors=4` เพื่อป้องกันไม่ให้ `vmmemWSL` กินแรมเครื่องจน Windows ค้าง
  - สร้าง `Dockerfile.cpu` (ONNX Runtime), `Dockerfile.gpu` (สำหรับรันผ่าน WSL2 NVIDIA Container Toolkit), และ `docker-compose.yml` (`api`, `ui`, `mediamtx`)
- [ ] **CI Smoke & Regression Gate (`scripts/ci_eval_smoke.py`):** รันทดสอบอัตโนมัติบน GitHub Actions (CPU + ONNX บนคลิปสั้น/เฟรมตัวอย่าง 15 เฟรม) หากค่า IoU/Counting หรือ OCR ต่ำกว่าเกณฑ์ขั้นต่ำ ให้ PR ไม่ผ่านทันที

**Exit Criteria:** รันทั้งแบบ `uv run` บนเครื่องและ `docker compose up` แล้วใช้งาน Dashboard ได้ครบวงจร, CI Smoke Gate ทำงานจริงบน GitHub Actions

#### Week 15 — Observability, Documentation, Portfolio Polish & Retro (มี Buffer)
**เป้าหมาย:** ปิดโปรเจกต์อย่างมืออาชีพ มีข้อมูล Observability, รายงานสรุปผลการทดลองครบทุกเฟส และพร้อมโชว์เป็นผลงานระดับ Production
- [ ] เพิ่มการบันทึก Structured Telemetry ลง `runs/traces.jsonl` (บันทึกเวลาที่ใช้ในแต่ละเฟรม, ความลึกของ Queue, จำนวน Track) และนำกราฟ FPS / Queue Depth ขึ้นแสดงบนแท็บ System Health ของ Dashboard
- [ ] เขียน `README.md` ฉบับสมบูรณ์ (สถาปัตยกรรม, ตาราง Benchmark รายเฟสจาก `EXP-001` ถึง `EXP-007`, ตัวอย่างการใช้งาน, วิธีรัน Quickstart)
- [ ] เขียน `docs/post-mortem.md` สรุปสิ่งที่ตัดสินใจถูก สิ่งที่พลาด และสิ่งที่จะทำต่างออกไปถ้าเริ่มใหม่
- [ ] เรนเดอร์วิดีโอ Demo สั้นๆ (ที่เปิดโหมด **Blur ป้ายทะเบียนจริง** เรียบร้อยแล้ว)
- [ ] ตรวจ Checklist ความปลอดภัยและ PDPA ครั้งสุดท้ายก่อนเปิด Repo เป็น Public (ตรวจด้วย `gitleaks`, เช็กประวัติ Git ว่าไม่มีไฟล์ `.mp4` หรือภาพป้ายจริงหลุดไป) แล้วติดป้าย Tag `v1.0.0`

---

## 6. Cut List — ลำดับการตัดงานหากเวลาไม่พอ (ห้ามตัดคุณภาพของแกนหลัก)
หากสัปดาห์ใดงานล่าช้ากว่าแผนเกิน 1 สัปดาห์ ให้ตัดฟีเจอร์ตามลำดับนี้ (จากบนลงล่าง):
1. **CTC Prefix Beam Search** → ใช้แค่ `ctc_greedy_decode` ร่วมกับ Track-level Voting ก็เพียงพอ
2. **Dockerfile.gpu บน Windows WSL2** → ใช้ `Dockerfile.cpu` (ONNX Runtime) สำหรับงาน Container และรัน GPU แบบ Native ผ่าน `uv run` บน Windows
3. **TensorRT Native Engine (`.engine`)** → ใช้ `ONNX Runtime GPU (FP16)` แทน
4. **SAHI Tiling Experiment ใน Week 4** → โฟกัสเฉพาะการเทียบ `imgsz=640` vs `960` และการปรับ Augmentation
5. **โมเดลแยกคลาสจังหวัด 77 คลาสที่เทรนเอง** → ใช้ EasyOCR/PaddleOCR อ่านแถบล่างแล้วเข้าฟังก์ชัน Levenshtein Fuzzy Match 77 จังหวัดแทน (เก็บเวลาไว้ทำ CRNN บรรทัดเลขทะเบียนให้สมบูรณ์)
6. **Speed Estimation (Homography)** → เหลือเฉพาะ Line Counting + Zone Dwell Monitoring

*(หมายเหตุ: การเขียน IoU/NMS/mAP, Kalman/SORT/ByteTrack, และ CRNN+CTC บรรทัดเลขทะเบียน คือหัวใจของการเรียนรู้ในโปรเจกต์นี้ จะไม่ถูกตัดออก)*

---

## 7. ตารางจัดการความเสี่ยง (Risk Register)

| ความเสี่ยง | ผลกระทบ | วิธีรับมือที่ใส่ไว้ในแผนแล้ว |
|---|---|---|
| **การทำ Label ข้อมูลกินเวลาเกินงบ** | แผนทั้ง 16 สัปดาห์รวน | ใช้ **Model-Assisted Pre-labeling** (`yolo11x`, ByteTrack, EasyOCR) สร้าง Draft ก่อนเสมอ จำกัดเวลาแก้ Label ไม่เกิน 1.5–2 ชม./สัปดาห์ และเริ่ม `det_eval` v0 ที่ 120 เฟรม |
| **กล้องมุมสูงเห็นป้ายทะเบียนเล็กเกินไป** | ALPR อ่านไม่ออกเลย | แยกเป็น 2 โปรไฟล์ฉากชัดเจน (`overview_cctv` สำหรับ Count/Speed และ `gate_alpr` ระยะใกล้สำหรับ ALPR) |
| **ป้ายทะเบียนบนรถสีขาวหากรอบ Contour ไม่เจอ** | ดัดป้าย (Rectify) พัง | ใช้ `yolo11n-pose` ทำนายพิกัด 4 มุมป้ายโดยตรง พร้อมมี Contour/BBox เป็นตัวสำรอง |
| **CRNN อ่านป้ายไทย 2 บรรทัดพร้อมกันไม่ได้** | CER สูงมาก | หั่นภาพป้ายที่ดัดตรงแล้วเป็น 2 แถบ (บน: เลขทะเบียนเข้า CRNN, ล่าง: จังหวัดเข้า 77-Province Matcher) |
| **VRAM 8GB / RAM 16GB บน Windows เต็ม** | เทรนค้าง หรือ Docker พาเครื่องค้าง | ใช้ `yolo11n/s` + AMP เป็นหลัก (ถ้าใช้ `imgsz=960` ค่อยรันบน Kaggle ฟรี) และตั้ง `.wslconfig` จำกัด RAM ของ WSL2 ไว้ที่ `6GB` |
| **Data Leakage** | คะแนนประเมินสูงเกินจริง | แบ่ง `train` / `dev` / `test` ตาม **ฉากวิดีโอ (Scene-level split)** เท่านั้น และตรวจซ้ำด้วย Perceptual Hash |
| **ข้อมูลส่วนบุคคล (PDPA) & ลิขสิทธิ์** | ปัญหากฎหมาย | ห้าม commit วิดีโอหรือภาพป้ายจริงขึ้น Git (ใช้ DVC local) และบังคับใช้ `privacy_mode` เบลอป้ายใน Demo ทุกชิ้น |

---

## 8. มาตรฐานการทวนสอบ (Verification Plan)

1. **Automated Unit & Reference Parity Tests (`uv run pytest`):**
   - `geometry.py` & `metrics.py`: เทียบผล NMS กับ `torchvision.ops.nms` และเทียบ mAP กับ `pycocotools` (คลาดเคลื่อน ≤ 0.5 point)
   - `kalman.py` & `bytetrack.py`: ทดสอบการทำนายเส้นทางและการรักษา Track ID เมื่อวัตถุถูกบังชั่วคราว
   - `line_counter.py`, `zones.py`, `speed.py`: ทดสอบด้วยรูปทรงเรขาคณิตจำลองที่ทราบคำตอบแม่นยำ 100%
   - `ctc.py`, `plate_format.py`, `vote.py`: ทดสอบการยุบตัวอักษรซ้ำ, การลบ `blank` token, และการโหวตถ่วงน้ำหนัก
2. **Reproducibility & CI Gate:**
   - `dvc repro` ต้องสร้างชุดข้อมูลและประเมินผลซ้ำได้ตรงเดิม
   - `scripts/ci_eval_smoke.py` รันใน GitHub Actions ทุกครั้งที่เปิด PR
3. **Visual Inspection & Phase Gate:**
   - ดูวิดีโอผลลัพธ์จริงทุกสัปดาห์เพื่อจับบั๊กที่ตัวเลขมองไม่เห็น (เช่น กล่องกระพริบ, ID สลับตอนรถสวนกัน, นับเบิ้ลตรงเส้น)
   - เปิดวัดผลบน `test` set เพียง **1 ครั้งตอนจบแต่ละเฟส** (`Week 4`, `Week 7`, `Week 11`, `Week 14`) พร้อมบันทึก `EXP-XXX` และติด Git Tag
