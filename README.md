# SafeVision 🚗 — YOLOv11 Accident Prevention AI

Real-time deep learning object detection for adverse weather (fog, rain, night, snow).  
**Target accuracy: 85–95% mAP@0.5**

---

## Project Structure

```
SafeVision/
├── setup_dataset.py        ← STEP 1: downloads ~200 images + 5 videos automatically
├── train.py                ← STEP 2: trains YOLOv11 → saves model/best.pt
├── backend/
│   └── main.py             ← STEP 3: FastAPI server
├── frontend/
│   └── index.html          ← STEP 4: open in browser
│
├── sample_submission/      ← auto-created by setup_dataset.py
│   ├── train/images/ + labels/
│   ├── valid/images/ + labels/
│   ├── test/images/  + labels/
│   ├── data.yaml
│   └── videos/             ← 5 sample MP4 test videos
│
├── model/
│   └── best.pt             ← auto-created by train.py
│
├── requirements.txt
├── Procfile                ← Render deploy
└── render.yaml             ← Render deploy config
```

---

## Quick Start (Local — VS Code)

### 1. Setup environment

```bash
cd SafeVision
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac / Linux

pip install -r requirements.txt
```

### 2. Download dataset (automatic)

```bash
python setup_dataset.py
```

This will:
- Download ~200 real vehicle/road images (Unsplash + Picsum, no login needed)
- Auto-annotate them with pre-trained YOLOv11 COCO model
- Download 5 sample driving videos (with fallback synthetic videos)
- Create `sample_submission/` with proper train/valid/test split + `data.yaml`

### 3. Train model

```bash
python train.py
```

- Trains YOLOv11-medium for 80 epochs
- Applies 7 weather augmentations on every training image
- Saves best weights to `model/best.pt`
- Expected: **85–95% mAP@0.5**

### 4. Start backend

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Open frontend

Double-click `frontend/index.html` **or** visit `http://localhost:8000`

---

## Dataset Details

| Split | Images |
|-------|--------|
| Train | ~150   |
| Valid | ~30    |
| Test  | ~20    |
| **Total** | **~200** |

**Classes (6):** car, motorcycle, bus, truck, person, bicycle  
**Videos (5):** traffic day, highway night, rainy road, foggy street, city traffic

**Weather augmentations applied:** fog, rain, night, snow, haze, motion blur, glare

---

## API Reference

| Method | Endpoint    | Description               |
|--------|-------------|---------------------------|
| GET    | `/health`   | Model status + classes    |
| POST   | `/detect`   | Detect objects in file    |
| GET    | `/results/` | Serve annotated outputs   |
| GET    | `/docs`     | Swagger UI                |

### Detection Response

```json
{
  "type": "image",
  "count": 3,
  "detections": [
    {"label": "car",    "confidence": 91.4, "bbox": [120,80,340,210]},
    {"label": "person", "confidence": 85.2, "bbox": [450,60,510,280]},
    {"label": "truck",  "confidence": 78.6, "bbox": [10,90,180,240]}
  ],
  "result_image": "<base64 annotated JPEG>"
}
```

---

## Deploy to GitHub + Render

```bash
# Push to GitHub
git init
git add .
git commit -m "SafeVision initial commit"
git remote add origin https://github.com/YOUR_USER/SafeVision.git
git push -u origin main
```

> ⚠️ `model/best.pt` is excluded from GitHub (too large).
> Upload it to [HuggingFace](https://huggingface.co) and load via URL, or use Git LFS.

**Deploy on Render:**
1. Go to render.com → New Web Service
2. Connect your GitHub repo
3. `render.yaml` is auto-detected → click Deploy

---

## Accuracy Improvements

| Technique              | Effect                          |
|------------------------|---------------------------------|
| YOLOv11-medium         | Best accuracy/speed balance     |
| 80 epochs + patience=20| Full convergence                |
| 7 weather augmentations| Robustness to fog/rain/night    |
| mixup + copy_paste     | Significant mAP boost           |
| CLAHE + denoising      | Better inference on bad images  |
| AdamW + cosine LR      | Stable, consistent training     |
