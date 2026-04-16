"""
SafeVision — FastAPI Backend
Run: uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
"""

import os, uuid, base64, logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn

# ── LOGGING ───────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("safevision")

# ── PATHS ─────────────────────────────────────────────────
BASE_DIR     = Path(__file__).parent.parent
MODEL_PATH   = BASE_DIR / "model" / "best.pt"
FRONTEND_DIR = BASE_DIR / "frontend"
UPLOAD_DIR   = BASE_DIR / "backend" / "uploads"
RESULT_DIR   = BASE_DIR / "backend" / "results"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# ── DETECTION SETTINGS (configurable via env vars) ────────
CONF       = float(os.getenv("CONF_THRESH", "0.30"))
IOU        = float(os.getenv("IOU_THRESH",  "0.45"))
IMG_SIZE   = int(os.getenv("IMG_SIZE",      "640"))
MAX_FRAMES = int(os.getenv("MAX_FRAMES",    "300"))

ALLOWED_IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_VID = {".mp4", ".avi", ".mov", ".mkv"}

# ── FASTAPI ───────────────────────────────────────────────
app = FastAPI(
    title       = "SafeVision API",
    description = "YOLOv11 real-time object detection for accident prevention",
    version     = "3.0.0",
    docs_url    = "/docs",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/results",  StaticFiles(directory=str(RESULT_DIR)),  name="results")
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

# ── LOAD MODEL ────────────────────────────────────────────
if not MODEL_PATH.exists():
    log.error(f"Model not found: {MODEL_PATH}")
    log.error("Run:  python train.py   first!")
    raise SystemExit(1)

log.info(f"Loading YOLOv11 from {MODEL_PATH} …")
model       = YOLO(str(MODEL_PATH))
CLASS_NAMES = list(model.names.values())
log.info(f"Ready — {len(CLASS_NAMES)} classes: {CLASS_NAMES}")


# ── IMAGE ENHANCEMENT ─────────────────────────────────────
def enhance(frame: np.ndarray) -> np.ndarray:
    """CLAHE + fast denoising — boosts accuracy on foggy/rainy inputs."""
    lab  = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l    = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8)).apply(l)
    out  = cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2BGR)
    out  = cv2.fastNlMeansDenoisingColored(out, None, 5, 5, 7, 21)
    return out


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def infer(frame: np.ndarray):
    return model(enhance(frame), conf=CONF, iou=IOU,
                 imgsz=IMG_SIZE, verbose=False)[0]


def parse_boxes(res) -> list[dict]:
    return [
        {
            "label":      model.names[int(b.cls[0])],
            "confidence": round(float(b.conf[0]) * 100, 1),
            "bbox":       [round(float(v), 1) for v in b.xyxy[0].tolist()],
            "frames":     None,
        }
        for b in res.boxes
    ]


# ── ROUTES ────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def root():
    idx = FRONTEND_DIR / "index.html"
    if idx.exists():
        return HTMLResponse(idx.read_text())
    return HTMLResponse("<h2>SafeVision API — visit /docs</h2>")


@app.get("/health")
def health():
    return {
        "status":  "ok",
        "model":   MODEL_PATH.name,
        "classes": CLASS_NAMES,
        "conf":    CONF,
        "iou":     IOU,
    }


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_IMG | ALLOWED_VID:
        raise HTTPException(400, f"Unsupported type '{suffix}'. "
                                 f"Allowed: {sorted(ALLOWED_IMG | ALLOWED_VID)}")

    uid = uuid.uuid4().hex[:10]
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Empty file.")

    inp = UPLOAD_DIR / f"{uid}{suffix}"
    inp.write_bytes(raw)
    log.info(f"[{uid}] {file.filename}  ({len(raw)//1024} KB)")

    # ── IMAGE ─────────────────────────────────────────────
    if suffix in ALLOWED_IMG:
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(422, "Cannot decode image.")

        res  = infer(frame)
        dets = parse_boxes(res)
        ann  = res.plot()
        out  = RESULT_DIR / f"{uid}_result.jpg"
        cv2.imwrite(str(out), ann)
        log.info(f"[{uid}] {len(dets)} detections")

        return JSONResponse({
            "type":         "image",
            "count":        len(dets),
            "detections":   dets,
            "result_image": b64(out),
            "result_video": None,
        })

    # ── VIDEO ─────────────────────────────────────────────
    cap = cv2.VideoCapture(str(inp))
    if not cap.isOpened():
        raise HTTPException(422, "Cannot open video.")

    fps  = cap.get(cv2.CAP_PROP_FPS) or 25
    w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    outp = RESULT_DIR / f"{uid}_result.mp4"
    wr   = cv2.VideoWriter(str(outp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w,h))

    tally: dict[str,int] = {}
    n = 0
    preview: Optional[np.ndarray] = None

    while cap.isOpened() and n < MAX_FRAMES:
        ok, frame = cap.read()
        if not ok: break
        res = infer(frame)
        ann = res.plot()
        wr.write(ann)
        if n == 0: preview = ann
        for b in res.boxes:
            lb = model.names[int(b.cls[0])]
            tally[lb] = tally.get(lb, 0) + 1
        n += 1

    cap.release(); wr.release()
    log.info(f"[{uid}] Video: {n} frames | {len(tally)} classes")

    pb64: Optional[str] = None
    if preview is not None:
        pp = RESULT_DIR / f"{uid}_preview.jpg"
        cv2.imwrite(str(pp), preview)
        pb64 = b64(pp)

    dets = [{"label":k,"confidence":None,"bbox":None,"frames":v}
            for k,v in sorted(tally.items(), key=lambda x:-x[1])]

    return JSONResponse({
        "type":         "video",
        "count":        len(dets),
        "detections":   dets,
        "result_image": pb64,
        "result_video": f"/results/{outp.name}",
    })


if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("backend.main:app", host="0.0.0.0",
                port=port, reload=True, log_level="info")
