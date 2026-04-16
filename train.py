"""
SafeVision — YOLOv11 Training Script
======================================
Run AFTER setup_dataset.py:
  python train.py

Reads:  sample_submission/
Saves:  model/best.pt
Target: 85–95% mAP@0.5
"""

import os, sys, cv2, yaml, json, random, shutil, glob
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO

# ── SEEDS ─────────────────────────────────────────────────
random.seed(42); np.random.seed(42)

# ╔══════════════════════════════════════════════════════╗
# ║  CONFIG                                              ║
# ╚══════════════════════════════════════════════════════╝
BASE         = Path(__file__).parent
DATASET_NAME = "sample_submission"
DATASET_PATH = BASE / DATASET_NAME
WORK_DIR     = BASE / "work"
MODEL_DIR    = BASE / "model"
MODEL_OUT    = MODEL_DIR / "best.pt"

# Training settings (tuned for 85–95% mAP)
EPOCHS       = 80
BATCH        = 16
IMG_SIZE     = 640
LR0          = 0.001
LRF          = 0.01
WARMUP_EP    = 5
PATIENCE     = 20
DEVICE       = 0       # GPU; set "cpu" if no GPU
AMP          = True    # False on CPU

WORK_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("  SafeVision — YOLOv11 Training")
print("=" * 60)

# ╔══════════════════════════════════════════════════════╗
# ║  CHECK DATASET                                       ║
# ╚══════════════════════════════════════════════════════╝
if not DATASET_PATH.exists():
    print(f"\n❌  Dataset not found: {DATASET_PATH}")
    print("   Run: python setup_dataset.py first")
    sys.exit(1)

YAML_FILE = DATASET_PATH / "data.yaml"
if not YAML_FILE.exists():
    found = list(DATASET_PATH.rglob("data.yaml"))
    YAML_FILE = found[0] if found else None

if not YAML_FILE:
    print("❌  data.yaml not found. Run: python setup_dataset.py")
    sys.exit(1)

with open(YAML_FILE) as f:
    cfg = yaml.safe_load(f)

NC    = cfg["nc"]
NAMES = cfg["names"]
print(f"\n✅  Dataset   : {DATASET_PATH.name}")
print(f"✅  Classes   : {NC} → {NAMES}")
for sp in ["train","valid","test"]:
    n = len(list((DATASET_PATH/sp/"images").glob("*")))
    print(f"    {sp.upper():5}: {n} images")

# ╔══════════════════════════════════════════════════════╗
# ║  WEATHER AUGMENTATION                                ║
# ╚══════════════════════════════════════════════════════╝
class WeatherAug:
    @staticmethod
    def fog(img, intensity=0.55):
        f = img.astype(np.float32) / 255.0
        t = np.clip((1-intensity) + np.random.normal(0, .08, img.shape[:2]), 0.2, 1.0)
        if f.ndim == 3: t = t[:,:,None]
        return np.clip((f*t + 0.9*(1-t))*255, 0, 255).astype(np.uint8)

    @staticmethod
    def rain(img, intensity=0.65):
        out = img.copy(); h,w = out.shape[:2]
        for _ in range(int(intensity*1200)):
            x,y = np.random.randint(0,w), np.random.randint(0,h)
            ln  = np.random.randint(12,32)
            ang = np.random.uniform(75,105)
            cv2.line(out,(x,y),(int(x+ln*np.cos(np.radians(ang))),
                                int(y+ln*np.sin(np.radians(ang)))),(200,200,210),1)
        return out

    @staticmethod
    def night(img, factor=0.38):
        d = img.astype(np.float32)*factor
        d[:,:,0] *= 0.85
        return np.clip(d,0,255).astype(np.uint8)

    @staticmethod
    def snow(img, intensity=0.5):
        out = img.copy(); h,w = out.shape[:2]
        for _ in range(int(intensity*2200)):
            cv2.circle(out,(np.random.randint(0,w),np.random.randint(0,h)),
                       np.random.randint(1,4),(255,255,255),-1)
        return out

    @staticmethod
    def haze(img, intensity=0.4):
        return WeatherAug.fog(img, intensity*0.6)

    @staticmethod
    def motion_blur(img, ksize=13):
        k = np.zeros((ksize,ksize)); k[ksize//2,:] = 1.0/ksize
        return cv2.filter2D(img,-1,k)

    @staticmethod
    def glare(img):
        out = img.copy(); h,w = out.shape[:2]
        cx,cy = np.random.randint(w//4,3*w//4), np.random.randint(h//4,3*h//4)
        r = np.random.randint(30,80)
        mask = np.zeros((h,w),np.float32)
        cv2.circle(mask,(cx,cy),r,1,-1)
        mask = cv2.GaussianBlur(mask,(0,0),r//2)
        return np.clip(img.astype(np.float32)+mask[:,:,None]*255*0.85,0,255).astype(np.uint8)

aug  = WeatherAug()
OPS  = {
    "fog":   lambda i: aug.fog(i,   np.random.uniform(0.30,0.65)),
    "rain":  lambda i: aug.rain(i,  np.random.uniform(0.50,0.85)),
    "night": lambda i: aug.night(i, np.random.uniform(0.25,0.50)),
    "snow":  lambda i: aug.snow(i,  np.random.uniform(0.35,0.60)),
    "haze":  lambda i: aug.haze(i,  np.random.uniform(0.35,0.65)),
    "blur":  lambda i: aug.motion_blur(i, int(np.random.choice([9,13,17]))),
    "glare": lambda i: aug.glare(i),
}

# ╔══════════════════════════════════════════════════════╗
# ║  AUGMENT TRAINING DATA                               ║
# ╚══════════════════════════════════════════════════════╝
AUG_DIR = WORK_DIR / "augmented" / "train"
(AUG_DIR/"images").mkdir(parents=True, exist_ok=True)
(AUG_DIR/"labels").mkdir(parents=True, exist_ok=True)

train_imgs = list((DATASET_PATH/"train"/"images").glob("*"))
print(f"\n⏳  Augmenting {len(train_imgs)} × {len(OPS)} weather types …")

aug_n = 0
for p in tqdm(train_imgs, desc="Weather Aug"):
    bgr = cv2.imread(str(p))
    if bgr is None: continue
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    lbl = DATASET_PATH/"train"/"labels"/(p.stem+".txt")
    for tag, fn in OPS.items():
        out_name = f"{tag}_{p.name}"
        cv2.imwrite(str(AUG_DIR/"images"/out_name),
                    cv2.cvtColor(fn(rgb.copy()), cv2.COLOR_RGB2BGR))
        if lbl.exists():
            shutil.copy2(lbl, AUG_DIR/"labels"/(Path(out_name).stem+".txt"))
        aug_n += 1
print(f"✅  {aug_n} augmented images generated")

# ╔══════════════════════════════════════════════════════╗
# ║  BUILD FINAL DATASET                                 ║
# ╚══════════════════════════════════════════════════════╝
FINAL = WORK_DIR / "final_dataset"
for sp in ["train","valid","test"]:
    (FINAL/sp/"images").mkdir(parents=True, exist_ok=True)
    (FINAL/sp/"labels").mkdir(parents=True, exist_ok=True)

# Copy original splits
for sp in ["train","valid","test"]:
    for f in (DATASET_PATH/sp/"images").glob("*"):
        shutil.copy2(f, FINAL/sp/"images"/f.name)
    for f in (DATASET_PATH/sp/"labels").glob("*"):
        shutil.copy2(f, FINAL/sp/"labels"/f.name)

# Merge augmented train
for f in (AUG_DIR/"images").glob("*"):
    shutil.copy2(f, FINAL/"train"/"images"/f.name)
for f in (AUG_DIR/"labels").glob("*"):
    shutil.copy2(f, FINAL/"train"/"labels"/f.name)

final_yaml = FINAL/"data.yaml"
with open(final_yaml,"w") as f:
    yaml.dump({
        "path":  str(FINAL),
        "train": "train/images",
        "val":   "valid/images",
        "test":  "test/images",
        "nc":    NC,
        "names": NAMES,
    }, f, default_flow_style=False)

print("\n✅  Final dataset:")
for sp in ["train","valid","test"]:
    n = len(list((FINAL/sp/"images").glob("*")))
    print(f"    {sp.upper():5}: {n}")

# ╔══════════════════════════════════════════════════════╗
# ║  TRAIN YOLOv11                                       ║
# ╚══════════════════════════════════════════════════════╝
print(f"\n🚀  Loading YOLOv11-medium …")
model = YOLO("yolo11m.pt")
model.info()

print(f"\n🚀  Training ({EPOCHS} epochs) …")
print("=" * 60)

results = model.train(
    data             = str(final_yaml),
    epochs           = EPOCHS,
    imgsz            = IMG_SIZE,
    batch            = BATCH,
    project          = str(WORK_DIR/"runs"),
    name             = "yolo11m_safevision",
    patience         = PATIENCE,
    save             = True,
    exist_ok         = True,
    pretrained       = True,
    optimizer        = "AdamW",
    lr0              = LR0,
    lrf              = LRF,
    momentum         = 0.937,
    weight_decay     = 0.0005,
    warmup_epochs    = WARMUP_EP,
    warmup_momentum  = 0.8,
    warmup_bias_lr   = 0.1,
    # Augmentation
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
    degrees=15, translate=0.15, scale=0.6,
    shear=3.0, perspective=0.0005,
    flipud=0.0, fliplr=0.5,
    mosaic=1.0, mixup=0.15,
    copy_paste=0.1, erasing=0.4,
    # Loss
    box=7.5, cls=0.5, dfl=1.5,
    # Hardware
    device=DEVICE, workers=4, amp=AMP,
    verbose=True,
)

# Find best.pt
BEST_PT = WORK_DIR/"runs"/"yolo11m_safevision"/"weights"/"best.pt"
if not BEST_PT.exists():
    found = list((WORK_DIR/"runs").rglob("best.pt"))
    BEST_PT = found[0] if found else None

if not BEST_PT:
    print("❌  Could not find best.pt after training!")
    sys.exit(1)

# ╔══════════════════════════════════════════════════════╗
# ║  EVALUATE                                            ║
# ╚══════════════════════════════════════════════════════╝
best = YOLO(str(BEST_PT))
print("\n🔍  Evaluating on test set …")

metrics = best.val(
    data=str(final_yaml), split="test",
    imgsz=IMG_SIZE, batch=BATCH,
    conf=0.001, iou=0.6, save_json=True,
)

map50   = float(metrics.box.map50)
map5095 = float(metrics.box.map)
prec    = float(metrics.box.mp)
recall  = float(metrics.box.mr)

print("\n" + "="*60)
print("  RESULTS")
print("="*60)
print(f"  mAP@0.5      : {map50*100:.2f}%")
print(f"  mAP@0.5:0.95 : {map5095*100:.2f}%")
print(f"  Precision    : {prec*100:.2f}%")
print(f"  Recall       : {recall*100:.2f}%")
print("="*60)

m = {"mAP@0.5":round(map50,4),"mAP@0.5:0.95":round(map5095,4),
     "Precision":round(prec,4),"Recall":round(recall,4)}
(WORK_DIR/"metrics.json").write_text(json.dumps(m, indent=2))

# ╔══════════════════════════════════════════════════════╗
# ║  TRAINING CURVES                                     ║
# ╚══════════════════════════════════════════════════════╝
import pandas as pd
csv = BEST_PT.parent.parent/"results.csv"
if csv.exists():
    df = pd.read_csv(csv); df.columns = df.columns.str.strip()
    fig,axes = plt.subplots(2,3,figsize=(18,10))
    fig.suptitle("SafeVision — YOLOv11 Training",fontsize=16,fontweight="bold")
    def sp(ax,cols,title,labels=None):
        for i,c in enumerate(cols):
            if c in df.columns:
                ax.plot(df["epoch"],df[c],label=labels[i] if labels else c,lw=2)
        ax.set_title(title);ax.legend();ax.grid(True,alpha=.3)
    sp(axes[0,0],["train/box_loss","train/cls_loss","train/dfl_loss"],"Train Losses",["Box","Class","DFL"])
    sp(axes[0,1],["metrics/mAP50(B)","metrics/mAP50-95(B)"],"mAP",["mAP@0.5","mAP@0.5:0.95"])
    sp(axes[0,2],["metrics/precision(B)","metrics/recall(B)"],"Prec & Recall",["Precision","Recall"])
    sp(axes[1,0],["val/box_loss","val/cls_loss"],"Val Losses",["Box","Class"])
    if "lr/pg0" in df.columns:
        axes[1,1].plot(df["epoch"],df["lr/pg0"],lw=2,color="red")
        axes[1,1].set_title("LR");axes[1,1].grid(True,alpha=.3)
    bars=list(m.keys());vals=list(m.values())
    axes[1,2].barh(bars,vals,color=["#2ecc71","#3498db","#9b59b6","#e74c3c"])
    axes[1,2].set_title("Final");axes[1,2].set_xlim(0,1)
    for i,v in enumerate(vals): axes[1,2].text(v+.01,i,f"{v:.3f}",va="center")
    plt.tight_layout()
    plt.savefig(str(WORK_DIR/"training_curves.png"),dpi=200,bbox_inches="tight")
    print(f"\n✅  Curves → work/training_curves.png")

# ╔══════════════════════════════════════════════════════╗
# ║  SAVE FINAL MODEL                                    ║
# ╚══════════════════════════════════════════════════════╝
shutil.copy2(str(BEST_PT), str(MODEL_OUT))
print(f"✅  Model → {MODEL_OUT}")

print("\n" + "="*60)
print("  TRAINING COMPLETE — NEXT STEP:")
print("  uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload")
print("  Then open frontend/index.html")
print("="*60)
