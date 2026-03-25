# Smart Safety Compliance System
### Final Year Project — Face Mask Detection + Recognition + Analytics

---

## What This Project Does

A real-time AI-powered safety compliance system that:
- **Detects faces** using MTCNN (multi-scale, robust)
- **Classifies masks** into 3 classes: `Proper Mask`, `Improper Mask`, `No Mask`
- **Identifies people** using FaceNet512 embeddings (works even with masks on)
- **Logs every event** to a SQLite database with timestamps and snapshots
- **Sends alerts** when violations exceed a threshold
- **Streams a live dashboard** at `http://localhost:5000` with charts and analytics

---

## Project Structure

```
smart_safety_system/
├── config.py               ← All settings in one place
├── train_mask_model.py     ← Phase 1 + Phase 2 MobileNetV3 training
├── prepare_dataset.py      ← Download + split dataset helper
├── face_recognizer.py      ← FaceNet512 embedding DB
├── detector.py             ← MTCNN + CNN + FaceRecognizer pipeline
├── database.py             ← SQLite event logger + analytics queries
├── alert_system.py         ← Email alerts + violation counter
├── app.py                  ← Flask + SocketIO web server
├── run_standalone.py       ← OpenCV window mode (no browser needed)
├── requirements.txt
├── models/                 ← Saved .h5 model + face embeddings
├── data/
│   ├── train/
│   │   ├── proper_mask/
│   │   ├── improper_mask/
│   │   └── no_mask/
│   ├── val/
│   └── test/
├── templates/
│   └── dashboard.html      ← Full analytics dashboard
├── logs/                   ← Training curves, confusion matrix
└── database/               ← events.db
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare dataset
```bash
# See download instructions:
python prepare_dataset.py

# After downloading + renaming folders, split it:
python prepare_dataset.py --source raw_data/ --split
```

### 3. Train the model
```bash
python train_mask_model.py
# Saves best model to models/mask_classifier.h5
# Logs plots to logs/training_curves.png + logs/confusion_matrix.png
```

### 4. Register faces (optional)
```bash
# Place face images in:
#   faces/Alice/01.jpg
#   faces/Alice/02.jpg
#   faces/Bob/01.jpg

python face_recognizer.py faces/
```

### 5a. Run web dashboard
```bash
python app.py
# Open http://localhost:5000
```

### 5b. Run standalone (OpenCV window)
```bash
python run_standalone.py
# Q = quit, S = snapshot, R = register face
```

---

## Model Architecture

```
Input (224×224×3)
    ↓
MobileNetV3Large (ImageNet pretrained, frozen in Phase 1)
    ↓
GlobalAveragePooling2D
    ↓
BatchNormalization → Dense(256, ReLU) → Dropout(0.4)
    ↓
Dense(128, ReLU) → Dropout(0.3)
    ↓
Dense(3, Softmax)  →  [no_mask | improper_mask | proper_mask]
```

**Phase 1** (10 epochs): Train top layers only — LR = 1e-4  
**Phase 2** (20 epochs): Unfreeze from layer 100 — LR = 1e-5

---

## API Reference

| Method | Endpoint              | Description                      |
|--------|-----------------------|----------------------------------|
| GET    | `/video_feed`         | MJPEG live stream                |
| GET    | `/api/stats`          | Live 5-min compliance summary    |
| GET    | `/api/events`         | Last 50 detection events         |
| GET    | `/api/hourly`         | Hourly compliance chart data     |
| GET    | `/api/persons`        | Per-person violation counts      |
| POST   | `/api/register_face`  | Register new face (form: name, image) |
| GET    | `/api/snapshot/<id>`  | Base64 snapshot for event        |

---

## Configuration (`config.py`)

| Key | Default | Description |
|-----|---------|-------------|
| `CLASSES` | 3-class | no_mask, improper_mask, proper_mask |
| `IMG_SIZE` | 224×224 | CNN input size |
| `FINE_TUNE_AT` | 100 | MobileNetV3 unfreeze point |
| `FACE_RECOGNITION_THRESHOLD` | 0.55 | Cosine distance cutoff |
| `VIOLATION_THRESHOLD` | 3 | Violations before email alert |
| `CONFIDENCE_THRESHOLD` | 0.70 | Min confidence to annotate |
| `CAMERA_INDEX` | 0 | Webcam index (0 = default) |

---

## Research Angles (for paper/report)

1. **Masked face recognition** — compare FaceNet vs ArcFace accuracy with masks
2. **Class imbalance handling** — demonstrate effect of class weights + augmentation
3. **Transfer learning depth** — ablation: which fine-tune layer gives best accuracy?
4. **Real-time performance** — FPS vs accuracy tradeoff (MobileNetV3 vs ResNet50)
5. **Multi-angle robustness** — test accuracy at different face angles / lighting

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Face detection | MTCNN |
| Mask classification | MobileNetV3Large + TensorFlow/Keras |
| Face recognition | DeepFace (FaceNet512) |
| Backend | Flask + Flask-SocketIO |
| Database | SQLite |
| Frontend | HTML5 + Chart.js + Socket.IO |
| Video | OpenCV |

---

## Expected Results

With the recommended Kaggle dataset (~12,000 images):
- **Phase 1 val accuracy**: ~91–93%
- **Phase 2 val accuracy**: ~95–97%
- **Inference speed**: ~25–30 FPS on CPU, ~60+ FPS on GPU

---

*Built for Final Year Project — Computer Science / AI Engineering*
