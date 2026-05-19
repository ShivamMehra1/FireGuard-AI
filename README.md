# FireGuard AI — Real-Time Fire & Smoke Detection

**Repository:** [github.com/ShivamMehra1/FireGuard-AI](https://github.com/ShivamMehra1/FireGuard-AI)

**FireGuard AI** (v2.4.0_NEXUS) is a Windows-oriented Python application that detects fire and smoke from a live webcam. It combines **YOLOv8** (Ultralytics) as the primary detector with an **HSV color-based fallback** when no trained weights are available. Detections drive **audio alarms**, optional **Arduino buzzer** control, **snapshots**, **JSON event logs**, and a **real-time cyberpunk-style web dashboard** (Flask + Flask-SocketIO).

---

## Features

| Area | What you get |
|------|----------------|
| **Detection** | YOLOv8 (`fire` / `smoke`) + temporal-filtered HSV fallback with multi-factor scoring |
| **Video** | MJPEG stream with on-frame overlays (boxes, confidence, status bar) |
| **Dashboard** | HUD-style UI: live feed, stats, sensitivity/cooldown/camera controls, WebSocket updates |
| **Alerts** | Windows beep alarm, cooldown-aware logging, optional serial hardware |
| **Hardware** | Arduino sketch: `1` / `0` over newline-delimited serial → buzzer on pin 13 |
| **Ops** | Optional auto-install of missing Python packages on startup; camera diagnostics utility |

---

## Requirements

- **OS:** Windows (primary path; OpenCV backends tuned for DirectShow / MSMF)
- **Python:** 3.8+
- **Webcam**
- **Optional:** NVIDIA GPU with CUDA for faster YOLO inference; **Arduino** + USB for external buzzer

---

## Quick start

### 1. Clone and enter the project

```bash
git clone https://github.com/ShivamMehra1/FireGuard-AI.git
cd FireGuard-AI
```

**Pushing this folder to GitHub** (if you already have the code locally and the remote repo is empty):

```bash
git init
git remote add origin https://github.com/ShivamMehra1/FireGuard-AI.git
git add .
git commit -m "Initial commit: FireGuard AI fire and smoke detection"
git branch -M main
git push -u origin main
```

### 2. Virtual environment and dependencies

**Windows (recommended):** run `install.bat` from the project root (creates `venv`, installs packages, verifies imports).

**Manual:**

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Trained model (YOLO mode)

The app looks for weights at `models/best.pt` (see `config.py`). After training (below), ensure `best.pt` exists there, or copy your compatible YOLOv8 `.pt` file to that path. If the file is missing, the system uses **color-based detection** automatically.

### 4. Run the app

```bash
python app.py
```

On startup you may get a **COM port dialog** for Arduino; cancel or pick a port if you use hardware.

Open the dashboard in a browser:

**http://localhost:5001**

*(Port is set in `config.py` as `FLASK_PORT`.)*

---

## Train or refresh the YOLO model

Synthetic data + training (defaults are set in the script; adjust flags as needed):

```bash
python train_model.py
```

Examples:

```bash
python train_model.py --epochs 50 --batch 16
python train_model.py --api-key YOUR_ROBOFLOW_KEY --epochs 50
```

Training is expected to copy the best weights into `models/` for inference.

---

## Camera check

```bash
python test_cam.py
```

---

## Project layout

```
├── app.py                 # Flask + SocketIO app, detection loop, APIs
├── config.py              # Paths, thresholds, camera, Flask, Arduino
├── train_model.py         # Dataset generation / training pipeline
├── test_cam.py            # Quick camera test
├── install.bat            # Windows setup helper
├── requirements.txt
├── detection/             # Camera, orchestrator, YOLO, color fallback
├── alerts/                # Alert manager, Arduino serial
├── arduino_alarm/         # Firmware (.ino)
├── templates/             # dashboard.html
├── static/                # css/, js/, sounds/
├── models/                # Place best.pt here for YOLO mode
├── logs/                  # detections.json, snapshots/ (runtime)
└── datasets/              # YOLO dataset layout for training
```

---

## API overview

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/` | GET | Dashboard |
| `/video_feed` | GET | MJPEG stream |
| `/api/status` | GET | JSON status |
| `/api/detections` | GET | Detection history |
| `/api/settings` | POST | Confidence, cooldown, camera, sound |
| `/api/test_alarm` | POST | Test alarm / buzzer |
| `/api/hardware_status` | GET | Arduino status |
| `/api/cameras` | GET | List cameras |
| `/api/reload_model` | POST | Hot-reload YOLO weights |

Socket.IO events include `status_update` and `fire_detected` (see `static/js/dashboard.js`).

---

## Arduino (optional)

1. Flash `arduino_alarm/arduino_alarm.ino` to your board.
2. Wire buzzer per sketch (e.g. pin 13).
3. Match baud rate in `config.py` (`ARDUINO_BAUDRATE`, default `9600`).
4. Protocol: host sends `1\n` (alarm on) and `0\n` (alarm off); firmware may respond with `ARDUINO_READY` and `ACK:*` lines.

---

## Security & GitHub notes

- `config.py` contains a default `SECRET_KEY`. **Change it** before any production or internet-exposed deployment.
- Do **not** commit secrets, API keys, or personal snapshots/logs if you do not intend to share them.
- **Large files:** This repo’s `.gitignore` excludes `venv/`, runtime logs, and common weight files (`models/*.pt`, `yolov8n.pt`) plus `runs/` and `datasets/`. Use [Git LFS](https://git-lfs.com/) or attach weights in a **Release** if you want to distribute them without bloating history.

---

## Tech stack

Python **Flask**, **Flask-SocketIO**, **OpenCV**, **Ultralytics YOLOv8**, **NumPy** / **Pillow**, **pyserial**, **gevent**; dashboard HTML/CSS/JS; Arduino C++ sketch.

---

## License

Add a `LICENSE` file of your choice when you publish the repository.

---

## Acknowledgments

Built as a capstone-style fire monitoring system with a dual-model detection path and a live operator dashboard. See `project_report.md` in this repo for a deeper architecture and module breakdown.
