# 🔥 AI Fire Detection System — Project Report
### **FireGuard AI v2.4.0_NEXUS**

---

## 1. Project Overview

| Field | Details |
|---|---|
| **Project Name** | AI Fire Detection System (FireGuard AI) |
| **Version** | 2.4.0_NEXUS |
| **Platform** | Windows (Python 3.8+) |
| **Primary Language** | Python 3 |
| **Secondary Languages** | JavaScript, HTML/CSS, C++ (Arduino) |
| **Framework** | Flask + Flask-SocketIO |
| **AI/ML Engine** | YOLOv8 (Ultralytics) + HSV Color-Based Fallback |
| **Hardware** | Arduino (Buzzer Alarm via Serial) |
| **Dashboard** | Cyberpunk HUD-style Web Interface |
| **Total Source Files** | 15 files (~95 KB of code) |

### Purpose
The system performs **real-time fire and smoke detection** using a webcam feed. It employs a **dual-detection architecture**: YOLOv8 deep learning as the primary engine, with an HSV color-based detector as an automatic fallback. When fire is detected, the system triggers **audio alarms**, **hardware buzzers** (via Arduino), saves **snapshots**, logs events to JSON, and pushes **real-time alerts** to a web dashboard over WebSocket.

---

## 2. System Architecture

```mermaid
graph TD
    A["Webcam (OpenCV)"] --> B["CameraManager"]
    B --> C["FireDetector (Orchestrator)"]
    C --> D{"YOLOv8 Model Available?"}
    D -- Yes --> E["YOLOFireDetector"]
    D -- No --> F["ColorFireDetector (HSV Fallback)"]
    E --> G["Detection Results"]
    F --> G
    G --> H["AlertManager"]
    H --> I["Windows Beep Alarm"]
    H --> J["Arduino Buzzer (Serial)"]
    H --> K["Snapshot to Disk"]
    H --> L["JSON Event Log"]
    G --> M["Flask App (app.py)"]
    M --> N["MJPEG Video Stream"]
    M --> O["REST API Endpoints"]
    M --> P["SocketIO WebSocket"]
    P --> Q["Dashboard (Browser HUD)"]
    N --> Q
```

---

## 3. Directory Structure

```
Ai fire - 1.0/
├── app.py                    # Main Flask application (459 lines)
├── config.py                 # Centralized configuration (66 lines)
├── train_model.py            # YOLOv8 training pipeline (430 lines)
├── test_cam.py               # Camera diagnostics utility (29 lines)
├── install.bat               # Windows dependency installer (274 lines)
├── requirements.txt          # Python dependencies (12 packages)
├── yolov8n.pt                # Pre-trained YOLOv8 nano base model (6.5 MB)
│
├── detection/                # Detection engine package
│   ├── __init__.py
│   ├── camera.py             # Thread-safe camera manager (144 lines)
│   ├── fire_detector.py      # Main detector orchestrator (252 lines)
│   ├── yolo_detector.py      # YOLOv8 inference wrapper (148 lines)
│   └── color_detector.py     # HSV color-based detector (236 lines)
│
├── alerts/                   # Alert system package
│   ├── __init__.py
│   ├── alert_manager.py      # Alert orchestration & logging (226 lines)
│   └── hardware.py           # Arduino serial controller (134 lines)
│
├── arduino_alarm/
│   └── arduino_alarm.ino     # Arduino buzzer firmware (55 lines)
│
├── templates/
│   └── dashboard.html        # HUD dashboard template (197 lines)
│
├── static/
│   ├── css/dashboard.css     # Cyberpunk HUD stylesheet (425 lines)
│   ├── js/dashboard.js       # Dashboard logic & WebSocket (287 lines)
│   └── sounds/               # Alarm sound files (empty — uses winsound)
│
├── models/
│   └── best.pt.training      # Trained fire detection model (~24 MB)
│
├── datasets/fire_smoke/      # Synthetic training dataset
│   ├── data.yaml             # YOLO dataset configuration
│   ├── train/                # Training images & labels
│   └── valid/                # Validation images & labels
│
├── runs/fire_detection/      # Training run artifacts
│   ├── args.yaml, results.csv
│   ├── labels.jpg, train_batch*.jpg
│   └── weights/              # Saved model weights
│
├── logs/
│   ├── detections.json       # Detection event log (~100 KB)
│   └── snapshots/            # Fire detection screenshots
│
└── venv/                     # Python virtual environment
```

---

## 4. Module-by-Module Analysis

### 4.1 Main Application — [app.py](app.py)
**Lines:** 459 | **Size:** 15 KB

**Responsibilities:**
- Auto-installs missing dependencies on startup via `check_and_install_dependencies()`
- Initializes Flask + SocketIO server
- Creates `CameraManager`, `FireDetector`, and `AlertManager` instances
- Runs a background `detection_loop()` thread that continuously grabs frames, runs detection, triggers alerts, and emits WebSocket events
- Serves MJPEG video stream via `generate_frames()` generator
- Provides a Tkinter GUI dialog at startup for Arduino COM port selection

**Key REST API Endpoints:**

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Serve dashboard HTML |
| `/video_feed` | GET | MJPEG live video stream |
| `/api/status` | GET | System status JSON |
| `/api/detections` | GET | Detection history |
| `/api/settings` | POST | Update confidence, cooldown, camera, sound |
| `/api/test_alarm` | POST | Test buzzer + audio alarm |
| `/api/hardware_status` | GET | Arduino connection status |
| `/api/cameras` | GET | Available camera list |
| `/api/reload_model` | POST | Hot-reload YOLOv8 model |

**SocketIO Events Emitted:**
- `status_update` — FPS, mode, fire status, detection count
- `fire_detected` — timestamp, detections array, alert count

---

### 4.2 Configuration — [config.py](config.py)
**Lines:** 66

Centralized settings including:
- **Camera:** Index 0, 1280×720 @ 30 FPS
- **YOLOv8:** Confidence 0.45, IoU 0.50, inference image size 320px (optimized for speed)
- **Color Detection:** Min area 1400px, sensitivity 0.35
- **HSV Fire Ranges:** Three tuned HSV ranges for red-orange, upper-red, and bright orange-yellow flames
- **Alerts:** 10-second cooldown, snapshot saving enabled, winsound beep
- **Flask:** Host `0.0.0.0`, Port `5001`
- **Arduino:** 9600 baud, hardware enabled by default

---

### 4.3 Detection Engine

#### 4.3.1 CameraManager — [camera.py](detection/camera.py)
**Lines:** 144

- Thread-safe webcam capture using OpenCV
- Tries multiple backends: DirectShow → Default → MSMF (Windows compatibility)
- Background capture thread with frame locking via `threading.Lock()`
- Supports hot-switching between cameras
- Auto-detects available cameras (indices 0–4)

#### 4.3.2 FireDetector (Orchestrator) — [fire_detector.py](detection/fire_detector.py)
**Lines:** 252

- Central orchestrator that delegates to YOLO or color detector based on model availability
- **Temporal filter** for color mode: requires 3 consecutive positive frames before confirming fire, and 4 negative frames before clearing — reduces false positives from flickering lights
- Draws rich overlays on frames: bounding boxes with corner accents, confidence labels, pulsing red status bar when fire detected, green monitoring bar when safe
- Tracks FPS using a rolling 30-frame average
- Supports runtime confidence adjustment and model hot-reload

#### 4.3.3 YOLOFireDetector — [yolo_detector.py](detection/yolo_detector.py)
**Lines:** 148

- Wraps Ultralytics YOLOv8 inference API
- Auto-detects CUDA GPU; falls back to CPU
- Supports half-precision (FP16) on CUDA for faster inference
- Parses bounding boxes, confidence scores, and class labels from results
- Classes: `fire` (0), `smoke` (1)

#### 4.3.4 ColorFireDetector — [color_detector.py](detection/color_detector.py)
**Lines:** 236

This is the **fallback detector** that works without any trained model. It uses a **7-factor confidence scoring** system:

| Factor | Description |
|---|---|
| Area Score | Larger fire regions score higher |
| Brightness | Brighter contours are more fire-like |
| Saturation | High saturation typical of flames |
| Red-Channel Dominance | Fire follows R ≥ G ≥ B progression |
| Contour Solidity | Fire has irregular shapes (0.2–0.9 solidity) |
| Color Consistency | Requires ≥20% of bounding box pixels in fire HSV ranges |
| Motion/Flicker | Frame differencing detects flame flicker movement |

**Additional false-positive mitigation:**
- Morphological close (21×21 ellipse) to merge hollow flame cores
- Morphological open (5×5 ellipse) to remove noise
- Fill ratio cap at 80% — rejects smooth blobs (lights, screens)
- Dynamic `min_area` threshold based on sensitivity setting

---

### 4.4 Alert System

#### 4.4.1 AlertManager — [alert_manager.py](alerts/alert_manager.py)
**Lines:** 226

- Manages the complete alert lifecycle: trigger → active → clear
- **Cooldown logic:** Hardware alarm stays ON continuously while fire persists; cooldown only limits log/snapshot/sound frequency
- Re-pings Arduino every 0.5 seconds during active fire to ensure hardware alarm stays latched
- Saves timestamped JPEG snapshots on each new event
- Appends events to `detections.json` (max 10,000 entries with auto-trim)
- Audio alarm: 5 alternating beeps at 2500Hz/1800Hz using `winsound.Beep()`
- Thread-safe with `threading.Lock()`

#### 4.4.2 ArduinoController — [hardware.py](alerts/hardware.py)
**Lines:** 134

- Serial communication with Arduino over COM port at 9600 baud
- Line-delimited protocol: sends `"1\n"` for alarm ON, `"0\n"` for alarm OFF
- Triple-write retry on each signal to survive serial hiccups
- Background RX reader thread for Arduino acknowledgments (`ACK:ALARM_ON`, `ACK:ALARM_OFF`, `ARDUINO_READY`)
- Sends initial `'0'` on connect to ensure buzzer starts OFF
- Graceful disconnect with buzzer-off guarantee

---

### 4.5 Arduino Firmware — [arduino_alarm.ino](arduino_alarm/arduino_alarm.ino)
**Lines:** 55

- Simple serial listener on pin 13 (buzzer)
- Parses line-delimited commands from serial buffer
- `'1'` → `digitalWrite(HIGH)` — buzzer ON
- `'0'` → `digitalWrite(LOW)` — buzzer OFF
- Sends `ARDUINO_READY` on boot and `ACK:*` responses on each command
- Keeps buzzer latched HIGH in `loop()` while `isAlarmActive` is true

---

### 4.6 Training Pipeline — [train_model.py](train_model.py)
**Lines:** 430

**Synthetic Data Generation:**
- Generates fire, smoke, and negative (no-fire) images programmatically
- Fire images: layered ellipses with color gradients (white core → yellow → orange → red) plus glow effects
- Smoke images: Gaussian-blurred gray blobs
- Negative images: random backgrounds with colored shapes
- Six background types: dark, room, outdoor, night, gray, texture
- Default split: 300 train / 60 validation (50% fire, 20% smoke, 30% negative)
- Outputs YOLO-format labels (normalized `cx cy w h`)

**Training Configuration:**
- Base model: `yolov8n.pt` (nano — fast inference)
- Default: 15 epochs, batch size 8, 640px images
- Augmentation: HSV jitter, rotation ±15°, scale 0.5, flip, mosaic, mixup
- Early stopping with patience = max(10, epochs/3)
- Auto-copies `best.pt` to `models/` directory after training

**Alternative Data Source:**
- Supports Roboflow API for downloading real fire datasets with `--api-key`

---

### 4.7 Web Dashboard

#### 4.7.1 HTML Template — [dashboard.html](templates/dashboard.html)
**Lines:** 197

**Cyberpunk HUD Layout:**
- Full-screen MJPEG video background with CRT scanlines, vignette, and animated scanner bar
- HUD crosshairs at corners + center target with rotating dashed circle
- **Header:** Brand logo, system status badge (safe/critical), uptime counter, engine mode, network status
- **Left Panel:** Sensitivity slider, cooldown slider, camera selector, audio toggle, test alarm / reload model buttons, stream stats
- **Right Panel:** Analysis ring (animated status indicator), data grid (total logs, session alerts, inference FPS, confidence), event log with history items
- **Critical Alert Overlay:** Full-screen glitch-effect fire warning with dismiss button

#### 4.7.2 CSS Stylesheet — [dashboard.css](static/css/dashboard.css)
**Lines:** 425 | **Size:** 19.6 KB

- Custom CSS properties for theming (neon cyan, orange, red, green palette)
- Fonts: Rajdhani (HUD), JetBrains Mono (monospace), Inter (UI)
- Cyberpunk clip-path cut corners on all panels
- Extensive animations: scanline sweep, spinning target, pulsing icons, alarm flash, glitch text, shake effect
- Glassmorphism with `backdrop-filter: blur(10px)`
- Responsive breakpoint at 900px

#### 4.7.3 JavaScript — [dashboard.js](static/js/dashboard.js)
**Lines:** 287

- SocketIO client with auto-reconnect (50 attempts, 2s delay)
- Real-time dashboard updates from `status_update` and `fire_detected` events
- REST API integration for settings, alarm testing, model reload, camera switching
- Alert overlay with 30-second re-arm timer after dismissal
- Uptime counter, periodic status polling (5s), history refresh (15s)
- Video feed auto-recovery on error

---

### 4.8 Utilities

#### test_cam.py — [test_cam.py](test_cam.py)
**Lines:** 29

Quick camera diagnostic: tests DirectShow backend first, falls back to default. Reports open/read success and frame shape.

#### install.bat — [install.bat](install.bat)
**Lines:** 274

Windows batch installer that:
1. Verifies Python 3.8+
2. Checks pip availability
3. Creates/activates virtual environment
4. Installs all dependencies (bulk, then individual fallback)
5. Creates required project directories
6. Verifies 7 critical packages with version output

---

## 5. Dependencies

| Package | Min Version | Purpose |
|---|---|---|
| Flask | ≥3.0 | Web server framework |
| Flask-SocketIO | ≥5.3 | Real-time WebSocket communication |
| Ultralytics | ≥8.1 | YOLOv8 deep learning framework |
| OpenCV-Python | ≥4.8 | Computer vision & image processing |
| NumPy | ≥1.24 | Numerical array operations |
| Pillow | ≥10.0 | Image handling utilities |
| playsound | ==1.2.2 | Audio playback (pinned for stability) |
| python-engineio | ≥4.8 | Engine.IO transport layer |
| python-socketio | ≥5.10 | Socket.IO protocol |
| gevent | ≥23.0 | Async networking |
| gevent-websocket | ≥0.10 | WebSocket support for gevent |
| pyserial | ≥3.5 | Arduino serial communication |

---

## 6. Data Flow

```mermaid
sequenceDiagram
    participant Cam as Webcam
    participant CM as CameraManager
    participant FD as FireDetector
    participant YOLO as YOLOv8
    participant Color as ColorDetector
    participant AM as AlertManager
    participant Ard as Arduino
    participant WS as WebSocket
    participant UI as Browser Dashboard

    loop Every ~10ms
        CM->>CM: Capture frame (background thread)
    end

    loop Detection Loop
        FD->>CM: get_frame()
        CM-->>FD: BGR frame
        alt YOLO mode
            FD->>YOLO: detect(frame)
            YOLO-->>FD: detections[]
        else Color mode
            FD->>Color: detect(frame)
            Color-->>FD: raw detections
            FD->>FD: temporal_filter()
        end

        alt Fire detected
            FD->>AM: trigger_alert(frame, detections)
            AM->>Ard: send_signal('1')
            AM->>AM: play_alarm(), save_snapshot(), log_event()
            FD->>WS: emit('fire_detected')
        else No fire
            FD->>AM: clear_alert()
            AM->>Ard: send_signal('0')
        end

        FD->>WS: emit('status_update')
    end

    WS-->>UI: Real-time updates
    UI->>UI: Update HUD elements
```

---

## 7. Hardware Integration

### Circuit Diagram (Conceptual)

```
┌──────────────┐     USB/Serial      ┌──────────────┐
│   Computer   │ ◄──────────────────► │   Arduino    │
│  (Python)    │   9600 baud          │   Board      │
│              │   '1\n' = ON         │              │
│  hardware.py │   '0\n' = OFF        │  Pin 13 ──── Buzzer (+)
│              │                      │  GND ─────── Buzzer (-)
└──────────────┘                      └──────────────┘
```

### Communication Protocol
- **Baud Rate:** 9600
- **Framing:** Newline-delimited ASCII
- **Commands:** `'1\n'` (alarm on), `'0\n'` (alarm off)
- **Responses:** `ARDUINO_READY`, `ACK:ALARM_ON`, `ACK:ALARM_OFF`
- **Reliability:** Triple-write per signal, 0.5s re-ping during active fire

---

## 8. Detection Algorithms

### 8.1 YOLOv8 Detection (Primary)
- Pre-trained on fire/smoke dataset (2 classes)
- Input resolution: 320×320 (speed-optimized)
- Confidence threshold: 45%
- NMS IoU threshold: 50%
- Supports CUDA GPU acceleration with FP16

### 8.2 HSV Color Detection (Fallback)
**HSV Ranges:**

| Range | Hue | Saturation | Value | Target |
|---|---|---|---|---|
| Lower red-orange | 0–18 | 140–255 | 170–255 | Primary flame color |
| Upper red | 165–180 | 120–255 | 170–255 | Deep red flames |
| Orange-yellow core | 12–35 | 110–255 | 210–255 | Bright flame centers |

**7-Factor Confidence Score:** Area, brightness, saturation, red dominance, solidity, color consistency, and motion flicker — all averaged for final confidence.

---

## 9. Key Features Summary

| Feature | Description |
|---|---|
| 🤖 **Dual Detection** | YOLOv8 AI + HSV color fallback |
| 📹 **Live Video Stream** | MJPEG over HTTP with OpenCV overlays |
| ⚡ **Real-time Alerts** | WebSocket push notifications |
| 🔊 **Audio Alarm** | Windows system beep (2500/1800 Hz) |
| 🔧 **Hardware Buzzer** | Arduino serial-controlled buzzer |
| 📸 **Snapshot Capture** | Auto-saves fire detection frames |
| 📊 **Event Logging** | JSON-based detection history (10K max) |
| 🎛️ **Live Controls** | Sensitivity, cooldown, camera, sound toggle |
| 🔄 **Hot Model Reload** | Swap YOLO model without restart |
| 🎨 **Cyberpunk HUD** | Premium glassmorphism dashboard with animations |
| 🛡️ **Temporal Filtering** | Multi-frame confirmation to reduce false positives |
| 📦 **Auto-Install** | Automatic dependency installation on first run |
| 🖥️ **Multi-Camera** | Switch between available cameras at runtime |

---

## 10. How to Run

### Quick Start
```bash
# 1. Install dependencies
install.bat          # Or: pip install -r requirements.txt

# 2. Run the application
python app.py        # Select Arduino COM port in GUI dialog

# 3. Open dashboard
# Navigate to http://localhost:5001
```

### Train Custom Model
```bash
# Quick training with synthetic data (15 epochs)
python train_model.py

# Full training
python train_model.py --epochs 50 --batch 16

# With real Roboflow dataset
python train_model.py --api-key YOUR_KEY --epochs 50
```

### Test Camera
```bash
python test_cam.py
```

---

## 11. Lines of Code Summary

| File | Lines | Category |
|---|---|---|
| `app.py` | 459 | Backend |
| `config.py` | 66 | Configuration |
| `train_model.py` | 430 | ML Pipeline |
| `detection/camera.py` | 144 | Detection |
| `detection/fire_detector.py` | 252 | Detection |
| `detection/yolo_detector.py` | 148 | Detection |
| `detection/color_detector.py` | 236 | Detection |
| `alerts/alert_manager.py` | 226 | Alerts |
| `alerts/hardware.py` | 134 | Hardware |
| `arduino_alarm.ino` | 55 | Firmware |
| `templates/dashboard.html` | 197 | Frontend |
| `static/css/dashboard.css` | 425 | Frontend |
| `static/js/dashboard.js` | 287 | Frontend |
| `install.bat` | 274 | DevOps |
| `test_cam.py` | 29 | Utility |
| **Total** | **~3,362** | — |

---

> [!NOTE]
> The trained model file (`best.pt.training`, ~24 MB) is present in the `models/` directory. Training artifacts including batch visualizations and result CSVs are saved in `runs/fire_detection/`. The detection log (`logs/detections.json`) contains ~100 KB of historical fire detection events.
