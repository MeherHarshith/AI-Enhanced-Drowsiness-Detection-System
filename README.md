# 🚗 AI-Enhanced Drowsiness Detection System

A real-time driver drowsiness detection system using **Eye Aspect Ratio (EAR)**, **Head Pose Estimation**, **Facial Landmark Analysis** (dlib), and an optional **CNN deep-learning classifier** — all powered by Python and OpenCV.

---

## 📸 Features

| Feature | Description |
|---|---|
| 👁️ **Eye Aspect Ratio (EAR)** | Detects prolonged eye closure using the Soukupová & Čech formula |
| 😮 **Yawn Detection (MAR)** | Mouth Aspect Ratio tracks excessive yawning |
| 🗣️ **Head Pose Estimation** | Detects head nodding and drooping via solvePnP |
| 🧠 **CNN Classifier** | Lightweight TensorFlow CNN for eye-state classification |
| 🔔 **Audio Alert** | Audible alarm via pygame (synthetic beep or custom .wav) |
| 📊 **Event Logging** | Session logs saved to CSV for post-analysis |
| 🖥️ **Real-time HUD** | Live overlay showing EAR, MAR, pitch, yaw, blink count |

---

## 🗂️ Project Structure

```
drowsiness-detection/
│
├── main.py                        # Entry point
│
├── src/
│   ├── drowsiness_detector.py     # Core detection pipeline
│   └── train_cnn.py               # CNN training script
│
├── utils/
│   ├── ear_calculator.py          # EAR, MAR, PERCLOS functions
│   ├── head_pose.py               # Head pose via solvePnP
│   ├── alert_system.py            # Audio alert manager
│   └── logger.py                  # Console + CSV logging
│
├── models/
│   └── shape_predictor_68_face_landmarks.dat   # (download separately)
│
├── sounds/
│   └── alarm.wav                  # (optional custom alarm)
│
├── tests/
│   └── test_detection.py          # Unit tests (pytest)
│
├── logs/                          # Auto-created at runtime
├── requirements.txt
└── .gitignore
```

---

## ⚙️ Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/drowsiness-detection.git
cd drowsiness-detection
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> **Note on dlib:** Building dlib from source requires **CMake** and a C++ compiler.
> - Windows: Install [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) and [CMake](https://cmake.org/download/)
> - Ubuntu: `sudo apt-get install build-essential cmake`
> - macOS: `brew install cmake`

### 4. Download the dlib shape predictor model
```bash
# Download (≈ 100 MB)
wget http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2

# Extract
bzip2 -d shape_predictor_68_face_landmarks.dat.bz2

# Move to models/
mv shape_predictor_68_face_landmarks.dat models/
```

---

## 🚀 Usage

### Run real-time detection
```bash
python main.py
```

### Specify a different camera
```bash
python main.py --camera 1
```

### Custom model path
```bash
python main.py --predictor path/to/shape_predictor_68_face_landmarks.dat
```

### Controls
| Key | Action |
|-----|--------|
| `q` | Quit the application |

---

## 🧠 Train the CNN Model (Optional)

Prepare your dataset:
```
data/
  train/
    open/    # eye-open images (.jpg/.png)
    closed/  # eye-closed images
  val/
    open/
    closed/
```

Then train:
```bash
python src/train_cnn.py --data data/ --epochs 20 --output models/eye_cnn.h5
```

A suitable public dataset is the **MRL Eye Dataset** or the **Drowsiness Prediction** dataset on Kaggle.

---

## 🧪 Run Unit Tests

```bash
pytest tests/ -v
```

---

## 📐 How It Works

### Eye Aspect Ratio (EAR)
```
        ||p2 - p6|| + ||p3 - p5||
EAR =  ─────────────────────────
              2 × ||p1 - p4||
```
- EAR **< 0.25** for **≥ 20 consecutive frames** → **DROWSY** alert

### Mouth Aspect Ratio (MAR)
- MAR **> 0.65** for **≥ 15 consecutive frames** → **YAWNING** alert

### Head Pose
- **Pitch > 15°** (head drooping forward) → **HEAD NODDING** alert
- Uses OpenCV `solvePnP` with 6 facial landmark anchors

### PERCLOS
- Fraction of frames in a 90-frame window where EAR < threshold
- Values > 0.15 indicate significant drowsiness

---

## 🔔 Alert System

- Plays an **880 Hz audio beep** via pygame when drowsiness is detected
- A custom alarm sound can be placed at `sounds/alarm.wav`
- 3-second cooldown prevents alarm fatigue
- Falls back to terminal BEL character if pygame is unavailable

---

## 📊 Event Logging

Each session generates two files in `logs/`:
- `drowsiness_YYYYMMDD_HHMMSS.log` — Full text log
- `events_YYYYMMDD_HHMMSS.csv`     — Timestamped drowsiness events

CSV columns: `timestamp, session_elapsed_s, ear, mar, pitch, yaw, drowsy, yawning, head_nodding`

---

## 🛠️ Configuration

Edit the constants at the top of `src/drowsiness_detector.py`:

| Parameter | Default | Description |
|---|---|---|
| `EAR_THRESHOLD` | `0.25` | Eye closure threshold |
| `MAR_THRESHOLD` | `0.65` | Yawn threshold |
| `EAR_CONSEC_FRAMES` | `20` | Frames before drowsy alert |
| `YAWN_CONSEC_FRAMES` | `15` | Frames before yawn alert |
| `PITCH_THRESHOLD` | `15` | Head nod angle (degrees) |

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `opencv-python` | Frame capture, image processing |
| `dlib` | Facial landmark detection |
| `imutils` | Landmark conversion helpers |
| `numpy` | Numerical operations |
| `scipy` | Euclidean distance calculations |
| `tensorflow` | CNN model (optional) |
| `pygame` | Audio alarm |

---

## 🙏 References

- Soukupová & Čech (2016) — *Real-Time Eye Blink Detection using Facial Landmarks*
- dlib C++ Library — http://dlib.net
- OpenCV solvePnP documentation

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
