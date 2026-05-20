# 🖐 Hand Gesture Recognition — Python Data Science Stack

Real-time hand gesture recognition built entirely with the Python data science ecosystem.
No deep learning framework required — uses MediaPipe's pre-built hand landmark model
with NumPy-based rule classification, OpenCV for capture/display, Pandas for session logging,
and Matplotlib for analytics dashboards.

> **Colab version** (video file input) → `notebooks/gesture_recognition_colab.ipynb`

---

## Stack

| Component | Library | Role |
|-----------|---------|------|
| Hand landmarks | MediaPipe Hands | 21-point 3D skeleton per hand |
| Gesture rules | NumPy | Finger-state vector + lookup table |
| Smoothing | `collections.deque` | Rolling majority vote |
| Video I/O | OpenCV | Webcam capture, frame rendering |
| Session logging | Pandas | Event DataFrame → CSV |
| Visualisation | Matplotlib | 5-panel dashboard, trend plots |

---

## Project Structure

```
gesture-recognition-python/
│
├── main.py                    # Entry point — real-time webcam loop
│
├── src/
│   ├── __init__.py
│   ├── classifier.py          # GestureClassifier (NumPy finger states)
│   ├── logger.py              # GestureLogger (Pandas event log)
│   ├── hud.py                 # OpenCV HUD drawing utilities
│   └── analytics.py           # Matplotlib dashboard + plots
│
├── tests/
│   ├── __init__.py
│   ├── test_classifier.py     # Unit tests — finger states & gesture mapping
│   └── test_logger.py         # Unit tests — logging & CSV export
│
├── notebooks/
│   └── explore_session.ipynb  # Interactive post-session analytics
│
├── output/                    # Auto-created; gitignored
│   ├── gesture_log.csv
│   ├── gesture_analytics.png
│   ├── confidence_trend.png
│   └── transition_matrix.png
│
├── assets/                    # Screenshots / demo GIFs (optional)
│
├── docs/                      # Extended documentation (optional)
│
├── requirements.txt
├── requirements-dev.txt
└── .gitignore
```

---

## Quickstart

```bash
# 1. Clone
git clone https://github.com/your-username/gesture-recognition-python.git
cd gesture-recognition-python

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 3. Install
pip install -r requirements.txt

# 4. Run
python main.py
```

### Options

```bash
python main.py --camera 1            # alternate webcam
python main.py --output results/     # custom output folder
python main.py --width 1920 --height 1080
```

---

## Controls

| Key | Action |
|-----|--------|
| `Q` | Quit + auto-save all analytics |
| `S` | Save analytics mid-session (keeps running) |

---

## Gestures Detected

| Gesture | Name |
|---------|------|
| ✊ | Fist |
| 🖐 | Open Hand |
| ✌ | Peace / Victory |
| ☝ | Point Up |
| 👍 | Thumbs Up |
| 🤘 | Rock On |
| 🤙 | Call Me |
| 👌 | OK |
| 3️⃣ | Three Fingers |
| 4️⃣ | Four Fingers |

---

## Outputs

All saved to `output/` after each session:

| File | Description |
|------|-------------|
| `gesture_log.csv` | Timestamped Pandas event log |
| `gesture_analytics.png` | 5-panel Matplotlib dashboard |
| `confidence_trend.png` | Rolling confidence trend |
| `transition_matrix.png` | Gesture-to-gesture Markov heatmap |

---

## Offline Analytics

```bash
# Re-generate plots from a saved CSV
python -m src.analytics output/gesture_log.csv

# Or open the notebook
jupyter notebook notebooks/explore_session.ipynb
```

---

## Tests

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
pytest tests/ --cov=src         # with coverage
```

---

## How Classification Works

1. **MediaPipe** extracts 21 3D landmarks per hand per frame
2. **NumPy** computes binary finger states (`1` = extended, `0` = folded):
   - Thumb: horizontal tip-vs-pip comparison relative to wrist
   - Other fingers: vertical tip-vs-pip comparison (image coords)
3. State vector `(thumb, index, middle, ring, pinky)` looked up in a fixed dict
4. **Smoothing**: last 10 frames majority-voted via `collections.deque`
5. **Pandas** logs each gesture-change event with timestamp + confidence
6. **Matplotlib** renders analytics on quit or `S` keypress

---

## License

MIT
