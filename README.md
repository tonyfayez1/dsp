# Smart Room Sound Monitor (Pure Python DSP)

An automated indoor acoustic event classification system built **100% in Pure Python** using only the Python Standard Library (zero external DSP or machine-learning libraries such as NumPy, SciPy, Librosa, or scikit-learn).

Developed for the **Digital Signal Processing** course at the **Faculty of Computer and Information Sciences, Ain Shams University**, under the supervision of **Dr. Mervat El-Qutt (د. ميرفت القط)**.

---

## Supported Acoustic Events (5 Classes)

1. **Door Knocking** (`door knocking`)
2. **Door Slam** (`door slam`)
3. **Footsteps** (`footsteps`)
4. **Glass Breaking** (`glass breaking`)
5. **Smoke Alarm** (`smoke alarm`)

---

## Key Features

- **100% Pure Python Standard Library:** Uses only `wave`, `struct`, `math`, `statistics`, `random`, `json`, `os`, `time`, `ctypes`, `threading`, and `tkinter`.
- **From-Scratch DSP Pipeline:** Manual multi-bit PCM decoding (8/16/24/32-bit, Mono/Stereo), DC removal, peak normalization, 3-point Moving Average FIR noise smoothing, Hamming-windowed power-of-2 framing (50% overlap), and iterative Cooley-Tukey Radix-2 FFT.
- **Multi-Domain Feature Extraction:** Combines 10 weighted features across Time, Frequency, and Temporal domains.
- **Statistical Decision Engine:** Multi-prototype weighted k-NN (`k = 2`) with Z-Score standardization and parameter-free similarity scoring (`100 / (1 + d_avg)`).
- **Live Microphone Recording (3s):** Built-in Windows `winmm.dll` (`waveIn`) live audio capture and instant classification in under 0.1s with zero external audio libraries.
- **AWGN Noise Stress Testing:** Built-in Additive White Gaussian Noise simulation with selectable SNR (`10`, `15`, `20`, `30 dB`).
- **One-Click Deployment (`run.bat`):** Automated launcher for Windows that detects Python, installs any listed requirements, and launches the dashboard immediately.
- **Interactive Desktop GUI:** Real-time waveform visualizer on `tk.Canvas`, 5-class similarity bar chart, single-file diagnostics, one-click calibration, and color-coded batch evaluation logs.

---

## Project Structure

```text
SmartRoomMonitor/
├── run.bat                     # One-click Windows launcher & dependency checker
├── requirements.txt            # Standard-library declaration (zero external packages required)
├── preprocessing.py            # WAV PCM loader, DC removal, normalization, FIR filter, framing & Hamming window
├── time_features.py            # Active frame energy, RMS, Zero-Crossing Rate (ZCR), Crest Factor
├── frequency_features.py       # Pure Python Radix-2 FFT, Dominant Freq, Spectral Centroid, High/Low Ratio, Stability
├── temporal_analyzer.py        # Smoothed energy envelope, peak detection (120ms gap + hysteresis), IOI & Peak Rate
├── main_monitor.py             # Decision engine, calibration, AWGN evaluation, Live Mic (3s), and Tkinter GUI
├── calibrated_profiles.json    # Saved class prototypes and Z-Score training statistics
├── train_data/                 # Calibration WAV files organized by class subfolder (25 files)
│   ├── door knocking/
│   ├── door slam/
│   ├── footsteps/
│   ├── glass breaking/
│   └── smoke alarm/
└── test_data/                  # Held-out unseen test WAV files organized by class subfolder (9 files)
    ├── door knocking/
    ├── door slam/
    ├── footsteps/
    ├── glass breaking/
    └── smoke alarm/
```

---

## Requirements & Setup

- **Python 3.8+** (standard installation with `tkinter` enabled).
- **No `pip install` required.**
- Audio files must be uncompressed **PCM `.wav`** files (16-bit PCM recommended).
- **Live Sound (3s)** recording requires Windows (`winmm.dll`) with microphone permission enabled.

---

## How to Run

1. Extract the project ZIP folder.
2. Double-click **`run.bat`** (or run `python main_monitor.py` inside the `SmartRoomMonitor/` directory).
3. Use the dashboard buttons:
   - **Calibrate (Train):** Select the `train_data/` folder to extract all class prototypes and save them to `calibrated_profiles.json`. *(If `calibrated_profiles.json` is already present in the folder, it loads automatically on startup.)*
   - **Select WAV File:** Pick any `.wav` recording to inspect its time-domain waveform, 5-class similarity bars, processing time, and extracted DSP feature values.
   - **Live Sound (3s):** Record 3 seconds directly from the microphone and classify the live sound immediately.
   - **Test Clean:** Select the `test_data/` folder to run a clean batch evaluation across all unseen recordings.
   - **Test With Noise:** Choose the desired **SNR (dB)** from the dropdown (default `20 dB`) and select `test_data/` to evaluate accuracy under synthetic AWGN noise.

---

## Verified Benchmark Results

Evaluated on **34 standardized 16-bit PCM WAV files** (25 training prototypes / 9 unseen test files):

| Evaluation Mode | Accuracy | Correct / Total | Avg. Processing Time |
| :--- | :---: | :---: | :---: |
| **Clean Unseen Test** | **88.9%** | 8 / 9 | 0.551 s / file |
| **Noisy Test (20 dB AWGN)** | **88.9%** | 8 / 9 | 2.092 s / file |
| **Live Mic Test (3s — Door Knocking)** | **PASS (74.1% Match)** | Live Demo | 0.099 s |

---

## Team Members

| Team Member | Student ID |
| :--- | :---: |
| انطونيوس فايز سلوانس | 2023170110 |
| يوسف اشرف بنياس | 20241700999 |
| حبيبة محمد متولي سليمان | 20241700242 |
| حبيبة شريف عبد المنعم | 20241701053 |
| بيشوي عماد جمال جاد | 20241700196 |

**Supervisor:** Dr. Mervat El-Qutt (د. ميرفت القط)  
**Institution:** Faculty of Computer and Information Sciences, Ain Shams University