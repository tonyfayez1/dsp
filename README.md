# Smart Room Sound Monitor (Pure Python DSP)
> **Quick Run (No Python Required):** Download the standalone Windows executable package (`SmartRoomMonitor.exe` + `calibrated_profiles.json` + sample datasets) directly from the **[Releases](https://github.com/tonyfayez1/dsp/releases)** section.

An automated indoor acoustic event classification system built **100% in Pure Python** using only the Python Standard Library (zero external DSP or machine-learning libraries such as NumPy, SciPy, Librosa, PyAudio, or scikit-learn).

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

- **100% Pure Python Standard Library:** Built solely using `wave`, `struct`, `math`, `statistics`, `random`, `json`, `os`, `sys`, `time`, `ctypes`, `threading`, and `tkinter`.
- **From-Scratch DSP Pipeline:** Manual multi-bit PCM decoding (8/16/24/32-bit, Mono/Stereo), DC offset removal, peak normalization, 3-point Moving Average FIR noise smoothing, Hamming-windowed power-of-2 framing (50% overlap), and iterative Cooley-Tukey Radix-2 FFT.
- **Multi-Domain Feature Extraction:** Extracts 10 weighted features across **Time**, **Frequency**, and **Temporal** domains, with interactive **Class Feature Separation Plots** (`Feature Plots`).
- **Statistical Decision Engine:** Multi-prototype weighted k-NN (`k = 2`) with Z-Score standardization and parameter-free similarity scoring (`100 / (1 + d_avg)`).
- **AWGN Noise Stress Testing & Live Mic:** Built-in Additive White Gaussian Noise simulation (`10`, `15`, `20`, `30 dB` SNR) plus 3-second live microphone capture via Windows `winmm.dll`.

---

## Project Structure

```text
SmartRoomMonitor/
├── SmartRoomMonitor.exe        # Standalone Windows executable (no Python required)
├── main_monitor.py             # Decision engine, calibration, AWGN evaluation, Live Mic & GUI
├── preprocessing.py            # WAV PCM loader, DC removal, normalization, FIR filter, Hamming framing
├── time_features.py            # Active frame energy, RMS, Zero-Crossing Rate (ZCR), active Crest Factor
├── frequency_features.py       # Pure Python Radix-2 FFT, Dominant Freq, Spectral Centroid, Stability
├── temporal_analyzer.py        # Smoothed energy envelope, peak detection (120ms gap + hysteresis), IOI
├── calibrated_profiles.json    # Saved class prototypes and Z-Score training statistics (25 files)
├── train_data/                 # Calibration WAV files organized by class subfolder (25 files)
└── test_data/                  # Held-out unseen test WAV files organized by class subfolder (9 files)
```

---

## How to Run

### Option A: Standalone Windows Executable (No Python Required)
1. Ensure `SmartRoomMonitor.exe`, `calibrated_profiles.json`, `train_data/`, and `test_data/` are in the same folder.
2. **Double-click `SmartRoomMonitor.exe`** to launch the dashboard immediately.

### Option B: Run from Python Source (Python 3.8+)
```bash
python main_monitor.py
```

### Dashboard Controls
- **Feature Plots:** Displays multi-domain feature comparisons (Time, Frequency, Temporal) and Spectral Centroid separation across all 5 classes.
- **Select WAV File:** Pick any `.wav` sample to inspect its time-domain waveform, 5-class similarity bars, and extracted DSP features.
- **Test Clean / Test With Noise:** Select `test_data/` to run batch evaluation on unseen recordings (clean or with selectable AWGN SNR).
- **Live Sound (3s):** Captures 3 seconds of live microphone audio on Windows and classifies the acoustic event in real time.
- **Calibrate (Train):** Select `train_data/` to recompute class prototypes and update `calibrated_profiles.json`.

---

## Verified Benchmark Results

Evaluated on **34 standardized 16-bit PCM WAV files** (25 training prototypes / 9 unseen test files):

| Evaluation Mode | Accuracy | Correct / Total | Avg. Processing Time |
| :--- | :---: | :---: | :---: |
| **Clean Unseen Test** | **88.9%** | 8 / 9 | 0.551 s / file |
| **Noisy Test (20 dB AWGN)** | **88.9%** | 8 / 9 | 2.092 s / file |
| **Live Mic Capture (3s)** | **74.1% Match** | Door Knocking | 0.099 s |

---

## Team Members & Code Contributions

| Team Member | Student ID | Written Module & Responsibilities |
| :--- | :---: | :--- |
| انطونيوس فايز سلوانس | 2023170110 | `main_monitor.py` — Z-Score k-NN engine, AWGN simulation, Tkinter GUI, Live Mic (`winmm`), & `.exe` build |
| حبيبه محمد متولي سليمان | 20241700242 | `preprocessing.py` — Multi-bit PCM WAV decoder, DC removal, normalization, 3-pt FIR filter, & Hamming framing |
| حبيبة شريف عبد المنعم | 20241701053 | `time_features.py` — Energy-based activity detection, active RMS, Zero-Crossing Rate (ZCR), & active Crest Factor |
| يوسف اشرف بنياس | 20241700999 | `frequency_features.py` — From-scratch iterative Radix-2 FFT, Spectral Centroid, Dominant Freq, & Frequency Stability |
| بيشوي عماد جمال جاد | 20241700196 | `temporal_analyzer.py` — Smoothed energy envelope, peak detection (120ms refractory gap + hysteresis), IOI, & Peak Rate ||

**Supervisor:** Dr. Mervat El-Qutt (د. ميرفت القط)  
**Institution:** Faculty of Computer and Information Sciences, Ain Shams University
