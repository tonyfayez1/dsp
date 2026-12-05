import os, json, time, math, random, statistics, threading, wave
from ctypes import (
    Structure, WinDLL, byref, sizeof, addressof, create_string_buffer, POINTER,
    c_void_p as VP, c_uint16 as U16, c_uint32 as U32, c_size_t as SZ,
)
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from preprocessing import load_wav, preprocess_audio
from time_features import extract_time_features
from frequency_features import extract_frequency_features
from temporal_analyzer import extract_temporal_features

BASE = os.path.dirname(os.path.abspath(__file__))
PROFILES, LIVE_WAV = os.path.join(BASE, "calibrated_profiles.json"), os.path.join(BASE, "live.wav")
WEIGHTS = {
    "zcr_mean": 0.8, "crest_factor": 1.6, "dominant_freq": 2.2, "spectral_centroid": 3.0,
    "high_low_ratio": 2.0, "freq_stability": 2.4, "peak_rate": 1.2,
    "median_ioi_sec": 1.2, "ioi_variance": 1.0, "active_ratio": 1.4,
}
UI = dict(bg="#0F172A", card="#1E293B", dark="#0B1120", fg="#F8FAFC", muted="#94A3B8",
          accent="#38BDF8", green="#22C55E", red="#EF4444", amber="#F59E0B")


def extract_features(raw, fs):
    p = preprocess_audio(raw, fs)
    t = extract_time_features(p["frames"], p["clean_signal"])
    return {**t, **extract_frequency_features(p["frames"], fs),
            **extract_temporal_features(t["frame_energies"], fs, p["hop_length"])}


def add_awgn(sig, snr=20.0):
    p = sum(x * x for x in sig) / len(sig) if sig else 0.0
    s = math.sqrt(p / (10.0 ** (snr / 10.0))) if p > 1e-12 else 0.0
    return [max(-1.0, min(1.0, x + random.gauss(0.0, s))) for x in sig] if s else sig


def record_live_wav(path, sec=3, on_tick=None):
    if os.name != "nt": raise RuntimeError("Live recording requires Windows.")
    class WF(Structure): _pack_, _fields_ = 1, [("t", U16), ("ch", U16), ("sr", U32), ("bps", U32), ("ba", U16), ("bits", U16), ("cb", U16)]
    class WH(Structure): _fields_ = [("data", VP), ("len", U32), ("rec", U32), ("usr", SZ), ("flg", U32), ("lp", U32), ("nxt", VP), ("res", SZ)]

    w = WinDLL("winmm")
    w.waveInOpen.argtypes = [POINTER(VP), U32, VP, SZ, SZ, U32]
    for f in (w.waveInPrepareHeader, w.waveInAddBuffer, w.waveInUnprepareHeader): f.argtypes = [VP, VP, U32]
    for f in (w.waveInStart, w.waveInStop, w.waveInReset, w.waveInClose): f.argtypes = [VP]

    hwi, fs = VP(), 0
    for r in (22050, 44100):
        fmt = WF(1, 1, r, r * 2, 2, 16, 0)
        if w.waveInOpen(byref(hwi), 0xFFFFFFFF, byref(fmt), 0, 0, 0) == 0: fs = r; break
    if not fs: raise RuntimeError("Cannot open mic. Check Windows microphone permissions.")

    buf, prep = create_string_buffer(fs * 2 * sec), False
    hdr = WH(addressof(buf), len(buf))
    try:
        if w.waveInPrepareHeader(hwi, byref(hdr), sizeof(hdr)): raise RuntimeError("Buffer error.")
        prep = True
        if w.waveInAddBuffer(hwi, byref(hdr), sizeof(hdr)) or w.waveInStart(hwi): raise RuntimeError("Mic start failed.")
        for rem in range(sec, 0, -1):
            if on_tick: on_tick(rem)
            time.sleep(1)
        end = time.time() + 1.0
        while not (hdr.flg & 1) and time.time() < end: time.sleep(0.05)
    finally:
        w.waveInStop(hwi); w.waveInReset(hwi)
        if prep: w.waveInUnprepareHeader(hwi, byref(hdr), sizeof(hdr))
        w.waveInClose(hwi)

    with wave.open(path, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(fs); wf.writeframes(buf.raw[:hdr.rec])


class SoundDecisionEngine:
    def __init__(self):
        self.prototypes, self.stats = {}, {}
        if os.path.exists(PROFILES):
            with open(PROFILES, encoding="utf-8") as f: d = json.load(f)
            self.prototypes, self.stats = d.get("prototypes", {}), d.get("feature_stats", {})

    def _wavs(self, root):
        return [(c, f, os.path.join(root, c, f)) for c in os.listdir(root) if os.path.isdir(os.path.join(root, c))
                for f in os.listdir(os.path.join(root, c)) if f.lower().endswith(".wav")]

    def _dist(self, f1, f2):
        t = [(WEIGHTS[k], (f1[k] - f2[k]) / s if (s := self.stats.get(k, (0, 1))[1]) > 1e-6 else 0.0)
             for k in WEIGHTS if k in f1 and k in f2]
        return math.sqrt(sum(w * d * d for w, d in t) / sum(w for w, _ in t)) if t else float("inf")

    def classify(self, feats, k=2):
        if not self.prototypes: raise ValueError("Please run Calibrate (Train) first.")
        sc = {ev: round(100.0 / (1.0 + sum(n) / len(n)), 1) for ev, ps in self.prototypes.items()
              if (n := sorted(self._dist(feats, p) for p in ps)[:k])}
        best = max(sc, key=sc.get)
        return best, sc[best], sc

    def calibrate(self, train_dir):
        protos, vals, cnt = {}, {k: [] for k in WEIGHTS}, 0
        for cls, fn, path in self._wavs(train_dir):
            try:
                f = {k: v for k, v in extract_features(*load_wav(path)).items() if k in WEIGHTS}
                protos.setdefault(cls, []).append(f); cnt += 1
                for k, v in f.items(): vals[k].append(v)
            except Exception as e: print(f"[SKIPPED] {fn}: {e}")
        if not protos: raise ValueError("No valid .wav files found.")
        self.prototypes = protos
        self.stats = {k: [statistics.mean(v), statistics.pstdev(v) or 1.0] for k, v in vals.items() if len(v) > 1}
        with open(PROFILES, "w", encoding="utf-8") as f:
            json.dump({"prototypes": self.prototypes, "feature_stats": self.stats}, f, indent=2)
        return len(protos), cnt

    def evaluate(self, test_dir, noise=False, snr=20.0):
        det, t_sum = [], 0.0
        for act, fn, path in self._wavs(test_dir):
            t0 = time.perf_counter(); raw, fs = load_wav(path)
            pred, sim, _ = self.classify(extract_features(add_awgn(raw, snr) if noise else raw, fs))
            t_sum += time.perf_counter() - t0
            det.append((fn, act, pred, sim, pred.strip().lower() == act.strip().lower()))
        if not det: raise ValueError("No .wav files found inside class subfolders.")
        corr = sum(ok for *_, ok in det)
        return round(100.0 * corr / len(det), 1), corr, len(det), round(t_sum / len(det), 3), det


def launch_gui():
    eng, root = SoundDecisionEngine(), tk.Tk()
    root.title("Smart Room Sound Monitor — Pure Python DSP"); root.geometry("940x630"); root.configure(bg=UI["bg"])
    st_v = tk.StringVar(value=f"Ready • {len(eng.prototypes)} classes" if eng.prototypes else "Not calibrated")
    ev_v, sc_v, tm_v, snr_v = [tk.StringVar(value=v) for v in ("—", "—", "—", "20")]

    def panel(p, t, **kw):
        f = tk.Frame(p, bg=UI["card"], padx=10, pady=8); f.pack(**kw)
        tk.Label(f, text=t, font=("Segoe UI", 8, "bold"), bg=UI["card"], fg=UI["muted"]).pack(anchor="w")
        return f

    def log(lines):
        log_box.config(state="normal"); log_box.delete("1.0", tk.END)
        for txt, tag in lines: log_box.insert(tk.END, txt + "\n", tag)
        log_box.config(state="disabled")

    def show(lbl, raw, fs, f, ev, sim, dt, sc, tag="info"):
        ev_v.set(ev.upper()); sc_v.set(f"{sim}%"); tm_v.set(f"{dt:.3f} s"); st_v.set(f"{lbl} ({fs} Hz)")
        root.update_idletasks()
        wave_c.delete("all"); w, h = wave_c.winfo_width() or 500, wave_c.winfo_height() or 140
        mid, step = h / 2, max(1, len(raw) // w) if raw else 1
        wave_c.create_line(0, mid, w, mid, fill="#334155")
        for x in range(w if raw else 0):
            if ch := raw[x * step:(x + 1) * step]:
                wave_c.create_line(x, mid - max(ch) * (mid - 8), x, mid - min(ch) * (mid - 8), fill=UI["accent"])
        bar_c.delete("all"); bw = bar_c.winfo_width() or 330
        for i, (k, val) in enumerate(sorted(sc.items(), key=lambda x: x[1], reverse=True)):
            y, bx, mw = 12 + i * 28, 118, max(20, bw - 178)
            bar_c.create_text(6, y + 8, text=k.title(), anchor="w", fill=UI["fg"], font=("Segoe UI", 9, "bold" if k == ev else "normal"))
            bar_c.create_rectangle(bx, y, bx + mw, y + 16, fill=UI["dark"], outline="")
            bar_c.create_rectangle(bx, y, bx + max(4, int(mw * val / 100)), y + 16, fill=UI["green"] if k == ev else "#475569", outline="")
            bar_c.create_text(bw - 8, y + 8, text=f"{val}%", anchor="e", fill=UI["fg"], font=("Segoe UI", 9))
        log([(f"{lbl} | {fs} Hz", tag),
             (f"Centroid: {f['spectral_centroid']:.1f} Hz | Dom Freq: {f['dominant_freq']:.1f} Hz | ZCR: {f['zcr_mean']:.4f}", "muted"),
             (f"Crest: {f['crest_factor']:.2f} | Peaks: {f['num_peaks']} | Duration: {f['duration_sec']:.2f} s", "muted")])

    def safe(fn):
        def run():
            try: fn()
            except Exception as e: messagebox.showerror("Error", str(e))
        return run

    @safe
    def on_file():
        if not (p := filedialog.askopenfilename(filetypes=[("WAV Audio", "*.wav")])): return
        t0 = time.perf_counter(); raw, fs = load_wav(p); f = extract_features(raw, fs); ev, sim, sc = eng.classify(f)
        fn = os.path.basename(p)
        show(f"File: {fn[:28] + '...' if len(fn) > 30 else fn}", raw, fs, f, ev, sim, time.perf_counter() - t0, sc)

    def on_live():
        live_btn.config(state="disabled", text="Recording..."); ev_v.set("LISTENING..."); sc_v.set("—"); tm_v.set("—")
        def work():
            try:
                record_live_wav(LIVE_WAV, 3, lambda s: root.after(0, lambda r=s: st_v.set(f"Recording... {r}s")))
                t0 = time.perf_counter(); raw, fs = load_wav(LIVE_WAV)
                if not raw or max(abs(x) for x in raw) < 0.002: raise ValueError("No sound detected. Check mic volume.")
                f = extract_features(raw, fs); ev, sim, sc = eng.classify(f); dt = time.perf_counter() - t0
                root.after(0, lambda: (show("[LIVE MIC] 3s", raw, fs, f, ev, sim, dt, sc, "pass"),
                                       live_btn.config(state="normal", text="Live Sound (3s)")))
            except Exception as e:
                msg = str(e)
                root.after(0, lambda: (live_btn.config(state="normal", text="Live Sound (3s)"),
                                       st_v.set("Live failed."), messagebox.showerror("Live Sound Error", msg)))
        threading.Thread(target=work, daemon=True).start()

    @safe
    def on_cal():
        if d := filedialog.askdirectory(title="Select train_data Folder"):
            nc, nf = eng.calibrate(d); st_v.set(f"Calibrated {nc} classes ({nf} files)")
            log([(f"[OK] Calibrated {nc} classes from {nf} WAV files.", "pass")])

    def on_test(noise):
        @safe
        def run():
            if not (d := filedialog.askdirectory(title="Select test_data Folder")): return
            snr = float(snr_v.get()); acc, corr, tot, avg_t, det = eng.evaluate(d, noise, snr)
            lbl = f"Noisy Test ({int(snr)}dB SNR)" if noise else "Clean Unseen Test"
            ev_v.set(f"{acc}% ACC"); sc_v.set(f"{corr}/{tot} Files"); tm_v.set(f"{avg_t} s/file"); st_v.set(f"{lbl} • {acc}%")
            log([(f"=== {lbl} | Accuracy: {acc}% ({corr}/{tot}) | Avg Time: {avg_t}s ===", "info")] +
                [(f"[{'PASS' if ok else 'FAIL'}] {fn:<40} | {act:<14} -> {pred:<14} ({sim}%)", "pass" if ok else "fail") for fn, act, pred, sim, ok in det])
        return run

    hdr = tk.Frame(root, bg=UI["bg"]); hdr.pack(fill="x", padx=20, pady=(14, 6))
    tk.Label(hdr, text="Smart Room Sound Monitor", font=("Segoe UI", 17, "bold"), bg=UI["bg"], fg=UI["fg"]).pack(side="left")
    tk.Label(hdr, textvariable=st_v, font=("Segoe UI", 9), bg=UI["bg"], fg=UI["accent"]).pack(side="right", pady=6)

    ctrl = tk.Frame(root, bg=UI["card"], padx=10, pady=8); ctrl.pack(fill="x", padx=20, pady=4)
    for txt, cmd, col in [("Select WAV File", on_file, "#0284C7"), ("Calibrate (Train)", on_cal, "#475569"),
                          ("Test Clean", on_test(False), "#16A34A"), ("Test With Noise", on_test(True), "#D97706"),
                          ("Live Sound (3s)", on_live, "#DC2626")]:
        live_btn = tk.Button(ctrl, text=txt, command=cmd, bg=col, fg=UI["fg"], relief="flat", font=("Segoe UI", 9, "bold"), padx=11, pady=5, cursor="hand2")
        live_btn.pack(side="left", padx=4)
    ttk.Combobox(ctrl, textvariable=snr_v, values=["10", "15", "20", "30"], width=4, state="readonly").pack(side="right", padx=(4, 2))
    tk.Label(ctrl, text="SNR (dB):", bg=UI["card"], fg=UI["muted"], font=("Segoe UI", 9)).pack(side="right")

    cards = tk.Frame(root, bg=UI["bg"]); cards.pack(fill="x", padx=20, pady=6)
    for title, var, col in [("DETECTED EVENT / RESULT", ev_v, UI["green"]), ("SIMILARITY / MATCH", sc_v, UI["accent"]), ("PROCESSING TIME", tm_v, UI["amber"])]:
        tk.Label(panel(cards, title, side="left", fill="both", expand=True, padx=4), textvariable=var, font=("Segoe UI", 15, "bold"), bg=UI["card"], fg=col).pack(anchor="w", pady=(3, 0))

    vis = tk.Frame(root, bg=UI["bg"]); vis.pack(fill="both", expand=True, padx=20, pady=4)
    wave_c = tk.Canvas(panel(vis, "AUDIO WAVEFORM (TIME DOMAIN)", side="left", fill="both", expand=True, padx=(0, 6)), bg=UI["dark"], height=140, highlightthickness=0)
    wave_c.pack(fill="both", expand=True, pady=(6, 0))
    rc = panel(vis, "CLASS SIMILARITY SCORES", side="right", fill="both", padx=(6, 0)); rc.config(width=340); rc.pack_propagate(False)
    bar_c = tk.Canvas(rc, bg=UI["card"], height=140, highlightthickness=0); bar_c.pack(fill="both", expand=True, pady=(6, 0))

    log_box = tk.Text(panel(root, "ANALYSIS & EVALUATION REPORT", fill="both", expand=True, padx=20, pady=(4, 14)), bg=UI["dark"], fg=UI["fg"], font=("Consolas", 9), height=8, relief="flat", state="disabled", padx=8, pady=6)
    log_box.pack(fill="both", expand=True, pady=(6, 0))
    for tag, col in [("pass", UI["green"]), ("fail", UI["red"]), ("info", UI["accent"]), ("muted", UI["muted"])]:
        log_box.tag_config(tag, foreground=col)
    root.mainloop()


if __name__ == "__main__":
    launch_gui()