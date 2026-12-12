# Author: Bishoy Emad Gamal (20241700196) - Temporal Rhythm & Peak Analyzer
import statistics


def extract_temporal_features(frame_energies: list, fs: int, hop_length: int) -> dict:
    empty = {
        "num_peaks": 0, "duration_sec": 0.0, "avg_ioi_sec": 0.0,
        "median_ioi_sec": 0.0, "ioi_variance": 0.0, "peak_rate": 0.0, "active_ratio": 0.0,
    }
    if not frame_energies or fs <= 0 or hop_length <= 0:
        return empty

    frame_time = hop_length / float(fs)
    n = len(frame_energies)
    if n >= 3:
        smoothed = (
            [frame_energies[0]]
            + [(frame_energies[i - 1] + frame_energies[i] + frame_energies[i + 1]) / 3.0 for i in range(1, n - 1)]
            + [frame_energies[-1]]
        )
    else:
        smoothed = frame_energies[:]

    max_energy = max(smoothed)
    if max_energy <= 0.0:
        return empty

    active_idx = [i for i, e in enumerate(smoothed) if e >= 0.1 * max_energy]
    span = active_idx[-1] - active_idx[0] + 1
    duration_sec = span * frame_time
    active_ratio = len(active_idx) / float(span)

    peak_thresh = 0.25 * max_energy
    min_gap = max(1, int(0.12 / frame_time))
    peaks, dipped, last_val = [], True, 0.0

    for i in range(1, n - 1):
        curr = smoothed[i]
        if peaks and curr < 0.55 * last_val:
            dipped = True
        if curr >= peak_thresh and curr > smoothed[i - 1] and curr >= smoothed[i + 1]:
            if not peaks or ((i - peaks[-1]) >= min_gap and dipped):
                peaks.append(i)
                dipped, last_val = False, curr

    if not peaks:
        peaks = [smoothed.index(max_energy)]

    num_peaks = len(peaks)
    peak_rate = num_peaks / duration_sec if duration_sec > 0.0 else 0.0
    iois = [(peaks[i] - peaks[i - 1]) * frame_time for i in range(1, num_peaks)]

    return {
        "num_peaks": int(num_peaks),
        "duration_sec": float(duration_sec),
        "avg_ioi_sec": float(statistics.mean(iois)) if iois else 0.0,
        "median_ioi_sec": float(statistics.median(iois)) if iois else 0.0,
        "ioi_variance": float(statistics.pvariance(iois)) if iois else 0.0,
        "peak_rate": float(peak_rate),
        "active_ratio": float(active_ratio),
    }
