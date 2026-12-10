# Author: Youssef Ashraf Banias (20241700999) - Radix-2 FFT & Spectral Features
# Author: Youssef Ashraf Banias (20241700999) - Radix-2 FFT & Spectral Features
# Author: Youssef Ashraf Banias (20241700999) - Radix-2 FFT & Spectral Features
import math


def _fft_radix2(samples: list) -> list:
    n = len(samples)
    if n <= 1:
        return [complex(x) for x in samples]

    m = 1
    while m < n:
        m <<= 1
    buf = [complex(x) for x in samples] + [0j] * (m - n)

    j = 0
    for i in range(1, m):
        bit = m >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            buf[i], buf[j] = buf[j], buf[i]

    size = 2
    while size <= m:
        half = size >> 1
        step = -2.0 * math.pi / size
        for k in range(half):
            w = complex(math.cos(step * k), math.sin(step * k))
            for start in range(0, m, size):
                even = buf[start + k]
                t = w * buf[start + k + half]
                buf[start + k] = even + t
                buf[start + k + half] = even - t
        size <<= 1
    return buf


def extract_frequency_features(frames: list, fs: int) -> dict:
    empty = {"dominant_freq": 0.0, "spectral_centroid": 0.0, "high_low_ratio": 0.0, "freq_stability": 0.0}
    if not frames or fs <= 0:
        return empty

    energies = [sum(x * x for x in f) for f in frames]
    max_e = max(energies, default=0.0)
    if max_e <= 0.0:
        return empty

    active = [f for f, e in zip(frames, energies) if e >= 0.05 * max_e] or frames
    if len(active) > 200:
        step = len(active) / 200.0
        active = [active[int(i * step)] for i in range(200)]

    dom_freqs = []
    cent_num = cent_den = high_e = low_e = 0.0

    for frame in active:
        if not frame:
            continue
        spec = _fft_radix2(frame)
        n_fft = len(spec)
        half = n_fft // 2
        if half <= 1:
            continue

        min_idx = max(1, int(50.0 * n_fft / fs))
        if min_idx >= half:
            min_idx = 1

        max_mag, dom_idx = -1.0, min_idx
        for idx in range(min_idx, half):
            mag = abs(spec[idx])
            freq = idx * fs / n_fft
            if mag > max_mag:
                max_mag, dom_idx = mag, idx
            cent_num += freq * mag
            cent_den += mag
            if freq >= 2000.0:
                high_e += mag * mag
            else:
                low_e += mag * mag

        dom_freqs.append(dom_idx * fs / n_fft)

    if not dom_freqs:
        return empty

    dom_mean = sum(dom_freqs) / len(dom_freqs)
    centroid = cent_num / cent_den if cent_den > 0.0 else 0.0
    hl_ratio = high_e / low_e if low_e > 0.0 else high_e

    if len(dom_freqs) > 1 and dom_mean > 0.0:
        std = math.sqrt(sum((f - dom_mean) ** 2 for f in dom_freqs) / len(dom_freqs))
        stability = 1.0 / (1.0 + std / dom_mean)
    else:
        stability = 1.0

    return {
        "dominant_freq": float(dom_mean),
        "spectral_centroid": float(centroid),
        "high_low_ratio": float(hl_ratio),
        "freq_stability": float(max(0.0, min(1.0, stability))),
    }
