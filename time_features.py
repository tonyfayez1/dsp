# Author: Habiba Sherif Abdelmonem (20241701053) - Time-Domain Feature Extraction
import math


def compute_rms(samples):
    if not samples:
        return 0.0
    return math.sqrt(sum(x * x for x in samples) / len(samples))


def frame_rms_values(frames):
    return [compute_rms(frame) for frame in frames]


def _zero_crossing_rate(frame):
    if len(frame) < 2:
        return 0.0
    crossings = 0
    for i in range(1, len(frame)):
        if (frame[i - 1] >= 0.0) != (frame[i] >= 0.0):
            crossings += 1
    return crossings / (len(frame) - 1)


def extract_time_features(frames: list, clean_signal: list) -> dict:
    frame_energies = [sum(s * s for s in frame) for frame in frames]
    frame_rms = frame_rms_values(frames)

    if frame_energies:
        max_energy = max(frame_energies)
        active_thresh = 0.05 * max_energy
        active_indices = [i for i, e in enumerate(frame_energies) if e >= active_thresh]
        if not active_indices:
            active_indices = list(range(len(frame_energies)))

        energy_mean = sum(frame_energies[i] for i in active_indices) / len(active_indices)
        rms_mean = sum(frame_rms[i] for i in active_indices) / len(active_indices)
        zcr_mean = sum(_zero_crossing_rate(frames[i]) for i in active_indices) / len(active_indices)
    else:
        energy_mean = 0.0
        rms_mean = 0.0
        zcr_mean = 0.0

    crest_factor = 0.0
    if clean_signal:
        chunk_size = len(frames[0]) if (frames and frames[0]) else 512
        chunks = [clean_signal[i:i + chunk_size] for i in range(0, len(clean_signal), chunk_size)]
        chunk_energies = [sum(x * x for x in c) for c in chunks]
        max_chunk_e = max(chunk_energies) if chunk_energies else 0.0

        active_samples = []
        for c, e in zip(chunks, chunk_energies):
            if e >= 0.05 * max_chunk_e:
                active_samples.extend(c)

        samples_for_crest = active_samples if active_samples else clean_signal
        peak = max(abs(x) for x in samples_for_crest)
        rms = compute_rms(samples_for_crest)
        if rms > 1e-12:
            crest_factor = peak / rms

    return {
        "frame_energies": frame_energies,
        "frame_rms": frame_rms,
        "rms_mean": float(rms_mean),
        "energy_mean": float(energy_mean),
        "zcr_mean": float(zcr_mean),
        "crest_factor": float(crest_factor),
    }
