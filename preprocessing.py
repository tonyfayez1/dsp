#Author: Habiba Mohammed Metwally (20241700242 - signal preprocessing module
import wave
import struct
import math


def load_wav(filename):
    with wave.open(filename, "rb") as audio:
        channels = audio.getnchannels()
        sample_rate = audio.getframerate()
        width = audio.getsampwidth()
        data = audio.readframes(audio.getnframes())

    if width == 1:
        samples = [(b - 128) / 128.0 for b in data]
    elif width == 2:
        samples = [s / 32768.0 for s in struct.unpack(f"<{len(data) // 2}h", data)]
    elif width == 3:
        samples = [int.from_bytes(data[i:i + 3], "little", signed=True) / 8388608.0 for i in range(0, len(data), 3)]
    elif width == 4:
        samples = [s / 2147483648.0 for s in struct.unpack(f"<{len(data) // 4}i", data)]
    else:
        raise ValueError("Unsupported WAV sample width")

    if channels == 2:
        samples = [(samples[i] + samples[i + 1]) / 2.0 for i in range(0, len(samples), 2)]
    elif channels != 1:
        raise ValueError("Only Mono and Stereo are supported")

    return samples, sample_rate


def remove_dc_offset(signal):
    if not signal:
        return []
    mean_val = sum(signal) / len(signal)
    return [x - mean_val for x in signal]


def normalize_signal(signal):
    if not signal:
        return []
    peak = max(abs(x) for x in signal)
    return [x / peak for x in signal] if peak > 0.0 else signal.copy()


def moving_average_filter(signal, window_size=3):
    n = len(signal)
    if n == 0 or window_size <= 1 or n < window_size:
        return signal.copy()
    if window_size == 3:
        return (
            [(signal[0] + signal[1]) / 2.0]
            + [(signal[i - 1] + signal[i] + signal[i + 1]) / 3.0 for i in range(1, n - 1)]
            + [(signal[-2] + signal[-1]) / 2.0]
        )
    half = window_size // 2
    return [
        sum(signal[max(0, i - half):min(n, i + half + 1)]) / (min(n, i + half + 1) - max(0, i - half))
        for i in range(n)
    ]


def frame_signal(signal, fs, frame_duration=0.025):
    if not signal or fs <= 0:
        return [], 0
    target_len = max(1, int(fs * frame_duration))
    frame_length = 256
    while frame_length * 2 <= target_len:
        frame_length *= 2
    hop_length = max(1, frame_length // 2)
    if len(signal) < frame_length:
        return [signal + [0.0] * (frame_length - len(signal))], hop_length
    frames = [signal[i:i + frame_length] for i in range(0, len(signal) - frame_length + 1, hop_length)]
    return frames, hop_length


def apply_hamming_window(frames):
    if not frames:
        return []
    n = len(frames[0])
    if n <= 1:
        return [f.copy() for f in frames]
    win = [0.54 - 0.46 * math.cos(2.0 * math.pi * i / (n - 1)) for i in range(n)]
    return [[s * w for s, w in zip(frame, win)] for frame in frames]


def preprocess_audio(raw_signal, fs):
    if fs <= 0:
        raise ValueError("Sample rate must be positive")
    if not raw_signal:
        return {"clean_signal": [], "frames": [], "hop_length": 0}
    clean = moving_average_filter(normalize_signal(remove_dc_offset(raw_signal)), window_size=3)
    frames, hop_length = frame_signal(clean, fs)
    return {"clean_signal": clean, "frames": apply_hamming_window(frames), "hop_length": hop_length}
