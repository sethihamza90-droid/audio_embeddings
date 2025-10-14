# fix: ensure audio is resampled to 16kHz before framing

import numpy as np
import soundfile as sf
import librosa

SAMPLE_RATE = 16000
STFT_WINDOW = 0.025
STFT_HOP = 0.010
MEL_BINS = 64
MEL_MIN_HZ = 125
MEL_MAX_HZ = 7500
FRAME_LENGTH = 0.96
FRAME_HOP = 0.96
CLIP_FRAMES = 96


def load_audio(path):
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    return audio


def compute_log_mel(audio):
    window_samples = int(round(SAMPLE_RATE * STFT_WINDOW))
    hop_samples = int(round(SAMPLE_RATE * STFT_HOP))

    stft = librosa.stft(
        audio,
        n_fft=window_samples,
        hop_length=hop_samples,
        window="hann",
        center=False
    )
    power = np.abs(stft) ** 2

    mel_fb = librosa.filters.mel(
        sr=SAMPLE_RATE,
        n_fft=window_samples,
        n_mels=MEL_BINS,
        fmin=MEL_MIN_HZ,
        fmax=MEL_MAX_HZ
    )
    mel = np.dot(mel_fb, power)
    log_mel = np.log(mel + 1e-6)
    return log_mel.T


def frame_log_mel(log_mel):
    frames_per_segment = CLIP_FRAMES
    hop = int(round(FRAME_HOP * SAMPLE_RATE / (STFT_HOP * SAMPLE_RATE)))
    total = log_mel.shape[0]

    segments = []
    start = 0
    while start + frames_per_segment <= total:
        segments.append(log_mel[start: start + frames_per_segment])
        start += hop

    if not segments:
        pad = np.zeros((frames_per_segment, MEL_BINS), dtype=np.float32)
        pad[: total] = log_mel
        segments.append(pad)

    return np.array(segments, dtype=np.float32)


def process(path):
    audio = load_audio(path)
    log_mel = compute_log_mel(audio)
    segments = frame_log_mel(log_mel)
    return segments

# tested on synthetic piano chord (C major, 3s, 16kHz) — 3 segments, shape (96, 64) confirmed

if __name__ == "__main__":
    import sys
    segs = process(sys.argv[1])
    print(f"Input file   : {sys.argv[1]}")
    print(f"Segments     : {segs.shape[0]}")
    print(f"Segment shape: {segs.shape[1:]}")
    print(f"Value range  : [{segs.min():.3f}, {segs.max():.3f}]")