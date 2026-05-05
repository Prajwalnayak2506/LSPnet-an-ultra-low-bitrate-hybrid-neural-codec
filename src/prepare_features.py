"""
Per-file feature + audio extraction.

Runs Codec2's `c2sim --rate 1200 --dump` to obtain the dequantised LSPs,
pitch, voicing, and harmonic amplitudes that the 1.2 kbps decoder would
see.  We pair these features with the *same* audio used to produce them
so that audio chunk i corresponds exactly to feature chunk i (this was
broken in the previous implementation).

Features per 10 ms frame (13 total):
   10 LSPs  +  pitch (Wo)  +  log10(sum amp^2)  +  voicing flag
"""

import os
import subprocess
import tempfile
from pathlib import Path
import shutil
import numpy as np
import librosa


SAMPLE_RATE = 8000
FRAME_SIZE = 80          # 10 ms
FRAMES_PER_CHUNK = 15    # 150 ms = 1200 samples
SAMPLES_PER_CHUNK = FRAME_SIZE * FRAMES_PER_CHUNK
NUM_FEATURES = 13


def extract_features_and_audio(wav_path: str, c2sim_path: str, work_dir: str = None):
    """
    Returns (audio, features) where:
      audio    : float32 mono [N*80]    in [-1, 1]
      features : float32     [N, 13]
    Both are truncated to the same number of 10 ms frames.

    Returns (None, None) on any failure so the caller can skip the file.
    """
    os.makedirs("./local_temp", exist_ok=True)
    work_dir = work_dir or tempfile.mkdtemp(prefix="lspnet_", dir="./local_temp")
    
    raw_path = os.path.join(work_dir, "input.raw")
    dump_prefix = os.path.join(work_dir, "dump")
    lsp_txt = dump_prefix + "_lsp_.txt"
    qmodel_txt = dump_prefix + "_qmodel.txt"

    try:
        # 1) Load + resample to 8 kHz mono, peak-normalise
        y, _ = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
        if y.size < FRAME_SIZE * 2:
            return None, None
        peak = np.max(np.abs(y))
        if peak < 1e-4:
            return None, None
        y = (y / peak).astype(np.float32)

        # 2) Write 16-bit PCM raw for c2sim
        pcm = np.clip(y, -1.0, 1.0)
        pcm_int = (pcm * 32767.0).astype(np.int16)
        pcm_int.tofile(raw_path)

        # 3) Run c2sim with dump in the 1.2 kbps mode
        # /dev/null is fine on Linux; on Windows users would need NUL.
        cmd = [
            c2sim_path,
            raw_path,
            "--rate", "1200",
            "--dump", dump_prefix,
            "-o", "/dev/null",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode != 0 or not (os.path.exists(lsp_txt) and os.path.exists(qmodel_txt)):
            return None, None

        # 4) Parse dump files
        lsps = np.loadtxt(lsp_txt)
        qmodel = np.loadtxt(qmodel_txt)
        if lsps.ndim == 1:
            lsps = lsps.reshape(1, -1)
        if qmodel.ndim == 1:
            qmodel = qmodel.reshape(1, -1)

        # Align row counts: c2sim sometimes emits one fewer row in qmodel
        N = min(lsps.shape[0], qmodel.shape[0])
        lsps = lsps[:N, :10]                                    # 10 LSPs
        pitch = qmodel[:N, 0:1].astype(np.float32)              # Wo
        voicing = qmodel[:N, -1:].astype(np.float32)            # 0 or 1
        amps = qmodel[:N, 2:-1]                                 # harmonic amplitudes
        log_e = np.log10(np.sum(amps ** 2, axis=1) + 1e-7).reshape(-1, 1).astype(np.float32)

        features = np.hstack([lsps, pitch, log_e, voicing]).astype(np.float32)  # [N, 13]
        assert features.shape[1] == NUM_FEATURES, features.shape

        # 5) Truncate audio to exactly N * 80 samples (same span as features)
        n_samples = N * FRAME_SIZE
        if y.size < n_samples:
            # pad with zeros (rare: short tail of last frame)
            y = np.concatenate([y, np.zeros(n_samples - y.size, dtype=np.float32)])
        audio = y[:n_samples].astype(np.float32)

        return audio, features

    finally:
        # Clean up temp files
        if work_dir and os.path.exists(work_dir):
            shutil.rmtree(work_dir, ignore_errors=True)


def chunk_aligned(audio: np.ndarray, features: np.ndarray):
    """
    Split a single utterance into 150 ms chunks, dropping any tail < 150 ms.
    Returns (audio_chunks [M, 1200], feature_chunks [M, 15, 13]).
    """
    n_frames = features.shape[0]
    n_chunks = n_frames // FRAMES_PER_CHUNK
    if n_chunks == 0:
        return None, None

    audio = audio[: n_chunks * SAMPLES_PER_CHUNK]
    features = features[: n_chunks * FRAMES_PER_CHUNK]

    audio_chunks = audio.reshape(n_chunks, SAMPLES_PER_CHUNK)
    feature_chunks = features.reshape(n_chunks, FRAMES_PER_CHUNK, NUM_FEATURES)
    return audio_chunks.astype(np.float32), feature_chunks.astype(np.float32)


# Standalone CLI test
if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print("Usage: python prepare_features.py <wav> <c2sim_path>")
        sys.exit(1)
    wav, c2 = sys.argv[1], sys.argv[2]
    a, f = extract_features_and_audio(wav, c2)
    if a is None:
        print("FAILED")
    else:
        ac, fc = chunk_aligned(a, f)
        print(f"audio={a.shape}  features={f.shape}  chunks={None if ac is None else ac.shape}")
