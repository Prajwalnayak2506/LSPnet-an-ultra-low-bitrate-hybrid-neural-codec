"""
Walks the LibriTTS folder, runs the (audio, features) extractor on every
.wav, and saves *paired* npy batches.  Audio chunk i and feature chunk i
in batch k always correspond to the same 150 ms window of speech (this
was broken in the previous data pipeline).

Outputs:
    <out_dir>/train_audio_part{k}.npy      [M, 1200]
    <out_dir>/train_feature_part{k}.npy    [M, 15, 13]
    <out_dir>/val_audio_part{k}.npy        [M, 1200]
    <out_dir>/val_feature_part{k}.npy      [M, 15, 13]
    <out_dir>/feature_stats.npz            mean/std for normalisation
    <out_dir>/manifest.txt                 per-batch counts
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
from prepare_features import (
    extract_features_and_audio,
    chunk_aligned,
    FRAMES_PER_CHUNK,
    SAMPLES_PER_CHUNK,
    NUM_FEATURES,
)


def collect_wavs(libri_root: str):
    wavs = []
    for dirpath, _, filenames in os.walk(libri_root):
        for fn in filenames:
            if fn.endswith(".wav"):
                wavs.append(os.path.join(dirpath, fn))
    wavs.sort()  # deterministic order
    return wavs


def save_batch(out_dir: str, split: str, idx: int, audio_buf, feat_buf):
    a = np.concatenate(audio_buf, axis=0)
    f = np.concatenate(feat_buf, axis=0)
    np.save(os.path.join(out_dir, f"{split}_audio_part{idx}.npy"), a)
    np.save(os.path.join(out_dir, f"{split}_feature_part{idx}.npy"), f)
    return a.shape[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--libri-root", required=True,
                    help="Path to LibriTTS train-clean-100 directory")
    ap.add_argument("--c2sim", required=True,
                    help="Path to codec2 c2sim binary")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--val-frac", type=float, default=0.02,
                    help="Fraction of FILES (not chunks) held out for validation")
    ap.add_argument("--chunks-per-batch", type=int, default=200_000,
                    help="Save a new .npy every this many chunks")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    wavs = collect_wavs(args.libri_root)
    if not wavs:
        print(f"No .wav files under {args.libri_root}", file=sys.stderr)
        sys.exit(1)

    rng = np.random.default_rng(0)
    is_val = rng.random(len(wavs)) < args.val_frac

    print(f"[prepare_data] {len(wavs)} files, ~{is_val.sum()} held out for val.", flush=True)

    buffers = {
        "train": ([], [], 0),  # (audio_chunks, feat_chunks, batch_idx)
        "val":   ([], [], 0),
    }
    counts = {"train": 0, "val": 0}

    # For computing global feature stats on training set only
    feat_sum = np.zeros(NUM_FEATURES, dtype=np.float64)
    feat_sum_sq = np.zeros(NUM_FEATURES, dtype=np.float64)
    feat_count = 0

    t0 = time.time()
    for i, wav in enumerate(wavs):
        try:
            audio, feats = extract_features_and_audio(wav, args.c2sim)
            if audio is None:
                continue
            ac, fc = chunk_aligned(audio, feats)
            if ac is None:
                continue
        except Exception as e:
            print(f"  skip {wav}: {e}", flush=True)
            continue

        split = "val" if is_val[i] else "train"
        a_buf, f_buf, batch_idx = buffers[split]
        a_buf.append(ac)
        f_buf.append(fc)

        if split == "train":
            flat = fc.reshape(-1, NUM_FEATURES).astype(np.float64)
            feat_sum += flat.sum(axis=0)
            feat_sum_sq += (flat ** 2).sum(axis=0)
            feat_count += flat.shape[0]

        # Total chunks currently buffered
        total = sum(b.shape[0] for b in a_buf)
        if total >= args.chunks_per_batch:
            n = save_batch(args.out_dir, split, batch_idx, a_buf, f_buf)
            counts[split] += n
            print(f"  saved {split} batch {batch_idx} ({n} chunks)", flush=True)
            buffers[split] = ([], [], batch_idx + 1)

        if (i + 1) % 500 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (len(wavs) - i - 1) / max(rate, 1e-6) / 60
            print(f"  [{i+1}/{len(wavs)}]  {rate:.1f} files/s  ETA {eta:.1f} min  "
                  f"train={counts['train']}  val={counts['val']}",
                  flush=True)

    # Flush any remaining
    for split in ("train", "val"):
        a_buf, f_buf, batch_idx = buffers[split]
        if a_buf:
            n = save_batch(args.out_dir, split, batch_idx, a_buf, f_buf)
            counts[split] += n
            print(f"  saved final {split} batch {batch_idx} ({n} chunks)", flush=True)

    # Save feature normalisation stats (mean, std) computed on training set
    if feat_count > 0:
        mean = (feat_sum / feat_count).astype(np.float32)
        var = (feat_sum_sq / feat_count) - mean.astype(np.float64) ** 2
        std = np.sqrt(np.maximum(var, 1e-8)).astype(np.float32)
        np.savez(os.path.join(args.out_dir, "feature_stats.npz"),
                 mean=mean, std=std, count=feat_count)
        print(f"[prepare_data] feature stats saved (n={feat_count})")
        print(f"   mean = {np.round(mean, 4)}")
        print(f"   std  = {np.round(std, 4)}")

    with open(os.path.join(args.out_dir, "manifest.txt"), "w") as fh:
        fh.write(f"train_chunks={counts['train']}\n")
        fh.write(f"val_chunks={counts['val']}\n")
        fh.write(f"chunk_samples={SAMPLES_PER_CHUNK}\n")
        fh.write(f"chunk_frames={FRAMES_PER_CHUNK}\n")
        fh.write(f"num_features={NUM_FEATURES}\n")

    print(f"[prepare_data] done. train={counts['train']} chunks, "
          f"val={counts['val']} chunks", flush=True)


if __name__ == "__main__":
    main()
