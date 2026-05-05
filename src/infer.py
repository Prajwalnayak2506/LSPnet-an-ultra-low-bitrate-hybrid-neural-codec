"""
Streaming inference for LSPnet.

Loads a trained checkpoint and a single feature .npy (e.g. one chunk
extracted by prepare_features.py), generates audio sample-by-sample,
and writes a WAV file.
"""

import argparse
import os
import time

import numpy as np
import torch
from scipy.io import wavfile

from model import LSPnet, mu_law_decode, FRAME_SIZE, SAMPLE_RATE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--features", required=True,
                    help=".npy file of shape [N_chunks, 15, 13] OR [T_frames, 13]")
    ap.add_argument("--out", default="output.wav")
    ap.add_argument("--n-chunks", type=int, default=3,
                    help="If features file is chunked, how many to concatenate")
    ap.add_argument("--sampling", choices=["argmax", "categorical"], default="argmax")
    ap.add_argument("--temperature", type=float, default=1.0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[infer] device={device}", flush=True)

    # ---- Load checkpoint ----
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = LSPnet().to(device)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    model.eval()
    feat_mean = torch.from_numpy(ckpt["feat_mean"]).to(device)
    feat_std  = torch.from_numpy(ckpt["feat_std"]).to(device)

    # ---- Load features ----
    feats = np.load(args.features)
    if feats.ndim == 3:                      # chunked
        feats = feats[: args.n_chunks].reshape(-1, feats.shape[-1])
    feats_t = torch.from_numpy(feats.astype(np.float32)).to(device)
    feats_t = (feats_t - feat_mean) / feat_std
    feats_t = feats_t.unsqueeze(0)           # [1, T_frames, 13]
    T_samples = feats_t.shape[1] * FRAME_SIZE
    print(f"[infer] generating {T_samples} samples ({T_samples/SAMPLE_RATE:.2f} s)", flush=True)

    # ---- Generate ----
    t0 = time.time()
    classes = model.generate(
        feats_t, sampling=args.sampling, temperature=args.temperature,
    )
    elapsed = time.time() - t0
    rtf = elapsed / (T_samples / SAMPLE_RATE)
    print(f"[infer] synth done in {elapsed:.2f}s  (RTF={rtf:.2f})", flush=True)

    # ---- mu-law -> PCM ----
    audio = mu_law_decode(classes).cpu().numpy()
    pcm = np.clip(audio, -1.0, 1.0)
    pcm_int = (pcm * 32767.0).astype(np.int16)
    wavfile.write(args.out, SAMPLE_RATE, pcm_int)
    print(f"[infer] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
