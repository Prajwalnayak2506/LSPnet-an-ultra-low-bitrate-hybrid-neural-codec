"""
End-to-end demo:  WAV in  ->  Codec2 1.2 kbps bitstream  ->  LSPnet decode  ->  WAV out.

Uses two Codec2 binaries:
   c2enc  : encodes 8 kHz raw PCM to a packed bitstream (the 1.2 kbps file)
   c2sim  : runs the same encoder internally and *dumps* dequantised
            features that LSPnet consumes
The bitstream is what would actually be transmitted at 1.2 kbps; the
features come from the *same* quantiser inside c2sim.  That keeps the
encoder/decoder consistent.
"""

import argparse
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

from model import LSPnet, mu_law_decode, FRAME_SIZE, SAMPLE_RATE
from prepare_features import extract_features_and_audio


def encode_to_bitstream(wav_path, c2enc_path, out_bit, work_dir):
    """Use Codec2's c2enc to produce the actual 1.2 kbps bitstream file."""
    raw = os.path.join(work_dir, "in.raw")
    # Use ffmpeg to convert to 8 kHz s16le mono raw PCM
    subprocess.run(
        ["ffmpeg", "-y", "-i", wav_path,
         "-f", "s16le", "-acodec", "pcm_s16le",
         "-ar", str(SAMPLE_RATE), "-ac", "1", raw],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [c2enc_path, "1200", raw, out_bit],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return out_bit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input-wav", required=True)
    ap.add_argument("--output-wav", default="output.wav")
    ap.add_argument("--c2enc", required=True, help="Path to codec2 c2enc binary")
    ap.add_argument("--c2sim", required=True, help="Path to codec2 c2sim binary")
    ap.add_argument("--bitfile", default=None,
                    help="Where to write the 1.2 kbps bitstream (optional)")
    ap.add_argument("--sampling", choices=["argmax", "categorical"], default="argmax")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[e2e] device={device}", flush=True)

    work_dir = tempfile.mkdtemp(prefix="lspnet_e2e_")
    bit_path = args.bitfile or os.path.join(work_dir, "encoded.bit")

    # ---- 1) Real Codec2 encoder: WAV -> 1.2 kbps bitstream ----
    print(f"[e2e] encoding {args.input_wav} -> {bit_path}  (1.2 kbps)", flush=True)
    encode_to_bitstream(args.input_wav, args.c2enc, bit_path, work_dir)
    bit_bytes = os.path.getsize(bit_path)
    print(f"[e2e]   bitstream size: {bit_bytes} bytes", flush=True)

    # ---- 2) Get the dequantised features that the bitstream represents ----
    # c2sim --rate 1200 runs the same quantiser on the same input and dumps
    # the same dequantised features the receiver would reconstruct from the
    # 48-bits-per-40-ms transmission.
    print("[e2e] extracting features (c2sim --rate 1200 --dump)", flush=True)
    audio_ref, feats = extract_features_and_audio(args.input_wav, args.c2sim, work_dir)
    if feats is None:
        raise SystemExit("Codec2 feature extraction failed.")
    print(f"[e2e]   features: {feats.shape}", flush=True)

    # ---- 3) Load LSPnet decoder ----
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = LSPnet().to(device)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    model.eval()
    feat_mean = torch.from_numpy(ckpt["feat_mean"]).to(device)
    feat_std  = torch.from_numpy(ckpt["feat_std"]).to(device)

    feats_t = torch.from_numpy(feats).to(device)
    feats_t = (feats_t - feat_mean) / feat_std
    feats_t = feats_t.unsqueeze(0)              # [1, T_frames, 13]

    T_samples = feats_t.shape[1] * FRAME_SIZE
    print(f"[e2e] decoding {T_samples} samples ({T_samples/SAMPLE_RATE:.2f}s)", flush=True)

    t0 = time.time()
    classes = model.generate(feats_t, sampling=args.sampling)
    elapsed = time.time() - t0
    rtf = elapsed / (T_samples / SAMPLE_RATE)
    print(f"[e2e]   synth in {elapsed:.2f}s, RTF={rtf:.2f}", flush=True)

    audio = mu_law_decode(classes).cpu().numpy()
    pcm_int = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    wavfile.write(args.output_wav, SAMPLE_RATE, pcm_int)
    print(f"[e2e] wrote {args.output_wav}", flush=True)


if __name__ == "__main__":
    main()
