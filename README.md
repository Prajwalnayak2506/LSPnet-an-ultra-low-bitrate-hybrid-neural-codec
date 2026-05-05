# LSPnet: A Hybrid Parametric-Neural Speech Codec at 1.2 kbps

**EE679 Speech Processing — Course Project**  
**Indian Institute of Technology Bombay, Department of Electrical Engineering**  
**Author : Prajwal Nayak - prajwal.nayak.ee.iitb [at] gmail [dot] com**
---

## What is LSPnet?

LSPnet is a hybrid speech codec that operates at exactly **1.2 kbps**. It uses the classical **Codec2** parametric encoder (48 bits per 40 ms frame at 8 kHz) as a fixed front-end, and replaces Codec2's robotic parametric decoder with a compact **dual-rate autoregressive neural network** (~896k parameters) that synthesises perceptually natural speech directly from the quantised encoder parameters (LSPs, pitch, energy, voicing flag).

The model is inspired by the paper:
> B. Zhang, I. McLoughlin, X. Miao, and A. S. Madhukumar, *"LSPnet: an ultra-low bitrate hybrid neural codec,"* Interspeech 2025.

---

## Repository Structure

```
EE679_project/
├── codec2/                      # Codec2 C source (LGPL 2.1) — used as-is for encoding
│   ├── src/                     # C source files (c2sim, c2enc, etc.)
│   ├── build/                   # CMake build output (binaries here after building)
│   ├── CMakeLists.txt
│   └── ...
│
├── src/                         # Our PyTorch implementation
│   ├── model.py                 # LSPnet architecture (dual-rate GRU decoder)
│   ├── train.py                 # Training loop (joint STFT + CE loss)
│   ├── infer.py                 # Inference — generates .wav from feature .npy
│   ├── server_e2e.py            # End-to-end demo: WAV → bitstream → WAV
│   ├── prepare_data.py          # Walks dataset, saves aligned audio+feature shards
│   ├── prepare_features.py      # Per-file feature extraction via c2sim
│   ├── evaluate.py              # PESQ-NB and STOI evaluation
│   ├── plot.py / loss_curve.py  # Training loss visualisation
│   ├── ckpt/                    # Saved model checkpoints (best.pt, last.pt)
│   └── data/                    # .npy data shards — NOT committed (see below)
│
├── requirements.txt
└── README.md
```

> **Note:** The `src/data/` folder (training shards) and the LibriTTS dataset are **not included** in this repository due to size. See the [Training Data](#training-data) section below.

---

## Setup

### 1. Python dependencies

```bash
pip install -r requirements.txt
```

### 2. Build Codec2

You need CMake and a C compiler (GCC/Clang).

```bash
cd codec2
mkdir -p build && cd build
cmake ..
make -j$(nproc)
cd ../..
```

After this, the two binaries you need are:
- `codec2/build/src/c2sim` — runs the Codec2 encoder internally and dumps dequantised features
- `codec2/build/src/c2enc` — encodes raw PCM to a 1.2 kbps bitstream file

---

## Training Data

We trained on **LibriTTS train-clean-100** (~55 hours of clean English speech).

### Download

```bash
# Option 1: Direct download (~6.3 GB)
wget https://www.openslr.org/resources/60/train-clean-100.tar.gz
tar -xzf train-clean-100.tar.gz

# Option 2: HuggingFace datasets
python -c "
from datasets import load_dataset
ds = load_dataset('openslr/librispeech_asr', 'clean', split='train.100')
"
```

The dataset homepage is: https://www.openslr.org/60/

---

## Full Pipeline

### Step 1 — Prepare data (one-off, ~2–4 hours on train-clean-100)

This script walks the LibriTTS folder, runs `c2sim` on every WAV file, and saves **aligned** audio + feature shards as `.npy` files. Audio chunk `i` and feature chunk `i` in any given shard always correspond to the same 150 ms window of speech.

```bash
python src/prepare_data.py \
  --libri-root /path/to/LibriTTS/train-clean-100 \
  --c2sim      ./codec2/build/src/c2sim \
  --out-dir    ./src/data \
  --val-frac   0.02
```

**Output files in `src/data/`:**
- `train_audio_part{k}.npy` — shape `[M, 1200]` float32
- `train_feature_part{k}.npy` — shape `[M, 15, 13]` float32
- `val_audio_part{k}.npy`, `val_feature_part{k}.npy`
- `feature_stats.npz` — per-feature mean and std (used for normalisation)
- `manifest.txt` — chunk counts

### Step 2 — Train

```bash
python src/train.py \
  --data-dir   ./src/data \
  --ckpt-dir   ./src/ckpt \
  --batch-size 64 \
  --epochs     50 \
  --lr         1e-3 \
  --alpha      0.5 \
  --mu-noise   3 \
  --amp                  # recommended on GPU; remove on CPU
```

Optional flags:
- `--resume ./src/ckpt/last.pt` — resume from a previous checkpoint
- `--num-workers 4` — dataloader workers (reduce if RAM is limited)

Checkpoints are saved to `src/ckpt/best.pt` (best validation loss) and `src/ckpt/last.pt`.

**Training dynamics:** Use `python src/plot.py` or `python src/loss_curve.py` to visualise the loss curve after training.

### Step 3 — Inference (from feature file)

Generate audio from a pre-extracted feature shard:

```bash
python src/infer.py \
  --ckpt     ./src/ckpt/best.pt \
  --features ./src/data/val_feature_part0.npy \
  --out      ./src/output_reconstructed.wav \
  --n-chunks 20 \
  --sampling argmax
```

- `--sampling argmax` — deterministic (greedy) decoding
- `--sampling categorical --temperature 0.9` — stochastic sampling

### Step 4 — End-to-end demo

Full pipeline: **WAV → Codec2 1.2 kbps bitstream → LSPnet → WAV**

```bash
python src/server_e2e.py \
  --ckpt       ./src/ckpt/best.pt \
  --c2enc      ./codec2/build/src/c2enc \
  --c2sim      ./codec2/build/src/c2sim \
  --input-wav  ./src/input.wav \
  --output-wav ./src/reconstructed.wav \
  --bitfile    ./src/encoded.bit
```

The script prints the real-time factor (RTF) and the bitstream file size. Expected bitstream size: `duration_seconds × 150 bytes` (= 1200 bits/s).

### Step 5 — Evaluate

```bash
python src/evaluate.py
```

Reports **PESQ-NB** (narrowband, 8 kHz) and **STOI** against a reference WAV.

---

## Model Architecture

The LSPnet decoder has two coupled sub-networks:

| Sub-network | Rate | Components |
|---|---|---|
| Frame-level (slow) | 100 Hz | Conv1D → Conv1D → residual → FC → FC → upsample ×80 |
| Sample-level (fast) | 8 kHz | Embedding(256→128) → GRU_A(384) → GRU_B(16) → FC → FC → softmax(256) |

The network predicts the **μ-law class** (256 categories) of the next audio sample directly — no LPC residual, no explicit synthesis filter. Total parameters: ~896k.

**Loss:** Joint STFT (magnitude + phase) and cross-entropy, weighted equally (`α = 0.5`).

---

## Results

After 50 epochs on LibriTTS train-clean-100, evaluated on TIMIT test sentences (8 kHz, narrowband):

| Metric | Value |
|--------|-------|
| PESQ-NB | ~1.318 |
| STOI | ~0.636 |

---

## Codec2 — Third-Party Dependency

The `codec2/` directory contains the **Codec2** library by David Rowe, licensed under the **GNU Lesser General Public License v2.1 (LGPL-2.1)**. It is included here unmodified for reproducibility.

- Original repository: https://github.com/drowe67/codec2
- License: `codec2/COPYING`

Our neural decoder (`src/`) is our own work and is released under the **MIT License**. The LGPL-2.1 terms of Codec2 apply only to the `codec2/` directory.

---

## License

- `codec2/` — LGPL 2.1 (David Rowe et al.). See `codec2/COPYING`.
- `src/` — MIT License (this project's authors).

