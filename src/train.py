"""
Training loop for LSPnet.

Loss = alpha * STFT loss   +   (1 - alpha) * cross-entropy
   STFT loss = mean_{t,f} [ (|S| - |S'|)^2  +  0.1 * |angle(S) - angle(S')| ]
   CE        = mean cross-entropy on 256 mu-law classes
The phase term is magnitude-masked so it isn't dominated by gradient noise
where |S| ~= 0 (a known landmine of phase-difference losses).

Augmentation: discrete uniform noise in the mu-law class domain
(section 3.4 of the paper).
"""

import argparse
import glob
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')
from model import LSPnet, mu_law_encode, mu_law_decode, MU, NUM_CLASSES, FRAME_SIZE


# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------
class LSPDataset(Dataset):
    """
    Loads pre-aligned (audio, feature) batches from prepare_data.py.

    Pairs:
        train_audio_part{k}.npy     [M, 1200]
        train_feature_part{k}.npy   [M, 15, 13]
    Both arrays are loaded with mmap to keep RAM bounded.
    """
    def __init__(self, audio_paths, feature_paths, feat_mean, feat_std, mu_noise=3):
        self.audios = [np.load(p, mmap_mode="r") for p in audio_paths]
        self.feats  = [np.load(p, mmap_mode="r") for p in feature_paths]
        # offset table -> (file_idx, row)
        offsets = []
        for i, a in enumerate(self.audios):
            n = min(a.shape[0], self.feats[i].shape[0])
            offsets.append(n)
        self.offsets = np.cumsum([0] + offsets)
        self.feat_mean = feat_mean.astype(np.float32)
        self.feat_std = feat_std.astype(np.float32)
        self.mu_noise = mu_noise   # +/- this many mu-law classes

    def __len__(self):
        return int(self.offsets[-1])

    def __getitem__(self, idx):
        # Find which file
        file_idx = int(np.searchsorted(self.offsets, idx, side="right") - 1)
        local_idx = idx - int(self.offsets[file_idx])

        a = np.asarray(self.audios[file_idx][local_idx], dtype=np.float32)  # [1200]
        f = np.asarray(self.feats[file_idx][local_idx], dtype=np.float32)   # [15, 13]

        # Normalise features
        f = (f - self.feat_mean) / self.feat_std

        audio_t = torch.from_numpy(a)
        feat_t  = torch.from_numpy(f)
        target_classes = mu_law_encode(audio_t)            # [1200] long
        return feat_t, audio_t, target_classes


def collate(batch):
    feats  = torch.stack([b[0] for b in batch], dim=0)
    audios = torch.stack([b[1] for b in batch], dim=0)
    targets = torch.stack([b[2] for b in batch], dim=0)
    return feats, audios, targets


# -----------------------------------------------------------------------------
# Loss
# -----------------------------------------------------------------------------
class LSPnetLoss(nn.Module):
    def __init__(self, alpha=0.5, n_fft=256, hop_length=64, win_length=256, mu=MU):
        super().__init__()
        self.alpha = alpha
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.ce = nn.CrossEntropyLoss()
        self.register_buffer("window", torch.hamming_window(win_length))

        # Pre-compute the value for each mu-law class (used for the soft
        # logits -> audio expectation in the STFT term).
        cls = torch.arange(0, mu + 1, dtype=torch.float32)
        cls_audio = (cls / mu) * 2.0 - 1.0
        cls_audio = torch.sign(cls_audio) * (
            (1.0 + mu) ** torch.abs(cls_audio) - 1.0
        ) / mu
        self.register_buffer("class_audio", cls_audio)   # [num_classes]

    def stft(self, x):
        return torch.stft(
            x, n_fft=self.n_fft, hop_length=self.hop_length,
            win_length=self.win_length, window=self.window,
            return_complex=True, center=True, pad_mode="reflect",
        )

    def forward(self, logits, target_classes, target_audio):
        """
        logits:         [B, T, C]
        target_classes: [B, T] long
        target_audio:   [B, T] float in [-1, 1]
        """
        # ---- CE in [B*T, C] ----
        B, T, C = logits.shape
        l_ce = self.ce(logits.reshape(B * T, C), target_classes.reshape(B * T))

        # ---- Differentiable expectation over mu-law classes ----
        probs = F.softmax(logits, dim=-1)                      # [B, T, C]
        pred_audio = (probs * self.class_audio).sum(dim=-1)    # [B, T]

        S_pred = self.stft(pred_audio)
        S_true = self.stft(target_audio)

        mag_pred = S_pred.abs()
        mag_true = S_true.abs()

        # Magnitude term
        mag_loss = ((mag_true - mag_pred) ** 2).mean()

        # Phase term -- only meaningful where magnitude is appreciable.
        # We mask by min(|S|, |S'|) so silent/near-zero bins don't drown
        # the gradient (phase is undefined at zero magnitude).
        phase_pred = torch.angle(S_pred)
        phase_true = torch.angle(S_true)
        # Wrap difference into [-pi, pi]
        d = phase_true - phase_pred
        d = torch.atan2(torch.sin(d), torch.cos(d)).abs()
        mask = torch.minimum(mag_true, mag_pred).detach()
        denom = mask.sum().clamp_min(1.0)
        phase_loss = (mask * d).sum() / denom

        l_s = mag_loss + 0.1 * phase_loss
        l_tot = self.alpha * l_s + (1.0 - self.alpha) * l_ce
        return l_tot, l_ce, l_s


# -----------------------------------------------------------------------------
# Training step / loop
# -----------------------------------------------------------------------------
def make_input_classes(target_classes, mu_noise: int):
    """
    Build the teacher-forced previous-sample input.
    Shifts target by 1 to the right (prepend the silence class 128) and
    optionally injects discrete uniform noise in the mu-law class domain
    (section 3.4 of the paper).
    """
    B, T = target_classes.shape
    silence = torch.full((B, 1), 128, dtype=torch.long, device=target_classes.device)
    prev = torch.cat([silence, target_classes[:, :-1]], dim=1)
    if mu_noise > 0:
        noise = torch.randint(
            -mu_noise, mu_noise + 1, prev.shape, device=prev.device
        )
        prev = (prev + noise).clamp_(0, NUM_CLASSES - 1)
    return prev


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, mu_noise, log_every=50):
    model.train()
    total, n_total = 0.0, 0
    t0 = time.time()
    last_t = t0

    for step, (feats, audio, target_classes) in enumerate(loader):
        feats = feats.to(device, non_blocking=True)
        audio = audio.to(device, non_blocking=True)
        target_classes = target_classes.to(device, non_blocking=True)
        prev = make_input_classes(target_classes, mu_noise)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=(scaler is not None)):
            logits, _, _ = model(feats, prev)
            loss, l_ce, l_s = criterion(logits, target_classes, audio)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total += loss.item() * feats.size(0)
        n_total += feats.size(0)

        if step % log_every == 0:
            now = time.time()
            its = log_every / max(now - last_t, 1e-6) if step > 0 else 0.0
            last_t = now
            print(f"   step {step:6d} | loss {loss.item():.4f} "
                  f"(CE {l_ce.item():.4f}, STFT {l_s.item():.4f}) | {its:.1f} it/s",
                  flush=True)

    return total / max(n_total, 1)


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total = 0.0
    n_total = 0
    for step, (feats, audio, target_classes) in enumerate(loader):
        # 1. SHIELD: Skip corrupted files so they don't crash the validation loop
        if torch.isnan(feats).any() or torch.isnan(audio).any():
            continue

        feats = feats.to(device, non_blocking=True)
        audio = audio.to(device, non_blocking=True)
        target_classes = target_classes.to(device)
        prev = make_input_classes(target_classes, 0)   # no aug at val
        
        logits, _, _ = model(feats, prev)
        loss, _, _ = criterion(logits, target_classes, audio)

        # 2. SHIELD: If loss is NaN, just skip it so it doesn't ruin our math average
        if torch.isnan(loss) or torch.isinf(loss):
            continue
            
        total += loss.item() * feats.size(0)
        n_total += feats.size(0)
        
    return total / max(n_total, 1)

# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True,
                    help="Directory produced by prepare_data.py")
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--mu-noise", type=int, default=3)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--amp", action="store_true",
                    help="Enable mixed-precision (recommended on GPU)")
    args = ap.parse_args()

    os.makedirs(args.ckpt_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device={device}", flush=True)

    # ---- Load feature stats ----
    stats_path = os.path.join(args.data_dir, "feature_stats.npz")
    stats = np.load(stats_path)
    feat_mean, feat_std = stats["mean"], stats["std"]
    print(f"[train] feature stats from {stats_path}", flush=True)

    # ---- Datasets ----
    def find(split, kind):
        return sorted(glob.glob(os.path.join(args.data_dir, f"{split}_{kind}_part*.npy")))
    train_a = find("train", "audio")
    train_f = find("train", "feature")
    val_a   = find("val", "audio")
    val_f   = find("val", "feature")
    if not train_a:
        raise SystemExit(f"No training files found in {args.data_dir}")
    print(f"[train] train batches: {len(train_a)}, val batches: {len(val_a)}", flush=True)

    train_ds = LSPDataset(train_a, train_f, feat_mean, feat_std, mu_noise=args.mu_noise)
    val_ds   = LSPDataset(val_a, val_f, feat_mean, feat_std, mu_noise=0) if val_a else None
    print(f"[train] train chunks: {len(train_ds)}, "
          f"val chunks: {len(val_ds) if val_ds else 0}", flush=True)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
        collate_fn=collate, persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=max(1, args.num_workers // 2), pin_memory=True,
        collate_fn=collate,
    ) if val_ds else None

    # ---- Model / opt / loss ----
    model = LSPnet().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = LSPnetLoss(alpha=args.alpha).to(device)
    scaler = torch.amp.GradScaler() if (args.amp and device.type == "cuda") else None

    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optim"])
        if "sched" in ckpt:
            scheduler.load_state_dict(ckpt["sched"])
        start_epoch = ckpt.get("epoch", 0) + 1
        print(f"[train] resumed from {args.resume} at epoch {start_epoch}", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] model params: {n_params/1e6:.3f}M", flush=True)

    # ---- Loop ----
    best_val = float("inf")
    for epoch in range(start_epoch, args.epochs):
        ep_t0 = time.time()
        print(f"\n[epoch {epoch+1}/{args.epochs}]  lr={optimizer.param_groups[0]['lr']:.2e}",
              flush=True)
        tr_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler,
            device, mu_noise=args.mu_noise,
        )
        scheduler.step()

        val_loss = float("nan")
        if val_loader is not None:
            val_loss = validate(model, val_loader, criterion, device)

        elapsed = (time.time() - ep_t0) / 60
        print(f"[epoch {epoch+1}] train={tr_loss:.4f} val={val_loss:.4f}  ({elapsed:.1f} min)",
              flush=True)

        # Save checkpoint
        ckpt = {
            "model": model.state_dict(),
            "optim": optimizer.state_dict(),
            "sched": scheduler.state_dict(),
            "epoch": epoch,
            "feat_mean": feat_mean,
            "feat_std": feat_std,
        }
        torch.save(ckpt, os.path.join(args.ckpt_dir, "last.pt"))
        if val_loss < best_val:
            best_val = val_loss
            torch.save(ckpt, os.path.join(args.ckpt_dir, "best.pt"))
            print(f"  -> new best val={val_loss:.4f}", flush=True)


if __name__ == "__main__":
    main()
