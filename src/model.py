"""
LSPnet: ultra-low bitrate hybrid neural codec at 1.2 kbps, 8 kHz.

Architecture (Fig. 1 of paper):
  - Frame-level (slow) network: Conv1D - Conv1D - FC - FC, runs at 100 Hz.
  - Sample-level (fast) network: Embed -> GRU_A -> GRU_B -> FC -> FC -> softmax,
    runs at 8 kHz with the frame conditioning broadcast (repeated 80x).

The model directly predicts the mu-law class of the next audio sample
(no LPC residual), as described in section 3.2 of the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


SAMPLE_RATE = 8000
FRAME_SIZE = 80          # 10 ms at 8 kHz
NUM_FEATURES = 13        # 10 LSPs + pitch + log-energy + voicing
NUM_CLASSES = 256        # mu-law levels
MU = 255


# -----------------------------------------------------------------------------
# Mu-law helpers (used by train/infer)
# -----------------------------------------------------------------------------
def mu_law_encode(x: torch.Tensor, mu: int = MU) -> torch.Tensor:
    """Float audio in [-1, 1] -> integer mu-law class in [0, mu]."""
    x = torch.clamp(x, -1.0, 1.0)
    y = torch.sign(x) * torch.log1p(mu * torch.abs(x)) / torch.log1p(torch.tensor(float(mu)))
    return ((y + 1.0) / 2.0 * mu + 0.5).long().clamp_(0, mu)


def mu_law_decode(c: torch.Tensor, mu: int = MU) -> torch.Tensor:
    """Integer mu-law class -> float audio in [-1, 1]."""
    y = (c.float() / mu) * 2.0 - 1.0
    return torch.sign(y) * ((1.0 + mu) ** torch.abs(y) - 1.0) / mu


# -----------------------------------------------------------------------------
# Network
# -----------------------------------------------------------------------------
class LSPnet(nn.Module):
    def __init__(
        self,
        num_features: int = NUM_FEATURES,
        frame_size: int = FRAME_SIZE,
        cond_dim: int = 128,
        embed_dim: int = 128,
        gru_a_size: int = 384,
        gru_b_size: int = 16,
        num_classes: int = NUM_CLASSES,
    ):
        super().__init__()
        self.num_features = num_features
        self.frame_size = frame_size
        self.cond_dim = cond_dim
        self.embed_dim = embed_dim
        self.gru_a_size = gru_a_size
        self.gru_b_size = gru_b_size
        self.num_classes = num_classes

        # ---------- Frame-level (slow) network ----------
        # Two 1D convs with kernel 3 + residual back to the input features
        # (the "+" symbol in Fig. 1 of the paper).  Conv2 maps back to
        # num_features so the residual adds cleanly.
        self.conv1 = nn.Conv1d(num_features, cond_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(cond_dim, num_features, kernel_size=3, padding=1)
        # Two dense (FC) layers as per Fig. 1
        self.fc1 = nn.Linear(num_features, cond_dim)
        self.fc2 = nn.Linear(cond_dim, cond_dim)

        # ---------- Sample-level (fast) network ----------
        # The previous sample is embedded; concatenating raw integer/float
        # mu-law indices into the GRU was one of the major bugs in the old code.
        self.embed = nn.Embedding(num_classes, embed_dim)

        # GRU_A: receives [conditioning, embed(prev_sample)]
        self.gru_a = nn.GRU(cond_dim + embed_dim, gru_a_size, batch_first=True)
        # GRU_B: receives [GRU_A_out, conditioning] (skip connection)
        self.gru_b = nn.GRU(gru_a_size + cond_dim, gru_b_size, batch_first=True)

        # Dual dense head -> softmax over 256 mu-law classes
        self.fc3 = nn.Linear(gru_b_size, 256)
        self.fc4 = nn.Linear(256, num_classes)

    # ------------------------------------------------------------------
    # Frame-level forward (returns conditioning at sample rate)
    # ------------------------------------------------------------------
    def compute_conditioning(self, features: torch.Tensor) -> torch.Tensor:
        """
        features: [B, T_frames, num_features]
        returns:  [B, T_frames, cond_dim]
        """
        x = features.transpose(1, 2)                 # [B, num_features, T]
        y = torch.tanh(self.conv1(x))
        y = torch.tanh(self.conv2(y))
        x = (y + x).transpose(1, 2)                  # residual, [B, T, num_features]
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return x

    def upsample_conditioning(self, cond: torch.Tensor) -> torch.Tensor:
        """[B, T_frames, C] -> [B, T_frames * frame_size, C] by 'nearest' repeat."""
        x = cond.transpose(1, 2)                     # [B, C, T_frames]
        x = F.interpolate(x, scale_factor=self.frame_size, mode="nearest")
        return x.transpose(1, 2)                     # [B, T_samples, C]

    # ------------------------------------------------------------------
    # Teacher-forced parallel forward (training)
    # ------------------------------------------------------------------
    def forward(
        self,
        features: torch.Tensor,
        prev_samples: torch.Tensor,
        h_a: torch.Tensor = None,
        h_b: torch.Tensor = None,
    ):
        """
        features:     [B, T_frames, num_features]
        prev_samples: [B, T_samples] long, mu-law class indices x_{t-1}
                       (T_samples == T_frames * frame_size)
        returns: logits [B, T_samples, num_classes]
        """
        cond = self.compute_conditioning(features)
        cond_up = self.upsample_conditioning(cond)        # [B, T_samples, cond_dim]

        # Sanity: align lengths if numerically off by 1 (interpolation rounding)
        T = min(cond_up.shape[1], prev_samples.shape[1])
        cond_up = cond_up[:, :T]
        prev_samples = prev_samples[:, :T]

        emb = self.embed(prev_samples)                    # [B, T, embed_dim]

        a_in = torch.cat([cond_up, emb], dim=2)
        a_out, h_a = self.gru_a(a_in, h_a)

        b_in = torch.cat([a_out, cond_up], dim=2)
        b_out, h_b = self.gru_b(b_in, h_b)

        logits = self.fc4(torch.tanh(self.fc3(b_out)))    # [B, T, num_classes]
        return logits, h_a, h_b

    # ------------------------------------------------------------------
    # Streaming sample-by-sample generation (inference)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        features: torch.Tensor,
        sampling: str = "argmax",
        temperature: float = 1.0,
        initial_sample: int = 128,
    ) -> torch.Tensor:
        """
        features: [1, T_frames, num_features]  (single utterance)
        Returns:  long tensor [T_samples] of predicted mu-law classes.

        Real-time path: O(T_samples) GRU steps, NOT O(T_samples^2).
        """
        self.eval()
        device = features.device
        assert features.shape[0] == 1, "generate() expects batch size 1"

        cond = self.compute_conditioning(features)        # [1, T_frames, C]
        cond_up = self.upsample_conditioning(cond)        # [1, T_samples, C]
        T = cond_up.shape[1]

        h_a = torch.zeros(1, 1, self.gru_a_size, device=device)
        h_b = torch.zeros(1, 1, self.gru_b_size, device=device)

        prev = torch.tensor([[initial_sample]], dtype=torch.long, device=device)
        out = torch.empty(T, dtype=torch.long, device=device)

        for t in range(T):
            cond_t = cond_up[:, t : t + 1, :]             # [1, 1, C]
            emb = self.embed(prev)                        # [1, 1, E]

            a_in = torch.cat([cond_t, emb], dim=2)
            a_out, h_a = self.gru_a(a_in, h_a)

            b_in = torch.cat([a_out, cond_t], dim=2)
            b_out, h_b = self.gru_b(b_in, h_b)

            logits = self.fc4(torch.tanh(self.fc3(b_out)))[0, 0]  # [num_classes]

            if sampling == "argmax":
                cls = logits.argmax(dim=-1, keepdim=True)
            else:  # "categorical" with temperature
                probs = F.softmax(logits / max(temperature, 1e-5), dim=-1)
                cls = torch.multinomial(probs, 1)
            prev = cls.unsqueeze(0)                       # [1, 1]
            out[t] = cls

        return out
