import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import (AMINO_ACIDS, PAD_TOKEN, VOCAB_CFM, AA_TO_IDX,
                    ESM_AA_TO_ID, ESM_CLS, ESM_PAD, ESM_EOS)

C_IDX = AMINO_ACIDS.index("C")
K_IDX = AMINO_ACIDS.index("K")

def _cfm_to_esm_table():
    """Build the token mapping table from CFM ids to ESM ids."""
    table = torch.full((VOCAB_CFM,), ESM_PAD, dtype=torch.long)
    for aa, idx in AA_TO_IDX.items():
        table[idx] = ESM_AA_TO_ID[aa]
    table[PAD_TOKEN] = ESM_PAD
    return table

class ConcentrationScore(nn.Module):
    """Score sequences by predicted concentration."""
    def __init__(self, label_models, y_mean, y_std, max_len=64, target_norm=None,
                 chunk=256, trunc_pad=False):
        """Store the label models and concentration target settings."""
        super().__init__()
        self.models = nn.ModuleList(label_models)
        self.y_mean, self.y_std = y_mean, y_std
        self.max_len = max_len
        self.target_norm = target_norm
        self.chunk = chunk
        self.trunc_pad = trunc_pad
        self.register_buffer("cfm_to_esm", _cfm_to_esm_table())
        for param in self.parameters():
            param.requires_grad = False

    def _to_esm(self, x):
        """Convert CFM token ids to ESM input ids and attention masks."""
        batch_size, seq_len = x.shape
        max_len = self.max_len
        table = self.cfm_to_esm.to(x.device)
        mapped = table[x]
        copy_len = min(seq_len, max_len - 2)
        esm_ids = torch.full(
            (batch_size, max_len), ESM_PAD, dtype=torch.long, device=x.device
        )
        esm_ids[:, 0] = ESM_CLS
        esm_ids[:, 1:1 + copy_len] = mapped[:, :copy_len]
        lengths = (x[:, :copy_len] != PAD_TOKEN).sum(dim=1)
        eos_positions = (1 + lengths).clamp(max=max_len - 1)
        row_indices = torch.arange(batch_size, device=x.device)
        esm_ids[row_indices, eos_positions] = ESM_EOS
        attention_mask = (esm_ids != ESM_PAD).long()
        attention_mask[:, 0] = 1
        attention_mask[row_indices, eos_positions] = 1
        if self.trunc_pad:
            trim_len = min(max_len, seq_len + 2)
            return esm_ids[:, :trim_len], attention_mask[:, :trim_len]
        return esm_ids, attention_mask

    @torch.no_grad()
    def forward(self, x, t=None):
        """Compute concentration guidance scores for a batch."""
        esm_ids, attention_mask = self._to_esm(x)
        batch_size = esm_ids.shape[0]
        scores = torch.empty(batch_size, device=x.device, dtype=torch.float32)
        for start in range(0, batch_size, self.chunk):
            end = min(start + self.chunk, batch_size)
            embeddings = self.models[0].encode(
                esm_ids[start:end], attention_mask[start:end]
            )
            mean_sum = 0.0
            for member in self.models:
                mean_sum = mean_sum + member.head(embeddings)[0]
            mean = (mean_sum / len(self.models)).squeeze(-1)
            if self.target_norm is None:
                scores[start:end] = -mean
            else:
                scores[start:end] = -(mean - self.target_norm) ** 2
        return scores

class CysCountScore(nn.Module):
    def __init__(self, cap=None):
        """Store the cysteine count cap."""
        super().__init__()
        self.cap = cap

    @torch.no_grad()
    def forward(self, x, t=None):
        """Compute the cysteine count score for each sequence."""
        counts = (x == C_IDX).float().sum(dim=1)
        if self.cap is None:
            return -counts
        return -(counts - self.cap).clamp(min=0.0)

class LysCountScore(nn.Module):
    def __init__(self, cap=None):
        """Store the lysine count cap."""
        super().__init__()
        self.cap = cap

    @torch.no_grad()
    def forward(self, x, t=None):
        """Compute the lysine count score for each sequence."""
        counts = (x == K_IDX).float().sum(dim=1)
        if self.cap is None:
            return -counts
        return -(counts - self.cap).clamp(min=0.0)

def typicality_reference(seqs, q=75.0, n_bins=5, min_n=60):
    """Compute composition reference values from the sequence corpus."""
    compositions = np.array(
        [[seq.count(aa) for aa in AMINO_ACIDS] for seq in seqs], dtype=np.float64
    )
    lengths = compositions.sum(axis=1)
    frequencies = compositions / np.maximum(lengths, 1.0)[:, None]
    mean_frequency = frequencies.mean(axis=0)
    distances = np.abs(frequencies - mean_frequency).sum(axis=1)

    global_theta = float(np.quantile(distances, q / 100.0))
    global_scale = float(
        max(np.quantile(distances, 0.9) - np.quantile(distances, 0.5), 1e-6)
    )
    upper = np.unique(np.quantile(lengths, np.linspace(0.0, 1.0, n_bins + 1)[1:-1]))
    n_buckets = len(upper) + 1
    theta = np.full(n_buckets, global_theta)
    scale = np.full(n_buckets, global_scale)
    buckets = np.searchsorted(upper, lengths, side="right")
    for bucket in range(n_buckets):
        bucket_distances = distances[buckets == bucket]
        if len(bucket_distances) < min_n:
            continue
        theta[bucket] = float(np.quantile(bucket_distances, q / 100.0))
        scale[bucket] = float(
            max(
                np.quantile(bucket_distances, 0.9)
                - np.quantile(bucket_distances, 0.5),
                1e-6,
            )
        )
    return (mean_frequency.astype(np.float32), upper.astype(np.float32),
            theta.astype(np.float32), scale.astype(np.float32))

class TypicalityScore(nn.Module):
    """Score sequences by composition typicality."""
    def __init__(self, ref_marg, upper, theta, scale):
        """Store the typicality reference buffers."""
        super().__init__()
        self.register_buffer("ref", torch.as_tensor(ref_marg, dtype=torch.float32))
        self.register_buffer("upper", torch.as_tensor(upper, dtype=torch.float32))
        self.register_buffer("theta", torch.as_tensor(theta, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))

    @torch.no_grad()
    def forward(self, x, t=None):
        """Compute composition typicality penalties for a batch."""
        is_residue = (x != PAD_TOKEN).to(torch.float32)
        keep = torch.cumprod(is_residue, dim=1)
        counts = F.one_hot(x, VOCAB_CFM).to(torch.float32)[..., :len(self.ref)]
        counts = (counts * keep.unsqueeze(-1)).sum(dim=1)
        lengths = counts.sum(dim=1).clamp(min=1.0)
        frequencies = counts / lengths.unsqueeze(-1)
        distances = (frequencies - self.ref.to(x.device)).abs().sum(dim=1)
        buckets = torch.searchsorted(self.upper, lengths, right=True)
        thresholds = self.theta[buckets]
        scales = self.scale[buckets]
        return -((distances - thresholds).clamp(min=0.0)) / scales

class LetterCeilingScore(nn.Module):
    """Score sequences by per-letter count ceilings."""
    def __init__(self, idxs, upper_len, caps, t0=0.5, sharp=2.0):
        """Store the letter ceiling buffers and settings."""
        super().__init__()
        self.register_buffer("idxs", torch.as_tensor(idxs, dtype=torch.long))
        self.register_buffer("upper_len", torch.as_tensor(upper_len, dtype=torch.float32))
        self.register_buffer("caps", torch.as_tensor(caps, dtype=torch.float32))
        self.t0 = float(t0)
        self.sharp = float(sharp)

    @torch.no_grad()
    def forward(self, x, t=None):
        """Compute letter-count ceiling penalties for a batch."""
        is_residue = (x != PAD_TOKEN).to(torch.float32)
        keep = torch.cumprod(is_residue, dim=1)
        counts = F.one_hot(x, VOCAB_CFM).to(torch.float32)[..., :self.caps.shape[1]]
        counts = (counts * keep.unsqueeze(-1)).sum(dim=1)
        lengths = counts.sum(dim=1).clamp(min=1.0)
        buckets = torch.searchsorted(self.upper_len, lengths, right=True)
        caps = self.caps[buckets][:, self.idxs]
        excess = counts[:, self.idxs] - caps
        penalty = (F.softplus(excess * self.sharp) / self.sharp).sum(dim=1)
        if t is None:
            gate = torch.zeros_like(penalty)
        else:
            progress = (t.reshape(-1)[0] - self.t0) / max(1.0 - self.t0, 1e-6)
            gate = progress.clamp(0.0, 1.0)
        return -penalty * gate

def ceiling_reference(seqs, letters="RH", q=90.0, n_bins=5, min_n=40):
    """Compute per-letter count ceilings from the sequence corpus."""
    idxs = [AMINO_ACIDS.index(letter) for letter in letters]
    counts = np.array(
        [[seq.count(aa) for aa in AMINO_ACIDS] for seq in seqs], dtype=np.float64
    )
    lengths = counts.sum(axis=1)
    upper = np.unique(np.quantile(lengths, np.linspace(0.0, 1.0, n_bins + 1)[1:-1]))
    buckets = np.searchsorted(upper, lengths, side="right")
    caps = np.zeros((len(upper) + 1, len(AMINO_ACIDS)), dtype=np.float32)
    global_caps = np.quantile(counts, q / 100.0, axis=0)
    for bucket in range(caps.shape[0]):
        bucket_counts = counts[buckets == bucket]
        row = (
            np.quantile(bucket_counts, q / 100.0, axis=0)
            if len(bucket_counts) >= min_n
            else global_caps
        )
        caps[bucket] = row.astype(np.float32)
    return idxs, upper.astype(np.float32), caps

class LengthDeviationScore(nn.Module):
    def __init__(self, target_len=15):
        """Store the target sequence length."""
        super().__init__()
        self.target_len = target_len

    @torch.no_grad()
    def forward(self, x, t=None):
        """Compute length deviation scores for a batch."""
        lengths = (x != PAD_TOKEN).float().sum(dim=1)
        return -(lengths - self.target_len).abs()
