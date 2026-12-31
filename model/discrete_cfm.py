"""Backbone of DFM."""
import math
import torch
import torch.nn as nn
from config import (MAX_LEN, VOCAB_CFM, N_CLASSES,
                    N_COND_FREQS, COND_FREQ_MAX)

class SinusoidalPosEmb(nn.Module):
    """Sinusoidal encoding of the timestep."""

    def __init__(self, dim, t_scale=1.0):
        """Store the embedding dimension and time scale."""
        super().__init__()
        self.dim = dim
        self.t_scale = t_scale

    def forward(self, t):
        """Encode time steps with sinusoidal features."""
        half_dim = self.dim // 2
        frequencies = torch.exp(
            -math.log(10000) * torch.arange(half_dim, device=t.device) / half_dim
        )
        angles = (t * self.t_scale)[:, None] * frequencies[None, :]
        return torch.cat([angles.sin(), angles.cos()], dim=-1)

class FourierCondEmbed(nn.Module):
    def __init__(self, d_model, n_freqs=N_COND_FREQS,
                 freq_max=COND_FREQ_MAX):
        """Build the Fourier condition embedding layer."""
        super().__init__()
        self.register_buffer(
            "freqs",
            torch.exp(torch.linspace(0, math.log(freq_max), n_freqs)),
        )
        self.mlp = nn.Sequential(
            nn.Linear(n_freqs * 2, d_model), nn.GELU(),
            nn.Linear(d_model, d_model))

    def forward(self, c):
        """Encode condition values into a vector."""
        angles = c * self.freqs.view(1, -1)
        embed = torch.cat([angles.sin(), angles.cos()], dim=-1)
        return self.mlp(embed)

class DualCondBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_ff, dropout=0.1):
        """Build the attention and feed-forward layers."""
        super().__init__()
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.self_attn = nn.MultiheadAttention(d_model, nhead,
            dropout=dropout, batch_first=True)
        self.norm_cross = nn.LayerNorm(d_model, elementwise_affine=False)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead,
            dropout=dropout, batch_first=True)
        self.cross_gate = nn.Parameter(torch.zeros(1))
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout))

    def forward(self, x, cond, cond_token):
        """Apply self-attention, cross-attention, and feed-forward layers."""
        (scale_self, shift_self, scale_cross, shift_cross,
         scale_ff, shift_ff) = self.ada(cond).chunk(6, dim=-1)
        scale_self = scale_self.unsqueeze(1)
        shift_self = shift_self.unsqueeze(1)
        scale_cross = scale_cross.unsqueeze(1)
        shift_cross = shift_cross.unsqueeze(1)
        scale_ff = scale_ff.unsqueeze(1)
        shift_ff = shift_ff.unsqueeze(1)
        hidden = self.norm1(x) * (1 + scale_self) + shift_self
        hidden, _ = self.self_attn(hidden, hidden, hidden, need_weights=False)
        x = x + hidden
        hidden = self.norm_cross(x) * (1 + scale_cross) + shift_cross
        hidden, _ = self.cross_attn(
            hidden, cond_token, cond_token, need_weights=False
        )
        x = x + self.cross_gate.tanh() * hidden
        hidden = self.norm2(x) * (1 + scale_ff) + shift_ff
        x = x + self.ff(hidden)
        return x

def net_from_ckpt(ckpt, **overrides):
    """Build the network using the checkpoint settings."""
    kwargs = {"t_scale": float(ckpt.get("t_emb_scale", 1.0))}
    kwargs.update(overrides)
    return DiscreteCFMNetwork(**kwargs)

class DiscreteCFMNetwork(nn.Module):
    def __init__(self, max_len=MAX_LEN, vocab=VOCAB_CFM, n_classes=N_CLASSES,
                 d_model=192, nhead=6, n_layers=4, dim_ff=384, dropout=0.1,
                 t_scale=1.0):
        """Build the token, time, and condition embeddings."""
        super().__init__()
        self.max_len = max_len
        self.vocab = vocab
        self.t_scale = t_scale
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.t_emb = nn.Sequential(
            SinusoidalPosEmb(d_model, t_scale=t_scale),
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Linear(d_model, d_model))
        self.c_emb = FourierCondEmbed(d_model)
        self.cls_emb = nn.Embedding(n_classes + 1, d_model)
        self.null_c = nn.Parameter(torch.randn(1, d_model) * 0.02)
        self.blocks = nn.ModuleList([
            DualCondBlock(d_model, nhead, dim_ff, dropout)
            for _ in range(n_layers)])
        self.norm_out = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, vocab)

    def forward(self, x, t, c=None, cls=None, cond_drop=None):
        """Predict token logits for a noisy sequence and time step."""
        batch_size, seq_len = x.shape
        embeddings = self.tok_emb(x) + self.pos_emb[:, :seq_len]
        condition = self.t_emb(t)
        if c is not None:
            conc_embed = self.c_emb(c)
        else:
            conc_embed = self.null_c.expand(batch_size, -1)
        if cond_drop is not None:
            drop_mask = cond_drop.view(batch_size, 1).float()
            conc_embed = conc_embed * (1 - drop_mask) + self.null_c * drop_mask
        if cls is not None:
            conc_embed = conc_embed + self.cls_emb(cls)
        condition = condition + conc_embed
        cond_token = conc_embed.unsqueeze(1)
        for block in self.blocks:
            embeddings = block(embeddings, condition, cond_token)
        return self.out(self.norm_out(embeddings))
