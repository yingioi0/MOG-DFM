"""Concentration predictor: frozen ESM2 features plus a dual-head MLP.

Input is a tokenized peptide sequence; output is (mu, logvar), the Gaussian
parameters of the normalised log10(conc_um).
"""
import os

if "HF_HUB_OFFLINE" not in os.environ and "TRANSFORMERS_OFFLINE" not in os.environ:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
import torch.nn as nn
from transformers import EsmModel
from transformers import logging as hf_logging
from config import ESM_MODEL_NAME

def load_esm_backbone(esm_name):
    """Load the ESM2 encoder from pretrained weights."""
    previous_verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        return EsmModel.from_pretrained(esm_name)
    finally:
        hf_logging.set_verbosity(previous_verbosity)

class ESMConcentrationPredictor(nn.Module):
    def __init__(self, esm_name=ESM_MODEL_NAME, hidden=256, dropout=0.3,
                 head_type="gaussian", esm=None):
        """Build the ESM backbone and regression head."""
        super().__init__()
        self.head_type = head_type
        self.esm = load_esm_backbone(esm_name) if esm is None else esm
        for param in self.esm.parameters():
            param.requires_grad = False
        input_dim = self.esm.config.hidden_size
        head_dim = hidden // 2

        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, head_dim),
            nn.LayerNorm(head_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head_mu = nn.Linear(head_dim, 1)
        if head_type == "gaussian":
            self.head_logvar = nn.Linear(head_dim, 1)

    @torch.no_grad()
    def encode(self, input_ids, attention_mask):
        """Encode sequences into pooled ESM embeddings."""
        hidden_states = self.esm(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        return (hidden_states * mask).sum(1) / mask.sum(1).clamp(min=1e-6)

    def head(self, hidden_states):
        """Predict concentration parameters from embeddings."""
        features = self.trunk(hidden_states)
        mu = self.head_mu(features)
        if self.head_type == "gaussian":
            return mu, self.head_logvar(features)
        return mu

    def forward(self, input_ids, attention_mask):
        """Predict concentration parameters for tokenized sequences."""
        return self.head(self.encode(input_ids, attention_mask))

def gaussian_nll(mu, logvar, y):
    """Compute Gaussian negative log-likelihood loss."""
    return 0.5 * (logvar + (y - mu) ** 2 / logvar.exp()).squeeze(-1)
