import os
import random

import numpy as np
import torch

ESM_MODEL_NAME = "facebook/esm2_t12_35M_UR50D"
MAX_LEN = 32
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
IDX_TO_AA = {i: aa for aa, i in AA_TO_IDX.items()}
N_AA = 20
PAD_TOKEN = 20
VOCAB_CFM = 21
ESM_CLS, ESM_PAD, ESM_EOS, ESM_UNK = 0, 1, 2, 3
ESM_AA_TO_ID = {
    "L": 4, "A": 5, "G": 6, "V": 7, "S": 8, "E": 9, "R": 10, "T": 11, "I": 12,
    "D": 13, "P": 14, "K": 15, "Q": 16, "N": 17, "F": 18, "Y": 19, "M": 20,
    "H": 21, "W": 22, "C": 23,
}

LOG_CONC_EPS = 1e-3
N_CONC_BINS = 8

N_COND_FREQS = 8
COND_FREQ_MAX = 10.0
C_JITTER = 0.06

T_EPS = 1e-3
T_EVAL_LO = 0.02
T_EVAL_HI = 0.95
N_T_EVAL = 24

MIN_LEVEL_N = 20
LEVEL_MAX_SPAN = 0.15

PEPTIDE_CLASSES = ["labeled", "hyd", "cat", "amp", "unlabeled"]
CLASS_TO_IDX = {name: i for i, name in enumerate(PEPTIDE_CLASSES)}
IDX_TO_CLASS = {i: name for name, i in CLASS_TO_IDX.items()}
N_CLASSES = len(PEPTIDE_CLASSES)
NULL_CLASS = N_CLASSES

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
TRAIN_DATA_DIR = os.path.join(PROJECT_ROOT, "trainning_data")
DATA_LABELED = os.path.join(TRAIN_DATA_DIR, "labeled.csv")
DATA_U_ALL = os.path.join(TRAIN_DATA_DIR, "unlabeled.csv")
DATA_HYD = os.path.join(TRAIN_DATA_DIR, "hyd-unlabeled.csv")
DATA_CAT = os.path.join(TRAIN_DATA_DIR, "cat-unlabeled.csv")
DATA_AMP = os.path.join(TRAIN_DATA_DIR, "amp-unlabeled.csv")
CKPT_DIR = os.path.join(PROJECT_ROOT, "weights")
CKPT_LABEL_ESM = os.path.join(CKPT_DIR, "label_esm_heads.pt")
CKPT_DCFM_S1 = os.path.join(CKPT_DIR, "stage1.pt")
CKPT_DCFM_S2 = os.path.join(CKPT_DIR, "stage2.pt")
CKPT_DCFM_META = os.path.join(CKPT_DIR, "meta.pt")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")

def set_seed(seed=42):
    """Set random seeds for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def to_log_conc(concentrations, eps=LOG_CONC_EPS):
    """Convert concentrations to log10 values."""
    return np.log10(np.clip(np.asarray(concentrations, dtype=np.float64), eps, None))

def from_log_conc(log_concentrations):
    """Convert log10 concentrations back to linear values."""
    return 10 ** np.asarray(log_concentrations, dtype=np.float64)

def describe_device():
    """Print available devices and return the selected device."""
    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        print(f"CUDA: {device_count}")
        for index in range(device_count):
            properties = torch.cuda.get_device_properties(index)
            print(
                f"""  [{index}] {properties.name}
                {properties.total_memory / 1e9:.1f}GB"""
            )
    else:
        print("CPU")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def levenshtein(seq_a, seq_b):
    """Compute the Levenshtein edit distance."""
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    previous = list(range(len(seq_b) + 1))
    for row, residue_a in enumerate(seq_a, 1):
        current = [row]
        for column, residue_b in enumerate(seq_b, 1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (residue_a != residue_b),
                )
            )
        previous = current
    return previous[-1]

def normalized_levenshtein(seq_a, seq_b):
    """Compute the normalized Levenshtein distance."""
    return levenshtein(seq_a, seq_b) / max(len(seq_a), len(seq_b), 1)

def is_valid_peptide(seq, amino_acids=None):
    """Check whether a sequence is a valid peptide."""
    if amino_acids is None:
        amino_acids = set(AMINO_ACIDS)
    if not (1 <= len(seq) <= MAX_LEN):
        return False
    return all(residue in amino_acids for residue in seq)
