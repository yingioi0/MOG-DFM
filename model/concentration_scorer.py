"""To predict the concentration a CPP works at.
Quick start :
    from concentration_scorer import ConcentrationScorer
    scorer = ConcentrationScorer()
    log10_conc, sigma = scorer.score(["ACDEFGHIKLMNPQRSTVWY"])
    pred = scorer.predict(["ACDEFGHIKLMNPQRSTVWY"])
CLI example:
    python concentration_scorer.py --csv peptides.csv \
        --sequence-col sequence --out scored.csv
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Iterable

if "HF_HUB_OFFLINE" not in os.environ and "TRANSFORMERS_OFFLINE" not in os.environ:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
from transformers import EsmTokenizer

from config import CKPT_LABEL_ESM, ESM_MODEL_NAME, from_log_conc
from label_esm import ESMConcentrationPredictor, load_esm_backbone

DEFAULT_BATCH_SIZE = 64

@dataclass(frozen=True)
class ConcentrationPrediction:
    """Ensemble predictions for N sequences, in log10(uM) units."""
    log10_conc: np.ndarray
    conc_um: np.ndarray
    sigma: np.ndarray
    aleatoric_sigma: np.ndarray
    epistemic_sigma: np.ndarray
    member_log10_conc: np.ndarray

    def __len__(self) -> int:
        """Return the number of predictions."""
        return int(self.log10_conc.shape[0])

    def to_dict(self) -> dict[str, np.ndarray]:
        """Return the prediction arrays as a dictionary."""
        return {
            "log10_conc": self.log10_conc,
            "conc_um": self.conc_um,
            "sigma": self.sigma,
            "aleatoric_sigma": self.aleatoric_sigma,
            "epistemic_sigma": self.epistemic_sigma,
            "member_log10_conc": self.member_log10_conc,
        }

def _as_sequence_list(sequences: str | Iterable[str]) -> list[str]:
    """Normalize input sequences to a list."""
    if isinstance(sequences, str):
        return [sequences]
    if isinstance(sequences, (bytes, bytearray)):
        raise TypeError("sequences must be str or an iterable of str, not bytes")
    seqs = list(sequences)
    if not all(isinstance(s, str) for s in seqs):
        raise TypeError("every sequence must be a str")
    return seqs

class ConcentrationScorer:
    """Frozen ESM-2 backbone plus the five shipped concentration heads."""
    def __init__(
        self,
        checkpoint: str | os.PathLike[str] | None = None,
        device: str | torch.device | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ):
        """Load the concentration ensemble and tokenizer."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.checkpoint = (
            os.fspath(checkpoint) if checkpoint is not None else CKPT_LABEL_ESM
        )
        self.device = torch.device(
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.batch_size = int(batch_size)

        checkpoint = torch.load(
            self.checkpoint, map_location="cpu", weights_only=False
        )
        self.y_mean = float(checkpoint["y_mean"])
        self.y_std = float(checkpoint["y_std"])
        self.max_len = int(checkpoint.get("max_len", 64))
        self.esm_name = str(checkpoint.get("esm_name", ESM_MODEL_NAME))
        self.head_type = str(checkpoint.get("head_type", "gaussian"))
        if self.head_type != "gaussian":
            raise ValueError(
                f"unsupported head_type={self.head_type!r}; expected 'gaussian'"
            )
        state_dicts = checkpoint.get("state_dicts")
        if not state_dicts:
            raise ValueError(f"{self.checkpoint}: missing non-empty 'state_dicts'")
        self.n_members = len(state_dicts)

        self._load_ensemble(state_dicts)
        self.tokenizer = EsmTokenizer.from_pretrained(self.esm_name)

    def _load_ensemble(self, state_dicts: list[dict[str, torch.Tensor]]) -> None:
        """Load one shared frozen backbone and all regression heads."""
        heads_only = not any(
            key.startswith("esm.") for key in state_dicts[0]
        )
        if not heads_only:
            backbone = {
                name: tensor
                for name, tensor in state_dicts[0].items()
                if name.startswith("esm.")
                and not name.startswith("esm.pooler.")
            }
            for member_idx, state_dict in enumerate(state_dicts[1:], 1):
                for name, tensor in backbone.items():
                    if name not in state_dict or not torch.equal(tensor, state_dict[name]):
                        raise ValueError(
                            f"{self.checkpoint}: member {member_idx} backbone tensor {name} "
                            "differs from member 0; the ensemble cannot share "
                            "one ESM-2 backbone"
                        )

        esm = load_esm_backbone(self.esm_name).to(self.device).eval()
        for param in esm.parameters():
            param.requires_grad = False
        self.esm = esm

        expected_missing = (
            {f"esm.{name}" for name in self.esm.state_dict()}
            if heads_only
            else None
        )
        self.heads: list[ESMConcentrationPredictor] = []
        for member_idx, state_dict in enumerate(state_dicts):
            model = ESMConcentrationPredictor(
                esm=self.esm,
                esm_name=self.esm_name,
                head_type=self.head_type,
            ).to(self.device)
            load_result = model.load_state_dict(state_dict, strict=not heads_only)
            if heads_only:
                extra_missing = set(load_result.missing_keys) - expected_missing
                if extra_missing or load_result.unexpected_keys:
                    raise ValueError(
                        f"{self.checkpoint}: member {member_idx} does not match the "
                        f"compact heads-only layout "
                        f"(unexpected={load_result.unexpected_keys[:3]}, "
                        f"missing={sorted(extra_missing)[:3]})"
                    )
            model.eval()
            for param in model.parameters():
                param.requires_grad = False
            self.heads.append(model)

    @torch.no_grad()
    def _score_batch(self, sequences: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Predict concentrations for one batch of sequences."""
        encoded = self.tokenizer(
            sequences,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        embeddings = self.heads[0].encode(input_ids, attention_mask)
        member_means, member_variances = [], []
        for model in self.heads:
            mu, logvar = model.head(embeddings)
            member_means.append(mu.cpu().numpy().squeeze(-1))
            member_variances.append(logvar.exp().cpu().numpy().squeeze(-1))
        return np.stack(member_means), np.stack(member_variances)

    def _collect(
        self,
        sequences: str | Iterable[str],
        batch_size: int | None = None,
    ) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Run the scoring model on all input sequences."""
        seqs = _as_sequence_list(sequences)
        if not seqs:
            empty = np.empty((self.n_members, 0), dtype=np.float32)
            return seqs, empty, empty.copy()

        chunk_size = self.batch_size if batch_size is None else int(batch_size)
        if chunk_size <= 0:
            raise ValueError("batch_size must be positive")
        mean_parts, variance_parts = [], []
        for start in range(0, len(seqs), chunk_size):
            batch_means, batch_variances = self._score_batch(
                seqs[start:start + chunk_size]
            )
            mean_parts.append(batch_means)
            variance_parts.append(batch_variances)
        return (
            seqs,
            np.concatenate(mean_parts, axis=1),
            np.concatenate(variance_parts, axis=1),
        )

    def score(
        self,
        sequences: str | Iterable[str],
        batch_size: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return predicted log10 concentrations and uncertainties."""
        _, member_means, member_variances = self._collect(sequences, batch_size)
        if member_means.shape[1] == 0:
            empty = np.empty(0, dtype=np.float32)
            return empty, empty.copy()
        log10_conc = member_means.mean(axis=0) * self.y_std + self.y_mean
        sigma = (
            np.sqrt(member_variances.mean(axis=0) + member_means.var(axis=0))
            * self.y_std
        )
        return log10_conc, sigma

    __call__ = score

    def predict(
        self,
        sequences: str | Iterable[str],
        batch_size: int | None = None,
    ) -> ConcentrationPrediction:
        """Return predictions with uncertainty details for the sequences."""
        seqs, member_means, member_variances = self._collect(sequences, batch_size)
        if member_means.shape[1] == 0:
            empty = np.empty(0, dtype=np.float32)
            return ConcentrationPrediction(
                log10_conc=empty,
                conc_um=empty.copy(),
                sigma=empty.copy(),
                aleatoric_sigma=empty.copy(),
                epistemic_sigma=empty.copy(),
                member_log10_conc=member_means,
            )
        aleatoric_var = member_variances.mean(axis=0)
        epistemic_var = member_means.var(axis=0)
        log10_conc = member_means.mean(axis=0) * self.y_std + self.y_mean
        sigma = np.sqrt(aleatoric_var + epistemic_var) * self.y_std
        return ConcentrationPrediction(
            log10_conc=log10_conc,
            conc_um=from_log_conc(log10_conc),
            sigma=sigma,
            aleatoric_sigma=np.sqrt(aleatoric_var) * self.y_std,
            epistemic_sigma=np.sqrt(epistemic_var) * self.y_std,
            member_log10_conc=member_means * self.y_std + self.y_mean,
        )

    def predict_one(self, sequence: str) -> dict[str, float | list[float]]:
        """Return the prediction for one sequence."""
        if not isinstance(sequence, str):
            raise TypeError("sequence must be a str")
        pred = self.predict([sequence])
        return {
            "log10_conc": float(pred.log10_conc[0]),
            "conc_um": float(pred.conc_um[0]),
            "sigma": float(pred.sigma[0]),
            "aleatoric_sigma": float(pred.aleatoric_sigma[0]),
            "epistemic_sigma": float(pred.epistemic_sigma[0]),
            "member_log10_conc": [
                float(value) for value in pred.member_log10_conc[:, 0]
            ],
        }

def _main(argv: list[str] | None = None) -> int:
    """Run the concentration scorer command line."""
    parser = argparse.ArgumentParser(
        description="Score peptides with the ESM-2 concentration ensemble."
    )
    parser.add_argument("sequences", nargs="*", help="Peptide sequence(s).")
    parser.add_argument("--csv", help="Read sequences from CSV.")
    parser.add_argument(
        "--sequence-col", default="sequence",
        help="Sequence column for --csv (default: sequence).",
    )
    parser.add_argument("--out", help="Output CSV (default: print table).")
    parser.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
        help=f"Batch size (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument("--checkpoint", default=None, help="Scorer checkpoint.")
    parser.add_argument("--device", default=None, help="Torch device.")
    args = parser.parse_args(argv)

    seqs = list(args.sequences)
    if args.csv:
        if seqs:
            parser.error("pass either positional sequences or --csv, not both")
        import pandas as pd

        df = pd.read_csv(args.csv)
        if args.sequence_col not in df.columns:
            parser.error(
                f"column {args.sequence_col!r} not found in {args.csv}; "
                f"available: {list(df.columns)}"
            )
        seqs = df[args.sequence_col].astype(str).tolist()
    if not seqs:
        parser.error("no sequences supplied (use positional arguments or --csv)")

    scorer = ConcentrationScorer(
        checkpoint=args.checkpoint, device=args.device, batch_size=args.batch_size
    )
    pred = scorer.predict(seqs)
    rows = [
        {
            "sequence": sequence,
            "log10_conc": float(pred.log10_conc[idx]),
            "conc_um": float(pred.conc_um[idx]),
            "sigma": float(pred.sigma[idx]),
            "aleatoric_sigma": float(pred.aleatoric_sigma[idx]),
            "epistemic_sigma": float(pred.epistemic_sigma[idx]),
        }
        for idx, sequence in enumerate(seqs)
    ]

    if args.out:
        import pandas as pd

        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"wrote {len(rows)} scored sequences to {args.out}")
    else:
        for row in rows:
            print(
                f"""{row['sequence']}  log10C={row['log10_conc']:.4f}
                C={row['conc_um']:.4g} uM  sigma={row['sigma']:.4f}"""
            )
    return 0

if __name__ == "__main__":
    raise SystemExit(_main())
