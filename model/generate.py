"""MOG-DFM peptide design and constrained decoding.

Example:
    python generate.py --peptide_class labeled --num_peptides 100 \
        --target_log10_conc_um -0.699
"""

import argparse
import os

if "HF_HUB_OFFLINE" not in os.environ and "TRANSFORMERS_OFFLINE" not in os.environ:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd
import torch
from transformers import EsmTokenizer

from config import (set_seed, describe_device, from_log_conc,
                    VOCAB_CFM, CLASS_TO_IDX, PEPTIDE_CLASSES, MAX_LEN,
                    AMINO_ACIDS, CKPT_DCFM_META, CKPT_LABEL_ESM,
                    DATA_LABELED, ESM_MODEL_NAME)
from discrete_cfm import net_from_ckpt
from score_models import (ConcentrationScore, CysCountScore,
                          LysCountScore, LengthDeviationScore)
from mog_sampler import MOGSampler, MOGArgs
from data_utils import ids_to_seq
from label_esm import ESMConcentrationPredictor, load_esm_backbone

MAX_HOMOPOLYMER_RUN = 5
BATCH = 100

class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter,
                     argparse.RawDescriptionHelpFormatter):
    pass

def load_label_ensemble(path, device):
    """Load the concentration ensemble."""
    checkpoint = torch.load(path, map_location=device)
    esm_name = checkpoint.get("esm_name", ESM_MODEL_NAME)
    state_dicts = checkpoint["state_dicts"]
    heads_only = not any(
        key.startswith("esm.") for key in state_dicts[0]
    )

    if not heads_only:
        backbone = {
            name: tensor for name, tensor in state_dicts[0].items()
            if name.startswith("esm.") and not name.startswith("esm.pooler.")
        }
        for member_idx, state_dict in enumerate(state_dicts[1:], 1):
            for name, tensor in backbone.items():
                if not torch.equal(tensor, state_dict[name]):
                    raise ValueError(
                        f"{path}: member {member_idx} backbone tensor {name} "
                        "differs from member 0; the ensemble cannot share one "
                        "ESM-2 backbone"
                    )

    esm = load_esm_backbone(esm_name)
    expected_missing = (
        {f"esm.{name}" for name in esm.state_dict()} if heads_only else None
    )

    models = []
    for state_dict in state_dicts:
        model = ESMConcentrationPredictor(esm=esm, esm_name=esm_name).to(device)
        load_result = model.load_state_dict(
            state_dict, strict=not heads_only
        )
        if heads_only and (
            set(load_result.missing_keys) != expected_missing
            or load_result.unexpected_keys
        ):
            raise ValueError(
                f"{path}: heads-only checkpoint does not match {esm_name} "
                f"(unexpected {load_result.unexpected_keys[:3]}, "
                f"extra-missing "
                f"{sorted(set(load_result.missing_keys) - expected_missing)[:3]})"
            )
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
        models.append(model)

    return (
        models,
        checkpoint["y_mean"],
        checkpoint["y_std"],
        checkpoint["max_len"],
    )

def constraint_failures(seq, max_cys, max_lys, min_length, max_length):
    """Return the hard-constraint violations for one sequence."""
    failures = []
    if len(seq) < min_length:
        failures.append("too_short")
    if len(seq) > max_length:
        failures.append("too_long")
    if seq.count("C") > max_cys:
        failures.append("cys")
    if seq.count("K") > max_lys:
        failures.append("lys")
    if not all(residue in AMINO_ACIDS for residue in seq):
        failures.append("illegal")
    if longest_homopolymer_run(seq) > MAX_HOMOPOLYMER_RUN:
        failures.append("homopolymer")
    return failures

def longest_homopolymer_run(seq):
    """Return the longest run of identical residues."""
    run = 1
    longest = 1
    for index in range(1, len(seq)):
        run = run + 1 if seq[index] == seq[index - 1] else 1
        longest = max(longest, run)
    return longest

def passes_constraints(seq, max_cys, max_lys, min_length, max_length):
    """Check whether a sequence passes all hard constraints."""
    return not constraint_failures(
        seq, max_cys, max_lys, min_length, max_length
    )

@torch.no_grad()
def predict_log_conc(models, tokenizer, seqs, y_mean, y_std, max_len, device):
    """Predict log concentrations and uncertainties for sequences."""
    if not seqs:
        return np.array([]), np.array([])

    encoded = tokenizer(
        seqs,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    embeddings = models[0].encode(input_ids, attention_mask)

    member_means, member_variances = [], []
    for model in models:
        mu, logvar = model.head(embeddings)
        member_means.append(mu.cpu().numpy().squeeze(-1))
        member_variances.append(logvar.exp().cpu().numpy().squeeze(-1))

    member_means = np.stack(member_means)
    sigma = np.sqrt(
        np.stack(member_variances).mean(0) + member_means.var(0)
    )
    return member_means.mean(0) * y_std + y_mean, sigma * y_std

def build_parser():
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        formatter_class=_HelpFormatter,
        description=(
            "Generate peptides for a target concentration with the MOG-DFM "
            "model."
        ),
        epilog=(
            "Target concentration is log10(uM): 0.0 = 1 uM, -1.0 = 0.1 uM. "
            "Accepted sequences satisfy every hard constraint and contain no "
            f"homopolymer run longer than {MAX_HOMOPOLYMER_RUN}.\n\n"
            "Examples:\n"
            "  python generate.py --peptide_class labeled --num_peptides 200 "
            "--target_log10_conc_um -0.699"
        ),
    )

    group = parser.add_argument_group(
        "generation target",
        "target sequence properties",
    )
    group.add_argument(
        "--peptide_class",
        type=str,
        default="labeled",
        choices=PEPTIDE_CLASSES,
        help="Conditioning class.",
    )
    group.add_argument(
        "--num_peptides",
        type=int,
        default=100,
        help="Sequences to sample.",
    )
    group.add_argument(
        "--target_log10_conc_um",
        type=float,
        default=0.0,
        help="Target concentration in log10(uM); conditioning and guidance.",
    )
    group.add_argument(
        "--concentration_mode",
        choices=["min", "target"],
        default="target",
        help="Guidance mode: 'target' matches the target; 'min' ignores it.",
    )

    group = parser.add_argument_group(
        "hard constraints",
        "accepted only if every rule passes",
    )
    group.add_argument(
        "--min_length",
        type=int,
        default=8,
        help="Minimum accepted length.",
    )
    group.add_argument(
        "--max_length",
        type=int,
        default=20,
        help=f"Maximum accepted length and sampling window (1-{MAX_LEN}).",
    )
    group.add_argument(
        "--max_cys",
        type=int,
        default=0,
        help="Maximum Cys count (0 forbids Cys).",
    )
    group.add_argument(
        "--max_lys",
        type=int,
        default=2,
        help="Maximum Lys count.",
    )
    group.add_argument(
        "--lys_barrier",
        action="store_true",
        help="Use barrier form for Lys score (testing only).",
    )

    group = parser.add_argument_group(
        "guidance",
        "soft objectives",
    )
    group.add_argument(
        "--num_steps",
        type=int,
        default=200,
        help="Sampling steps.",
    )
    group.add_argument(
        "--target_length",
        type=int,
        default=argparse.SUPPRESS,
        help=(
            "Preferred length for length score; defaults to "
            "min_length+(max_length - min_length)/2."
        ),
    )
    group.add_argument(
        "--guidance_strength",
        type=float,
        default=5.0,
        help="Guidance strength in exp(beta * delta_S).",
    )
    group.add_argument(
        "--weight_concentration",
        type=float,
        default=1.0,
        help="Weight of concentration score.",
    )
    group.add_argument(
        "--weight_cys",
        type=float,
        default=2.0,
        help="Weight of Cys score.",
    )
    group.add_argument(
        "--weight_lys",
        type=float,
        default=2.0,
        help="Weight of Lys score.",
    )
    group.add_argument(
        "--weight_length",
        type=float,
        default=0.5,
        help="Weight of length score.",
    )
    group.add_argument(
        "--disable_scores",
        type=str,
        default="",
        help=(
            "Scores to disable: concentration, cys, lys, length "
            "(comma-separated)."
        ),
    )

    group = parser.add_argument_group(
        "model files",
        "checkpoints and device",
    )
    group.add_argument(
        "--cfm_checkpoint",
        type=str,
        default=CKPT_DCFM_META,
        help="MOG-DFM generator checkpoint.",
    )
    group.add_argument(
        "--label_checkpoint",
        type=str,
        default=CKPT_LABEL_ESM,
        help=(
            "Concentration ensemble checkpoint; guides sampling and ranking "
            "(self-scored)."
        ),
    )
    group.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device, e.g. cuda:0 or cpu (auto-detected).",
    )

    group = parser.add_argument_group("output", "result tables")
    group.add_argument(
        "--output_csv",
        type=str,
        default="Result.csv",
        help="Ranked candidates CSV.",
    )
    group.add_argument(
        "--raw_csv",
        type=str,
        default="Resultall.csv",
        help="All samples, including rejects.",
    )
    group.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )

    return parser

def prepare_generation(args, parser):
    """Load the generator and scorers, then build the sampler."""
    if not hasattr(args, "target_length"):
        preferred = (args.max_length - args.min_length) / 2 + args.min_length
        args.target_length = (
            int(preferred) if preferred.is_integer() else preferred
        )
    set_seed(args.seed)
    device = (
        describe_device()
        if args.device is None
        else torch.device(args.device)
    )

    checkpoint = torch.load(args.cfm_checkpoint, map_location=device)
    model = net_from_ckpt(checkpoint).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    y_mean_cfm = checkpoint["y_mean"]
    y_std_cfm = checkpoint["y_std"]
    print(f"Flow-matching model: {args.cfm_checkpoint}")

    label_models, lp_mean, lp_std, lp_maxlen = load_label_ensemble(
        args.label_checkpoint, device
    )
    tokenizer = EsmTokenizer.from_pretrained(ESM_MODEL_NAME)
    print(f"Concentration predictor ensemble: {len(label_models)} members")

    conc_target = (
        None
        if args.concentration_mode == "min"
        else (args.target_log10_conc_um - lp_mean) / lp_std
    )
    lys_cap = args.max_lys if args.lys_barrier else None
    named_scores = [
        (
            "concentration",
            ConcentrationScore(
                label_models,
                lp_mean,
                lp_std,
                max_len=lp_maxlen,
                target_norm=conc_target,
                trunc_pad=False,
            ),
        ),
        ("cys", CysCountScore()),
        ("lys", LysCountScore(cap=lys_cap)),
        ("length", LengthDeviationScore(args.target_length)),
    ]
    score_weights = {
        "concentration": args.weight_concentration,
        "cys": args.weight_cys,
        "lys": args.weight_lys,
        "length": args.weight_length,
    }

    if args.lys_barrier:
        print(
            f"""[barrier] Lys score is now -relu(count-{args.max_lys}): no
            score improvement once K<={args.max_lys} (a constraint, not a
            preference)"""
        )

    disabled_scores = {
        name for name in args.disable_scores.split(",") if name
    }
    unknown_scores = disabled_scores - set(score_weights)
    if unknown_scores:
        parser.error(
            f"--disable_scores accepts {sorted(score_weights)}, got "
            f"{sorted(unknown_scores)}"
        )
    score_models = [
        score_model
        for name, score_model in named_scores
        if name not in disabled_scores
    ]
    importance = [
        score_weights[name]
        for name, _ in named_scores
        if name not in disabled_scores
    ]
    if disabled_scores:
        print(
            f"""[ablation] guidance terms removed: {sorted(disabled_scores)}
            ({len(score_models)} remain)"""
        )
        if not score_models:
            parser.error(
                "disabling every guidance term leaves nothing to guide with"
            )
    score_models = [
        score_model.to(device) for score_model in score_models
    ]

    if not (1 <= args.max_length <= MAX_LEN):
        parser.error(
            f"--max_length must be in 1..{MAX_LEN} (the sampling window "
            f"width); --min_length must be <= --max_length"
        )
    if args.min_length > args.max_length:
        parser.error("--min_length must be <= --max_length")

    mog_args = MOGArgs(
        T=args.num_steps,
        length=args.target_length,
        beta=args.guidance_strength,
        tau=0.3,
        is_peptide=False,
        temp_select=False,
        len_max=args.max_length,
    )

    class_id = CLASS_TO_IDX[args.peptide_class]
    c_norm = (args.target_log10_conc_um - y_mean_cfm) / y_std_cfm
    print(f"\nClass condition: {args.peptide_class} (id={class_id})")
    print(
        f"""Target concentration: log10C={args.target_log10_conc_um:.2f}
        (= {from_log_conc(args.target_log10_conc_um):.3g} uM,
        normalised={c_norm:.3f}, mode={args.concentration_mode})"""
    )
    print(
        f"""Sampling window={MAX_LEN} residues (as trained), preferred length=
        {args.target_length}, accepted length={args.min_length}-
        {args.max_length}, Cys<={args.max_cys}, Lys<={args.max_lys},
        max homopolymer run<={MAX_HOMOPOLYMER_RUN}"""
    )

    sampler = MOGSampler(model, mog_args)

    return {
        "device": device,
        "label_models": label_models,
        "lp_mean": lp_mean,
        "lp_std": lp_std,
        "lp_maxlen": lp_maxlen,
        "tokenizer": tokenizer,
        "conc_target": conc_target,
        "score_models": score_models,
        "importance": importance,
        "sampler": sampler,
        "class_id": class_id,
        "c_norm": c_norm,
    }

def sample_sequences(sampler, score_models, importance, c_norm, class_id,
                     n_samples, args, device):
    """Sample sequences in batches."""
    all_seqs = []
    leak_rates = []
    for start in range(0, n_samples, BATCH):
        batch_size = min(BATCH, n_samples - start)
        x_init = torch.randint(
            0, VOCAB_CFM, (batch_size, MAX_LEN), device=device
        )
        conc_norm = torch.full(
            (batch_size, 1), c_norm, device=device
        )
        class_ids = torch.full(
            (batch_size,), class_id, dtype=torch.long, device=device
        )
        sampled = sampler.sample(
            x_init=x_init,
            score_models=score_models,
            importance=importance,
            c=conc_norm,
            cls=class_ids,
            flow=True,
        )
        leak_rates.append(
            (sampled == x_init).float().mean().item()
        )
        all_seqs.extend(
            [ids_to_seq(row.cpu().numpy()) for row in sampled]
        )
    return all_seqs, leak_rates

def filter_valid_sequences(seqs, args):
    """Filter sequences that pass all constraints."""
    return [
        seq for seq in seqs
        if passes_constraints(
            seq,
            args.max_cys,
            args.max_lys,
            args.min_length,
            args.max_length,
        )
    ]

def load_seen_sequences():
    """Load sequences already in labeled.csv."""
    labeled_frame = pd.read_csv(DATA_LABELED)
    labeled_frame.columns = labeled_frame.columns.str.strip()
    return set(labeled_frame["peptide_sequence"].tolist())

def write_raw_csv(seqs, args):
    """Write all generated sequences to the raw CSV."""
    if not args.raw_csv:
        return
    rows = []
    for seq in seqs:
        rows.append(
            {
                "sequence": seq,
                "length": len(seq),
                "n_cys": seq.count("C"),
                "n_lys": seq.count("K"),
                "max_run": longest_homopolymer_run(seq),
                "fail": "|".join(
                    constraint_failures(
                        seq,
                        args.max_cys,
                        args.max_lys,
                        args.min_length,
                        args.max_length,
                    )
                ),
            }
        )
    raw_frame = pd.DataFrame(rows)
    if len(raw_frame):
        rejection_counts = (
            raw_frame["fail"]
            .str.split("|")
            .explode()
            .value_counts()
            .head(6)
            .to_dict()
        )
    else:
        rejection_counts = {}
    print(
        f"""  Rejection reasons (a sequence can hit several):
        {rejection_counts or 'none'}"""
    )
    raw_frame.to_csv(args.raw_csv, index=False)
    print(f"  All generated sequences written to: {args.raw_csv}")

def rank_sequences(unique, args, label_models, tokenizer, lp_mean, lp_std,
                   lp_maxlen, device, conc_target):
    """Rank candidate sequences by concentration score."""
    mu_log, sigma_log = predict_log_conc(
        label_models,
        tokenizer,
        unique,
        lp_mean,
        lp_std,
        lp_maxlen,
        device,
    )
    uncertainty_weight = 0.3
    if conc_target is None:
        score = mu_log - uncertainty_weight * sigma_log
    else:
        score = (
            np.abs(mu_log - args.target_log10_conc_um)
            + uncertainty_weight * sigma_log
        )

    results = []
    for index, seq in enumerate(unique):
        results.append(
            {
                "sequence": seq,
                "length": len(seq),
                "pred_log_conc": float(mu_log[index]),
                "pred_conc_um": float(from_log_conc(mu_log[index])),
                "uncertainty": float(sigma_log[index]),
                "score": float(score[index]),
                "n_cys": seq.count("C"),
                "n_lys": seq.count("K"),
                "net_charge": (
                    seq.count("K") + seq.count("R")
                    - seq.count("D") - seq.count("E")
                ),
                "class": args.peptide_class,
            }
        )
    results.sort(key=lambda row: row["score"])
    return results

def write_ranked_outputs(results, args):
    """Print top candidates and write the ranked CSV."""
    print("\n" + "=" * 75)
    print(
        f"""Ranked candidates (class={args.peptide_class}; lower score is
        better, score = |predicted log10C - target| + 0.3 x uncertainty)"""
    )
    print("=" * 75)
    for rank, row in enumerate(results[:15], 1):
        print(f"  [{rank:2d}] {row['sequence']}")
        print(
            f"""       len={row['length']}
            log10C={row['pred_log_conc']:+.2f}
            conc={row['pred_conc_um']:.3f} uM
            sigma={row['uncertainty']:.3f}
            C={row['n_cys']} K={row['n_lys']}
            net_charge={row['net_charge']:+d}"""
        )

    pd.DataFrame(results).to_csv(args.output_csv, index=False)
    print(
        f"""\nWritten: {args.output_csv}
        ({len(results)} sequences that passed all filters)"""
    )

def main():
    """Run peptide generation from the command line."""
    parser = build_parser()
    args = parser.parse_args()
    if args.raw_csv and args.raw_csv.lower() == "none":
        args.raw_csv = ""

    ctx = prepare_generation(args, parser)
    all_seqs, leak_rates = sample_sequences(
        ctx["sampler"],
        ctx["score_models"],
        ctx["importance"],
        ctx["c_norm"],
        ctx["class_id"],
        args.num_peptides,
        args,
        ctx["device"],
    )

    mean_leak_rate = np.mean(leak_rates)
    print(
        f"""\nGenerated: {len(all_seqs)}   positions still equal to the random
        initial tokens: {mean_leak_rate:.1%}
        (about {mean_leak_rate * MAX_LEN:.1f} of {MAX_LEN} per sequence)"""
    )
    valid = filter_valid_sequences(all_seqs, args)
    print(
        f"""Passed hard constraints: {len(valid)}
        ({len(valid) / max(len(all_seqs), 1):.1%})"""
    )

    if args.raw_csv:
        write_raw_csv(all_seqs, args)

    seen_sequences = load_seen_sequences()
    unique = []
    for seq in valid:
        if seq not in seen_sequences:
            seen_sequences.add(seq)
            unique.append(seq)
    print(
        f"After removing duplicates and labeled.csv sequences: {len(unique)}"
    )

    if not unique:
        print(
            f"""WARNING: no candidates survived; nothing to rank. Check the
            rejection reasons in the raw csv."""
        )
        return

    results = rank_sequences(
        unique,
        args,
        ctx["label_models"],
        ctx["tokenizer"],
        ctx["lp_mean"],
        ctx["lp_std"],
        ctx["lp_maxlen"],
        ctx["device"],
        ctx["conc_target"],
    )
    write_ranked_outputs(results, args)

if __name__ == "__main__":
    main()
