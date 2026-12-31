"""Generating accepted unique sequences until number of total_num reached.
Inherits all options from generate.py. It is NOT recommended to define --num_peptides; 
Examples:
    python use.py --total_num 30 --peptide_class labeled --peptide_class labeled \
        --target_log10_conc_um -0.699 --output_csv output.csv
"""

import argparse
import os

if "HF_HUB_OFFLINE" not in os.environ and "TRANSFORMERS_OFFLINE" not in os.environ:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np

import generate

def build_parser():
    """Build the command-line parser."""
    parser = generate.build_parser()
    parser.description = (
        """Generating --total_num unique peptides in repeated MOG-DFM rounds. """
    )
    parser.epilog = (
        """Each round keeps valid unique sequences until total_num reached."""
    )
    for action in parser._actions:
        if action.dest == "num_peptides":
            action.default = argparse.SUPPRESS
            action.help = (
                "Sequences per generation round. Not recommended using this; defaults to (total_num / 4)"
            )
            break

    group = parser.add_argument_group(
        "target count",
        "stopping condition for repeated generation",
    )
    group.add_argument(
        "--total_num",
        type=int,
        default=100,
        help="Unique valid sequences to collect (excluding labeled.csv).",
    )
    return parser

def validate_use_args(parser, args):
    """Validate the command-line arguments."""
    if args.total_num < 1:
        parser.error("--total_num must be >= 1")
    if not hasattr(args, "num_peptides"):
        args.num_peptides = max(1, args.total_num // 4)
    if args.num_peptides < 1:
        parser.error("--num_peptides must be >= 1")
    if args.max_cys < 0:
        parser.error("--max_cys must be >= 0")
    if args.max_lys < 0:
        parser.error("--max_lys must be >= 0")

def main():
    """Generate unique peptides from the command line."""
    parser = build_parser()
    args = parser.parse_args()
    if args.raw_csv and args.raw_csv.lower() == "none":
        args.raw_csv = ""
    validate_use_args(parser, args)

    ctx = generate.prepare_generation(args, parser)
    seen_sequences = generate.load_seen_sequences()

    sampled = []
    leak_rates = []
    accepted = []
    valid_count = 0
    unique_count = 0
    round_index = 0

    while len(accepted) < args.total_num:
        round_index += 1
        seqs, round_leak_rates = generate.sample_sequences(
            ctx["sampler"],
            ctx["score_models"],
            ctx["importance"],
            ctx["c_norm"],
            ctx["class_id"],
            args.num_peptides,
            args,
            ctx["device"],
        )
        sampled.extend(seqs)
        leak_rates.extend(round_leak_rates)

        valid = generate.filter_valid_sequences(seqs, args)
        new_unique = []
        for seq in valid:
            if seq not in seen_sequences:
                seen_sequences.add(seq)
                new_unique.append(seq)

        valid_count += len(valid)
        unique_count += len(new_unique)
        remaining = args.total_num - len(accepted)
        accepted.extend(new_unique[:remaining])

        print(
            f"""[round {round_index}] sampled={len(seqs)}
            passed={len(valid)} new_unique={len(new_unique)}
            collected={len(accepted)}/{args.total_num}"""
        )

    mean_leak_rate = float(np.mean(leak_rates))
    print(
        f"""\nGenerated: {len(sampled)} in {round_index} round(s)   positions
        still equal to the random initial tokens: {mean_leak_rate:.1%}
        (about {mean_leak_rate * generate.MAX_LEN:.1f} of
        {generate.MAX_LEN} per sequence)"""
    )
    print(
        f"""Passed hard constraints (cumulative): {valid_count}
        ({valid_count / max(len(sampled), 1):.1%})"""
    )

    if args.raw_csv:
        generate.write_raw_csv(sampled, args)

    print(
        f"""After removing duplicates and labeled.csv sequences:
        {len(accepted)}"""
    )
    if unique_count > len(accepted):
        print(
            f"""final round capped at --total_num {args.total_num}
            ({unique_count} unique candidates had accumulated by then)"""
        )

    ranked = generate.rank_sequences(
        accepted,
        args,
        ctx["label_models"],
        ctx["tokenizer"],
        ctx["lp_mean"],
        ctx["lp_std"],
        ctx["lp_maxlen"],
        ctx["device"],
        ctx["conc_target"],
    )
    generate.write_ranked_outputs(ranked, args)

if __name__ == "__main__":
    main()
