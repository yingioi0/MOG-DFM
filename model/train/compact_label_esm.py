"""Repack label_esm.pt.
Usage:
    python compact_label_esm.py --src ../weights/label_esm.pt --out ../weights/label_esm_heads.pt
"""
import argparse
import hashlib
import os
import sys

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import ESM_MODEL_NAME
from label_esm import load_esm_backbone

SRC_DEFAULT = os.path.join(PROJECT_ROOT, "label_esm.pt")
OUT_DEFAULT = os.path.join(PROJECT_ROOT, "weights", "label_esm_heads.pt")
HEAD_PREFIXES = ("trunk.", "head_mu.", "head_logvar.")

def md5(path, chunk_size=1 << 20):
    """Compute the MD5 hash of a file."""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()

def main():
    """Run the checkpoint repacking command line."""
    parser = argparse.ArgumentParser(
        description="Repack an ESM concentration ensemble without backbone copies."
    )
    parser.add_argument("--src", default=SRC_DEFAULT, help="Source checkpoint.")
    parser.add_argument("--out", default=OUT_DEFAULT, help="Output checkpoint.")
    args = parser.parse_args()

    source_md5 = md5(args.src)
    source_size = os.path.getsize(args.src)
    print(f"source {args.src}\n  {source_size / 1e6:.1f} MB  md5 {source_md5}")
    checkpoint = torch.load(
        args.src, map_location="cpu", mmap=True, weights_only=False
    )
    state_dicts = checkpoint["state_dicts"]
    esm_name = checkpoint.get("esm_name", ESM_MODEL_NAME)
    keys = list(state_dicts[0])
    backbone_keys = [
        key for key in keys
        if key.startswith("esm.") and not key.startswith("esm.pooler.")
    ]
    pooler_keys = [key for key in keys if key.startswith("esm.pooler.")]
    head_keys = [key for key in keys if key.startswith(HEAD_PREFIXES)]
    classified = set(backbone_keys) | set(pooler_keys) | set(head_keys)
    unclassified = [key for key in keys if key not in classified]
    if unclassified:
        raise SystemExit(
            f"unclassified keys, refusing to guess: {unclassified}"
        )
    print(
        f"""  {len(state_dicts)} members: {len(backbone_keys)} backbone +
        {len(pooler_keys)} pooler + {len(head_keys)} head tensors"""
    )

    fresh_backbone = load_esm_backbone(esm_name).state_dict()
    prefix_length = len("esm.")
    missing_keys = [
        key for key in backbone_keys
        if key[prefix_length:] not in fresh_backbone
    ]
    if missing_keys:
        raise SystemExit(
            f"{esm_name} does not provide these stored tensors: "
            f"{missing_keys[:5]}"
        )
    mismatched_keys = [
        key for key in backbone_keys
        if not torch.equal(
            state_dicts[0][key], fresh_backbone[key[prefix_length:]]
        )
    ]
    if mismatched_keys:
        raise SystemExit(
            f"stored backbone differs from {esm_name} on "
            f"{len(mismatched_keys)} tensors (e.g. {mismatched_keys[:3]}); "
            "the encoder is NOT reconstructible, aborting"
        )
    print(
        f"""  verified: all {len(backbone_keys)} backbone tensors equal
        {esm_name} bit-for-bit"""
    )
    head_param_count = sum(
        state_dicts[0][key].numel() for key in head_keys
    )
    print(
        f"""  kept: {head_param_count:,} params/member =
        {len(state_dicts) * head_param_count * 4 / 1e6:.2f} MB for the ensemble"""
    )

    compact = {
        "state_dicts": [
            {
                key: state_dicts[member_idx][key].clone()
                for key in head_keys
            }
            for member_idx in range(len(state_dicts))
        ],
        "backbone_stored": False,
        "esm_name": esm_name,
        "head_type": checkpoint["head_type"],
        "max_len": checkpoint["max_len"],
        "y_mean": checkpoint["y_mean"],
        "y_std": checkpoint["y_std"],
        "splits": checkpoint["splits"],
        "metrics_val_log": checkpoint["metrics_val_log"],
        "metrics_val_orig": checkpoint["metrics_val_orig"],
        "metrics_test_log": checkpoint["metrics_test_log"],
        "metrics_test_orig": checkpoint["metrics_test_orig"],
        "derived_from_md5": source_md5,
        "backbone_verified_against": esm_name,
    }
    output_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(output_dir, exist_ok=True)
    torch.save(compact, args.out)
    output_size = os.path.getsize(args.out)
    print(
        f"""wrote {args.out}
        {output_size / 1e6:.2f} MB  ({source_size / output_size:.0f}x smaller)
        md5 {md5(args.out)}"""
    )

if __name__ == "__main__":
    main()
