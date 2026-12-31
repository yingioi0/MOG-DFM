"""Two-stage discrete flow matching training for peptides.
Stage 1 is unconditional; Stage 2 adds concentration and class conditions."""
import argparse
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
for _path in (PROJECT_ROOT, TRAIN_DIR):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from custom_loss import PeptideKL, loss_breakdown

from config import (set_seed, describe_device, VOCAB_CFM,
                    CKPT_DCFM_S1, CKPT_DCFM_S2, AMINO_ACIDS, MAX_LEN,
                    NULL_CLASS, C_JITTER)
from discrete_cfm import DiscreteCFMNetwork
from data_utils import (PeptideDataset, load_all_data,
                        normalize_log_conc, ids_to_seq, get_xt, stratified_t,
                        build_meta_tasks, det_loss, cond_sensitivity)
from monitor import TrainMonitor


@torch.no_grad()
def diag_sample(
    model,
    n=64,
    max_len=32,
    steps=20,
    device="cuda",
    c=None,
    cls=None,
):
    """Sample sequences for diagnostics."""
    cpu_state = torch.random.get_rng_state()
    cuda_state = (
        torch.cuda.get_rng_state(device)
        if device.type == "cuda"
        else None
    )
    samples = _diag_sample_inner(
        model, n, max_len, steps, device, c, cls
    )
    torch.random.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, device)
    return samples


def _diag_sample_inner(model, n, max_len, steps, device, c, cls):
    """Sample sequences with the flow solver."""
    from flow_matching.path import MixtureDiscreteProbPath
    from flow_matching.path.scheduler import PolynomialConvexScheduler
    from flow_matching.solver import MixtureDiscreteEulerSolver
    from flow_matching.utils import ModelWrapper

    was_training = model.training
    model.eval()

    class ProbabilityWrapper(ModelWrapper):
        def forward(self, x, t, **extras):
            """Return token probabilities for the solver."""
            return torch.softmax(self.model(x, t, c=c, cls=cls), dim=-1)

    path = MixtureDiscreteProbPath(
        scheduler=PolynomialConvexScheduler(n=2.0)
    )
    solver = MixtureDiscreteEulerSolver(
        model=ProbabilityWrapper(model),
        path=path,
        vocabulary_size=VOCAB_CFM,
    )

    x_init = torch.randint(0, VOCAB_CFM, (n, max_len), device=device)

    step_size = 1.0 / steps
    time_grid = torch.tensor([0.0, 1.0 - 1e-3], device=device)

    with torch.no_grad():
        x_1 = solver.sample(
            x_init=x_init,
            step_size=step_size,
            time_grid=time_grid,
            verbose=False,
        )

    if was_training:
        model.train()
    return [ids_to_seq(row.cpu().numpy()) for row in x_1]


def diag_metrics(seqs):
    """Compute metrics for the sampled sequences."""
    valid = [
        seq for seq in seqs
        if len(seq) >= 3 and all(residue in AMINO_ACIDS for residue in seq)
    ]
    if not valid:
        return {
            key: 0.0
            for key in [
                "cys_frac",
                "lys_frac",
                "mean_len",
                "unique_frac",
                "hydrophobic_frac",
                "charge_mean",
                "n_valid",
            ]
        }
    total_len = sum(len(seq) for seq in valid)
    hydrophobic = set("AVLIMFWY")
    return {
        "cys_frac": sum(seq.count("C") for seq in valid) / max(total_len, 1),
        "lys_frac": sum(seq.count("K") for seq in valid) / max(total_len, 1),
        "mean_len": float(np.mean([len(seq) for seq in valid])),
        "unique_frac": len(set(valid)) / len(valid),
        "hydrophobic_frac": sum(
            sum(1 for residue in seq if residue in hydrophobic)
            for seq in valid
        ) / max(total_len, 1),
        "charge_mean": float(np.mean([
            seq.count("K") + seq.count("R")
            - seq.count("D") - seq.count("E")
            for seq in valid
        ])),
        "n_valid": len(valid),
    }


def main():
    """Train the flow matching model."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, default=1, choices=[1, 2])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--init", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--diag_every",type=int,default=40,
        help=("""Run diagnostics every N epochs."""),)
    parser.add_argument("--clip_norm", type=float, default=1.0)
    parser.add_argument("--pad_weight", type=float, default=0.1)
    parser.add_argument("--t_emb_scale", type=float, default=1000.0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    set_seed(42)
    device = (
        describe_device()
        if args.device is None
        else torch.device(args.device)
    )

    seqs, log_concs, cls_ids = load_all_data()
    log_concs_norm, y_mean, y_std = normalize_log_conc(log_concs)

    n_labeled = int(np.sum(~np.isnan(log_concs)))
    n_total = len(seqs)
    print(
        f"""\nwith concentration label: {n_labeled},
        without: {n_total - n_labeled}"""
    )
    print(f"y_mean={y_mean:.3f}, y_std={y_std:.3f}")

    if args.stage == 1:
        use_condition = False
        epochs = args.epochs or 80
        out = args.out or CKPT_DCFM_S1
        print(f"[Stage 1] unconditional pretraining ({n_total} sequences)")
    else:
        use_condition = True
        epochs = args.epochs or 150
        out = args.out or CKPT_DCFM_S2
        print("[Stage 2] conditional fine-tuning (with cond_drop)")

    dataset = PeptideDataset(seqs, log_concs_norm, cls_ids)
    _, probe, _ = build_meta_tasks(
        log_concs_norm, cls_ids, y_mean, y_std
    )
    probe_set = set(probe)
    train_idx = [
        index for index in range(len(dataset)) if index not in probe_set
    ]
    print(
        f"""held-out probe: {len(probe_set)} sequences,
        training on {len(train_idx)}"""
    )
    loader = DataLoader(
        Subset(dataset, train_idx),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
    )

    probe_labeled = [
        index for index in probe if bool(dataset.has_conc[index])
    ]
    c_val_norm = (-1.5 - y_mean) / y_std
    print(
        f"probe sequences with a concentration label: {len(probe_labeled)}")
    model = DiscreteCFMNetwork(t_scale=args.t_emb_scale).to(device)
    if args.init and os.path.exists(args.init):
        checkpoint = torch.load(args.init, map_location=device)
        state_dict = checkpoint["state_dict"]
        reference_state = model.state_dict()
        reshaped_keys = [
            key for key, value in state_dict.items()
            if key in reference_state
            and reference_state[key].shape != value.shape
        ]
        for key in reshaped_keys:
            print(
                f"""[re-init] {key}: {tuple(state_dict[key].shape)} ->
                {tuple(reference_state[key].shape)}"""
            )
            state_dict.pop(key)
        load_result = model.load_state_dict(state_dict, strict=False)
        if (
            load_result.missing_keys != reshaped_keys
            or load_result.unexpected_keys
        ):
            raise RuntimeError(
                f"checkpoint parameter mismatch: "
                f"missing={load_result.missing_keys} "
                f"unexpected={load_result.unexpected_keys}"
            )
        print(f"loaded: {args.init}")
        init_scale = float(checkpoint.get("t_emb_scale", 1.0))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )
    path = MixtureDiscreteProbPath(
        scheduler=PolynomialConvexScheduler(n=2.0)
    )
    loss_fn = PeptideKL(path, pad_weight=args.pad_weight)
    kl_none = PeptideKL(path, reduction="none")

    monitor = TrainMonitor(tag=args.tag or f"dcfm_stage{args.stage}")
    start_time = time.time()

    epoch_progress = tqdm(
        range(1, epochs + 1),
        desc=f"[DCFM-S{args.stage}]",
        ncols=140,
        leave=True,
    )

    for epoch in epoch_progress:
        batch_progress = tqdm(
            loader,
            desc=f"  E{epoch:3d}",
            ncols=140,
            leave=False,
            unit="batch",
        )

        model.train()
        train_loss_sum, num_batches = 0.0, 0
        diagnostic_values = {}
        num_clipped = 0
        run_diagnostics = (
            epoch % args.diag_every == 0 or epoch == 1
        )

        for token_ids, conc_norm, has_conc, class_ids in batch_progress:
            token_ids = token_ids.to(device)
            conc_norm = conc_norm.to(device)
            has_conc = has_conc.to(device)
            class_ids = class_ids.to(device)
            batch_size, seq_len = token_ids.shape

            t = stratified_t(batch_size, device)
            x0 = torch.randint(
                0, VOCAB_CFM, (batch_size, seq_len), device=device
            )
            x_t = get_xt(path.sample(x0, token_ids, t))

            if not use_condition:
                cond_drop = torch.ones(batch_size, device=device)
                conc_input = None
                class_input = None
            else:
                cond_drop = (
                    torch.rand(batch_size, device=device) < 0.1
                ).float()
                cond_drop = torch.where(
                    has_conc, cond_drop, torch.ones_like(cond_drop)
                )
                conc_input = conc_norm + C_JITTER * torch.randn_like(conc_norm)
                class_input = class_ids.clone()
                class_drop_mask = torch.rand(batch_size, device=device) < 0.1
                class_input = torch.where(
                    class_drop_mask,
                    torch.full_like(class_input, NULL_CLASS),
                    class_input,
                )

            logits = model(
                x_t,
                t,
                c=conc_input,
                cls=class_input,
                cond_drop=cond_drop,
            )

            loss = loss_fn(logits, token_ids, x_t, t)

            optimizer.zero_grad()
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.clip_norm
            )
            num_clipped += float(gradient_norm) > args.clip_norm
            optimizer.step()

            if run_diagnostics:
                with torch.no_grad():
                    breakdown = loss_breakdown(
                        kl_none,
                        logits,
                        token_ids,
                        x_t,
                        t,
                        pad_weight=loss_fn.pad_weight,
                    )
                for name, value in breakdown.items():
                    diagnostic_values.setdefault(name, []).append(value)
            diagnostic_values.setdefault("gnorm", []).append(
                float(gradient_norm)
            )
            train_loss_sum += loss.item()
            num_batches += 1
            batch_progress.set_postfix({"loss": f"{loss.item():.4f}"})

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        average_loss = train_loss_sum / max(num_batches, 1)

        def mean_diagnostic(name):
            """Return the mean of one diagnostic metric."""
            values = diagnostic_values.get(name)
            return float(np.nanmean(values)) if values else float("nan")

        epoch_metrics = {
            "loss": average_loss,
            "lr": current_lr,
            "loss_res": mean_diagnostic("res"),
            "loss_pad": mean_diagnostic("pad"),
            "loss_t_lo": mean_diagnostic("t_lo"),
            "loss_t_mid": mean_diagnostic("t_mid"),
            "loss_t_hi": mean_diagnostic("t_hi"),
            "ent": mean_diagnostic("ent"),
            "res_frac": mean_diagnostic("res_frac"),
            "grad_norm": mean_diagnostic("gnorm"),
            "clip_hit_frac": num_clipped / max(num_batches, 1),
        }

        if run_diagnostics:
            unconditional_samples = diag_sample(
                model, n=64, max_len=32, steps=20, device=device
            )
            unconditional_metrics = diag_metrics(unconditional_samples)

            epoch_metrics["val_loss"] = det_loss(
                model,
                dataset,
                probe,
                path,
                loss_fn,
                device,
                None,
                None,
                seed=0,
            )

            conditional_diagnostics = {}
            if use_condition:
                epoch_metrics["val_loss_c"] = det_loss(
                    model,
                    dataset,
                    probe_labeled,
                    path,
                    loss_fn,
                    device,
                    None,
                    None,
                    seed=0,
                    use_data_c=True,
                )
                sensitivity = cond_sensitivity(
                    model,
                    dataset,
                    probe_labeled,
                    path,
                    device,
                    torch.tensor([[c_val_norm]]).to(device),
                    None,
                    seed=0,
                )
                for key, value in sensitivity.items():
                    epoch_metrics[f"cond_{key}"] = value
                for class_name, class_id in [
                    ("hyd", 1),
                    ("cat", 2),
                    ("amp", 3),
                ]:
                    test_conc = torch.full(
                        (32, 1), c_val_norm, device=device
                    )
                    test_class = torch.full(
                        (32,),
                        class_id,
                        dtype=torch.long,
                        device=device,
                    )
                    class_samples = diag_sample(
                        model,
                        n=32,
                        max_len=32,
                        steps=20,
                        device=device,
                        c=test_conc,
                        cls=test_class,
                    )
                    class_metrics = diag_metrics(class_samples)
                    conditional_diagnostics[f"{class_name}_len"] = (
                        class_metrics["mean_len"]
                    )
                    conditional_diagnostics[f"{class_name}_cys"] = (
                        class_metrics["cys_frac"]
                    )

            monitor.log(epoch, epoch_metrics)
            monitor.log_diag(
                epoch,
                {**unconditional_metrics, **conditional_diagnostics},
            )

            monitor.diagnose(
                epoch, {**unconditional_metrics, "loss": average_loss}
            )

            tqdm.write(
                f"\nE{epoch:3d}  loss={average_loss:.4f}  "
                f"val={epoch_metrics['val_loss']:.4f}  "
                f"t(lo/mid/hi)="
                f"{epoch_metrics['loss_t_lo']:.2f}/"
                f"{epoch_metrics['loss_t_mid']:.2f}/"
                f"{epoch_metrics['loss_t_hi']:.2f}  "
                f"ent={epoch_metrics['ent']:.3f}  "
                f"clip={epoch_metrics['clip_hit_frac']:.0%}"
                + (
                    f"  val_c={epoch_metrics['val_loss_c']:.4f}  "
                    f"cond_tv={epoch_metrics['cond_tv']:.4f}"
                    if use_condition
                    else ""
                )
            )
            tqdm.write(
                f"  [unconditional sample] "
                f"Cys={unconditional_metrics['cys_frac']:.3f}  "
                f"Lys={unconditional_metrics['lys_frac']:.3f}  "
                f"len={unconditional_metrics['mean_len']:.1f}  "
                f"q={unconditional_metrics['charge_mean']:+.1f}  "
                f"uniq={unconditional_metrics['unique_frac']:.2f}"
            )
            tqdm.write(f"  samples: {unconditional_samples[:3]}")
            if conditional_diagnostics:
                tqdm.write(
                    f"  [conditional sample] "
                    f"hyd_len="
                    f"{conditional_diagnostics.get('hyd_len', 0):.1f}  "
                    f"cat_len="
                    f"{conditional_diagnostics.get('cat_len', 0):.1f}  "
                    f"amp_len="
                    f"{conditional_diagnostics.get('amp_len', 0):.1f}"
                )

            epoch_progress.set_postfix({
                "loss": f"{average_loss:.4f}",
                "Cys": f"{unconditional_metrics['cys_frac']:.2f}",
                "Lys": f"{unconditional_metrics['lys_frac']:.2f}",
                "len": f"{unconditional_metrics['mean_len']:.1f}",
            })
        else:
            monitor.log(epoch, epoch_metrics)
            epoch_progress.set_postfix({"loss": f"{average_loss:.4f}"})

    print(f"\ntraining done in {time.time() - start_time:.1f}s")
    monitor.save_csv()
    monitor.plot()

    torch.save({
        "state_dict": model.state_dict(),
        "stage": args.stage,
        "use_cond": use_condition,
        "y_mean": y_mean,
        "y_std": y_std,
        "max_len": MAX_LEN,
        "t_emb_scale": args.t_emb_scale,
    }, out)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
