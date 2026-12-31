"""Stage 3 meta-learning over discrete concentration tasks.
Each task runs a few fast-adaptation steps and contributes the first-order gradient of
its query loss."""
import argparse
import copy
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
from custom_loss import PeptideKL

from config import (set_seed, describe_device, VOCAB_CFM,
                    CKPT_DCFM_S2, CKPT_DCFM_META, MAX_LEN)
from discrete_cfm import DiscreteCFMNetwork, net_from_ckpt
from data_utils import (PeptideDataset, load_all_data, normalize_log_conc,
                        get_xt, stratified_t, eval_t_grid, build_meta_tasks,
                        det_loss, cond_sensitivity)
from monitor import TrainMonitor

TRAINABLE_KEYS = ["ada", "c_emb", "cls_emb", "cross_attn", "cross_gate", "null_c"]


def is_trainable(name):
    """Check whether a parameter should be trained."""
    return any(key in name for key in TRAINABLE_KEYS)


def flat_params(module, only_trainable=True):
    """Return trainable parameters and their flat vector."""
    params = [
        param for name, param in module.named_parameters()
        if not only_trainable or param.requires_grad
    ]
    return params, torch.cat([param.detach().reshape(-1) for param in params])


def inner_adapt(
    fast_model,
    support_loader,
    path,
    loss_fn,
    target_conc,
    target_class,
    steps=5,
    lr=1e-2,
    device="cuda",
    clip=1.0,
):
    """Run a few adaptation steps on the trainning set."""
    fast_model.train()
    optimizer = torch.optim.SGD(fast_model.parameters(), lr=lr)
    trajectory = []
    for _ in range(steps):
        losses = []
        for token_ids, _, _, _ in support_loader:
            token_ids = token_ids.to(device)
            batch_size, seq_len = token_ids.shape
            conc_norm = (
                target_conc.expand(batch_size, -1).to(device)
                if target_conc is not None
                else None
            )
            class_ids = target_class.expand(batch_size).to(device)
            t = stratified_t(batch_size, device)
            x0 = torch.randint(
                0, VOCAB_CFM, (batch_size, seq_len), device=device
            )
            x_t = get_xt(path.sample(x0, token_ids, t))
            logits = fast_model(x_t, t, c=conc_norm, cls=class_ids)
            loss = loss_fn(logits, token_ids, x_t, t)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fast_model.parameters(), clip)
            optimizer.step()
            losses.append(loss.item())
        trajectory.append(float(np.mean(losses)))
    return trajectory


def det_grad(
    model,
    dataset,
    indices,
    path,
    loss_fn,
    device,
    target_conc,
    target_class,
    sizes,
    batch_size=64,
    seed=0,
    n_t=8,
):
    """Compute the meta-gradient for one task."""
    model.eval()
    time_grid = eval_t_grid(device)
    step_stride = max(1, len(time_grid) // n_t)
    time_grid = time_grid[::step_stride][:n_t]
    cpu_state = torch.random.get_rng_state()
    cuda_state = None
    if device.type == "cuda":
        cuda_state = torch.cuda.get_rng_state(device)
    torch.manual_seed(seed)
    if cuda_state is not None:
        torch.cuda.manual_seed(seed)
    x0_all = torch.randint(
        0, VOCAB_CFM, (len(indices), MAX_LEN), device=device
    )

    gradient_sum = torch.zeros(sum(sizes), device=device)
    loss_sum, loss_count = 0.0, 0
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start:start + batch_size]
        token_ids, conc_true, _, class_true = dataset[batch_indices]
        token_ids = token_ids.to(device)
        x0 = x0_all[start:start + batch_size]
        batch_len = token_ids.shape[0]
        conc_norm = (
            target_conc.expand(batch_len, -1).to(device)
            if target_conc is not None
            else None
        )
        class_ids = target_class.expand(batch_len).to(device)
        model.zero_grad(set_to_none=True)
        for t_value in time_grid:
            t_batch = torch.full(
                (batch_len,), float(t_value), device=device
            )
            x_t = get_xt(path.sample(x0, token_ids, t_batch))
            raw_loss = loss_fn(
                model(x_t, t_batch, c=conc_norm, cls=class_ids),
                token_ids,
                x_t,
                t_batch,
            )
            (raw_loss / len(time_grid)).backward()
            loss_sum += raw_loss.item()
            loss_count += 1
        gradient_sum += torch.cat([
            (
                param.grad
                if param.grad is not None
                else torch.zeros(param.numel(), device=device)
            ).reshape(-1)
            for param in model.parameters()
            if param.requires_grad
        ])
        model.zero_grad(set_to_none=True)

    torch.random.set_rng_state(cpu_state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state, device)
    return gradient_sum, loss_sum / loss_count


def main():
    """Train the meta-learning model."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", default=CKPT_DCFM_S2)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--inner_steps", type=int, default=5)
    parser.add_argument("--inner_lr", type=float, default=1e-2)
    parser.add_argument(
        "--move_frac",
        type=float,
        default=0.002,
        help="Outer step as a fraction of the trainable-parameter norm.",
    )
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--probe_every", type=int, default=5)
    parser.add_argument("--tag", default="meta_cfm")
    parser.add_argument("--out", default=CKPT_DCFM_META)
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
    dataset = PeptideDataset(seqs, log_concs_norm, cls_ids)

    tasks, probe, skipped = build_meta_tasks(
        log_concs_norm, cls_ids, y_mean, y_std
    )
    print(f"\n{len(tasks)} meta-tasks, held-out probe of {len(probe)} sequences")
    for name, (support_idx, query_idx, meta) in tasks.items():
        conc_um = (
            "  None"
            if meta["conc_um"] is None
            else f"{meta['conc_um']:7.3g}"
        )
        print(
            f"""  {name:16s} sup={len(support_idx):3d}
            qry={len(query_idx):3d}
            cls={meta['cls']} conc={conc_um} uM
            levels={meta['n_levels']}"""
        )
    for name, pool_count, support_count, query_count in skipped:
        print(
            f"""  [skip] {name}: pool={pool_count}
            sup={support_count} qry={query_count}"""
        )
    if not tasks:
        raise RuntimeError("no usable meta-tasks")

    checkpoint = torch.load(args.init, map_location=device)
    model = net_from_ckpt(checkpoint).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    t_emb_scale = float(checkpoint.get("t_emb_scale", 1.0))
    print(f"\nloaded: {args.init} (t_emb_scale={t_emb_scale:g})")

    for name, param in model.named_parameters():
        param.requires_grad = is_trainable(name)
    trainable_params, _ = flat_params(model)
    sizes = [param.numel() for param in trainable_params]
    print(
        f"""trainable parameters: {sum(sizes) / 1e6:.3f}M
        ({len(trainable_params)} tensors)"""
    )

    path = MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=2.0))
    loss_fn = PeptideKL(path)
    trainable_norm = torch.cat([
        param.detach().reshape(-1) for param in trainable_params
    ]).norm().item()
    velocity = torch.zeros(sum(sizes), device=device)
    print(
        f"""trainable-parameter norm: {trainable_norm:.2f},
        per-epoch displacement cap {args.move_frac * trainable_norm:.3f}
        ({args.move_frac:.2%})"""
    )
    monitor = TrainMonitor(tag=args.tag)
    probe_idx = list(probe)
    best_probe = (float("inf"), None, None)
    start_time = time.time()

    epoch_progress = tqdm(
        range(1, args.epochs + 1),
        desc="[Meta]",
        ncols=140,
        leave=True,
    )

    for epoch in epoch_progress:
        theta_before = [
            param.detach().clone() for param in trainable_params
        ]

        gradients, task_stats, base_stats = [], {}, {}
        task_progress = tqdm(
            list(tasks.items()),
            desc=f"  E{epoch:3d}",
            ncols=140,
            leave=False,
            unit="task",
        )

        for task_index, (name, (support_idx, query_idx, meta)) in enumerate(
            task_progress
        ):
            target_conc = (
                torch.tensor([[meta["conc_center"]]])
                if meta["conc_center"] is not None
                else None
            )
            target_class = torch.tensor([meta["cls"]], dtype=torch.long)

            base_loss = det_loss(
                model,
                dataset,
                query_idx,
                path,
                loss_fn,
                device,
                target_conc,
                target_class,
                seed=task_index,
            )
            base_stats[name] = base_loss

            support_loader = DataLoader(
                Subset(dataset, support_idx),
                batch_size=len(support_idx),
                shuffle=True,
            )
            fast_model = copy.deepcopy(model)
            trajectory = inner_adapt(
                fast_model,
                support_loader,
                path,
                loss_fn,
                target_conc,
                target_class,
                steps=args.inner_steps,
                lr=args.inner_lr,
                device=device,
            )

            query_loss = det_loss(
                fast_model,
                dataset,
                query_idx,
                path,
                loss_fn,
                device,
                target_conc,
                target_class,
                seed=task_index,
            )
            task_stats[name] = (trajectory[-1], query_loss)

            task_gradient, _ = det_grad(
                fast_model,
                dataset,
                query_idx,
                path,
                loss_fn,
                device,
                target_conc,
                target_class,
                sizes,
                seed=task_index,
            )
            gradients.append(task_gradient)

            task_progress.set_postfix({
                "task": name[:11],
                "b": f"{base_loss:.3f}",
                "q": f"{query_loss:.3f}",
            })

        direction_matrix = torch.stack(gradients)
        mean_gradient = direction_matrix.mean(0)
        gradient_norms = direction_matrix.norm(dim=1)
        coherence = (
            mean_gradient.norm() / gradient_norms.mean()
        ).item()
        normalized_directions = direction_matrix / gradient_norms[:, None]
        mean_cosine = (
            (normalized_directions @ normalized_directions.T).sum()
            - len(direction_matrix)
        ) / (len(direction_matrix) ** 2 - len(direction_matrix))

        with torch.no_grad():
            direction = (
                -mean_gradient / mean_gradient.norm().clamp_min(1e-12)
            )
            velocity.mul_(args.momentum).add_(
                direction, alpha=1.0 - args.momentum
            )
            step = velocity * (args.move_frac * trainable_norm)
            for param, update in zip(trainable_params, step.split(sizes)):
                param.add_(update.view_as(param))
        movement = (
            torch.cat([
                param.detach().reshape(-1) for param in trainable_params
            ])
            - torch.cat([tensor.reshape(-1) for tensor in theta_before])
        ).norm().item()

        average_base_loss = float(np.mean(list(base_stats.values())))
        average_adapt_loss = float(
            np.mean([stats[1] for stats in task_stats.values()])
        )

        metrics = {
            "meta_loss": average_adapt_loss,
            "base_loss": average_base_loss,
            "adapt_gain": average_base_loss - average_adapt_loss,
            "coherence": coherence,
            "cos_mean": mean_cosine.item(),
            "grad_norm": gradient_norms.mean().item(),
            "gbar_norm": mean_gradient.norm().item(),
            "net_move": movement,
        }
        if epoch % args.probe_every == 0 or epoch == 1:
            probe_total, probe_weight = 0.0, 0
            conc_total, conc_weight = 0.0, 0
            class_total, class_weight = 0.0, 0
            for task_index, (name, (support_idx, query_idx, meta)) in enumerate(
                tasks.items()
            ):
                probe_indices = meta["probe"]
                if len(probe_indices) < 3:
                    continue
                target_conc = (
                    torch.tensor([[meta["conc_center"]]])
                    if meta["conc_center"] is not None
                    else None
                )
                target_class = torch.tensor([meta["cls"]], dtype=torch.long)
                probe_loss = det_loss(
                    model,
                    dataset,
                    probe_indices,
                    path,
                    loss_fn,
                    device,
                    target_conc,
                    target_class,
                    seed=task_index,
                )
                probe_total += probe_loss * len(probe_indices)
                probe_weight += len(probe_indices)
                if meta["conc_center"] is None:
                    class_total += probe_loss * len(probe_indices)
                    class_weight += len(probe_indices)
                else:
                    conc_total += probe_loss * len(probe_indices)
                    conc_weight += len(probe_indices)
            metrics["probe_loss"] = probe_total / max(probe_weight, 1)
            metrics["probe_conc"] = conc_total / max(conc_weight, 1)
            metrics["probe_class"] = class_total / max(class_weight, 1)
            metrics["gen_gap"] = metrics["probe_loss"] - average_base_loss
            labeled_probe = [
                index for index in probe if bool(dataset.has_conc[index])
            ]
            median_conc = float(
                np.median([
                    float(dataset.conc_norm[index])
                    for index in labeled_probe
                ])
            )
            for key, value in cond_sensitivity(
                model,
                dataset,
                labeled_probe[:64],
                path,
                device,
                torch.tensor(
                    [[median_conc]], dtype=torch.float32, device=device
                ),
                None,
                seed=0,
            ).items():
                metrics[f"cond_{key}"] = value

        log_metrics = dict(metrics)
        for name, (support_loss, query_loss) in task_stats.items():
            log_metrics[f"task_{name}_sup"] = support_loss
            log_metrics[f"task_{name}_qry"] = query_loss
            log_metrics[f"task_{name}_base"] = base_stats[name]
        monitor.log(epoch, log_metrics)
        monitor.diagnose_meta(epoch, task_stats)

        gains = {
            name: base_stats[name] - task_stats[name][1] for name in tasks
        }
        best_task = max(gains, key=gains.get)
        worst_task = min(gains, key=gains.get)
        epoch_progress.set_postfix({
            "meta": f"{average_adapt_loss:.4f}",
            "base": f"{average_base_loss:.4f}",
            "coh": f"{coherence:.2f}",
            "gain+": f"{best_task[:8]}:{gains[best_task]:+.2f}",
            "gain-": f"{worst_task[:8]}:{gains[worst_task]:+.2f}",
        })

        if "probe_loss" in metrics and metrics["probe_loss"] < best_probe[0]:
            best_probe = (
                metrics["probe_loss"],
                epoch,
                {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                },
            )

        if epoch == 1 or epoch % 5 == 0:
            tqdm.write(
                f"\nMeta E{epoch:3d}  "
                f"meta={average_adapt_loss:.4f}  "
                f"base={average_base_loss:.4f}  "
                f"gain={average_adapt_loss - average_base_loss:+.4f}  "
                f"coh={coherence:.3f}  cos={mean_cosine:+.3f}  "
                f"move={movement:.4f}"
                + (
                    f"  probe={metrics['probe_loss']:.4f}  "
                    f"gap={metrics['gen_gap']:.4f}"
                    if "probe_loss" in metrics
                    else ""
                )
            )

    print(f"\nmeta-learning done in {time.time() - start_time:.1f}s")
    monitor.save_csv()
    monitor.plot()
    _plot_task_losses(monitor.history, tasks, monitor.log_dir, args.tag)

    if "probe_loss" in monitor.history:
        probe_epochs = monitor.key_epochs["probe_loss"]
        probe_values = monitor.history["probe_loss"]
        best_index = int(np.argmin(probe_values))
        print(
            f"""probe: start {probe_values[0]:.4f} ->
            best epoch={probe_epochs[best_index]} at
            {probe_values[best_index]:.4f}
            (gain {probe_values[0] - probe_values[best_index]:+.4f}) ->
            last epoch={probe_epochs[-1]} at {probe_values[-1]:.4f}"""
        )
        print(
            f"""       concentration tasks
            {monitor.history['probe_conc'][best_index]:.4f}
            class tasks {monitor.history['probe_class'][best_index]:.4f}
            cond_tv={monitor.history['cond_tv'][best_index]:.4f}"""
        )

    use_best = best_probe[1] is not None
    torch.save({
        "state_dict": best_probe[2] if use_best else model.state_dict(),
        "y_mean": y_mean,
        "y_std": y_std,
        "t_emb_scale": t_emb_scale,
        "task_names": list(tasks.keys()),
        "probe_idx": probe_idx,
        "best_probe_epoch": best_probe[1],
        "best_probe_loss": best_probe[0] if use_best else None,
    }, args.out)
    probe_note = (
        f"(probe-best epoch {best_probe[1]}, loss={best_probe[0]:.4f})"
        if use_best
        else "(final weights saved.)"
    )
    print(
        f"""saved: {args.out}
        {probe_note}"""
    )


def _plot_task_losses(history, tasks, log_dir, tag="meta_cfm"):
    """Plot the loss curves for each task."""
    import matplotlib.pyplot as plt

    task_names = list(tasks)
    if not task_names:
        return
    cols, rows = 3, (len(task_names) + 2) // 3
    figure, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3 * rows))
    axes = np.array(axes).flatten()
    for index, task_name in enumerate(task_names):
        axis = axes[index]
        for key, label, color, linestyle in [
            (f"task_{task_name}_base", "base", "C2", "-"),
            (f"task_{task_name}_qry", "query", "C0", "-"),
            (f"task_{task_name}_sup", "support", "C1", "--"),
        ]:
            if key in history:
                axis.plot(
                    history[key],
                    label=label,
                    color=color,
                    linestyle=linestyle,
                )
        axis.set_title(task_name, fontsize=9)
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=7)
    for index in range(len(task_names), len(axes)):
        axes[index].axis("off")
    plt.tight_layout()
    figure_path = os.path.join(log_dir, f"{tag}_task_losses.png")
    plt.savefig(figure_path, dpi=120)
    plt.close()
    print(f"per-task loss figure: {figure_path}")


if __name__ == "__main__":
    main()
