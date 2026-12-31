"""
Define loss function.
"""
import torch
from flow_matching.loss import MixturePathGeneralizedKL
from config import PAD_TOKEN

def loss_breakdown(kl_none, logits, x_1, x_t, t, pad_weight=0.1):
    """Split the total loss into parts."""
    per_position_loss = kl_none(logits, x_1, x_t, t)
    pad_mask = (x_1 == PAD_TOKEN)
    residue_mask = ~pad_mask
    residue_loss = per_position_loss[residue_mask].mean()
    pad_loss = (
        per_position_loss[pad_mask].mean()
        if pad_mask.any()
        else torch.zeros((), device=per_position_loss.device)
    )
    total = residue_loss + pad_weight * pad_loss

    log_probs = torch.log_softmax(logits, dim=-1)
    entropy = -(log_probs.exp() * log_probs).sum(-1)

    n_residues = residue_mask.sum(1).clamp(min=1)
    n_padding = pad_mask.sum(1)
    per_sample_loss = (
        (per_position_loss * residue_mask).sum(1) / n_residues
        + pad_weight * (per_position_loss * pad_mask).sum(1)
        / n_padding.clamp(min=1)
    )

    breakdown = {
        "res": residue_loss.item(),
        "pad": pad_loss.item(),
        "total": total.item(),
        "res_frac": residue_mask.float().mean().item(),
        "ent": entropy[residue_mask].mean().item(),
    }
    flat_t = t.reshape(-1)
    for label, mask in [
        ("t_lo", flat_t < 1 / 3),
        ("t_mid", (flat_t >= 1 / 3) & (flat_t < 2 / 3)),
        ("t_hi", flat_t >= 2 / 3),
    ]:
        breakdown[label] = (
            per_sample_loss[mask].mean().item() if mask.any() else float("nan")
        )
    return breakdown

class PeptideKL(MixturePathGeneralizedKL):
    """PeptideKL"""

    def __init__(self, path, reduction="mean", pad_weight=0.1):
        """Store the path, reduction, and padding weight."""
        super().__init__(path=path, reduction=reduction)
        self.pad_weight = pad_weight

    def forward(self, logits, x_1, x_t, t):
        """Compute the generalized KL loss."""
        x_1_shape = x_1.shape

        log_p_1t = torch.log_softmax(logits, dim=-1)
        log_p_1t_x1 = torch.gather(
            log_p_1t, dim=-1, index=x_1.unsqueeze(-1)
        )
        log_p_1t_x1 = log_p_1t_x1.view(*x_1_shape)

        p_1t = torch.exp(log_p_1t)
        p_1t_xt = torch.gather(p_1t, dim=-1, index=x_t.unsqueeze(-1))
        p_1t_xt = p_1t_xt.view(*x_1_shape)

        scheduler_output = self.path.scheduler(t)
        jump_coefficient = (
            scheduler_output.d_alpha_t
            / (1 - scheduler_output.alpha_t).clamp(min=1e-5)
        )[(...,) + (None,) * (x_1.dim() - 1)]
        jump_coefficient = jump_coefficient.repeat(1, *x_1_shape[1:])
        delta_x1_xt = (x_t == x_1).to(log_p_1t.dtype)

        loss = -jump_coefficient * (
            p_1t_xt - delta_x1_xt + (1 - delta_x1_xt) * log_p_1t_x1
        )

        if self.reduction == "none":
            return loss
        if self.reduction == "sum":
            return torch.sum(loss)
        if self.reduction != "mean":
            raise ValueError(f"{self.reduction} is not a valid value")

        pad_mask = (x_1 == PAD_TOKEN)
        residue_mask = ~pad_mask
        components = []
        if residue_mask.any():
            components.append(loss[residue_mask].mean())
        if pad_mask.any() and self.pad_weight > 0:
            components.append(self.pad_weight * loss[pad_mask].mean())
        if not components:
            return loss.mean()
        return components[0] if len(components) == 1 else components[0] + components[1]
