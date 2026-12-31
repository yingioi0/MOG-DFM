import inspect
import math

import torch

from flow_matching.utils import categorical


def generate_simplex_lattice_points(
    num_objectives: int, num_divisions: int
) -> torch.Tensor:
    def build_compositions(parts_left, total_left):
        if parts_left == 1:
            return [[total_left]]
        compositions = []
        for first_part in range(total_left + 1):
            for tail in build_compositions(parts_left - 1, total_left - first_part):
                compositions.append([first_part] + tail)
        return compositions

    compositions = build_compositions(num_objectives, num_divisions)
    weight_vectors = torch.tensor(compositions, dtype=torch.float32) / num_divisions
    return weight_vectors


def select_random_weight_vector(num_objectives: int, num_divisions: int):
    weight_vectors = generate_simplex_lattice_points(
        num_objectives, num_divisions
    )
    weight_index = torch.randint(0, weight_vectors.size(0), (1,)).item()
    random_weights = weight_vectors[weight_index]
    return random_weights, weight_vectors


def z_score_norm(tensor, eps=1e-8):
    mean = tensor.mean(dim=-1, keepdim=True)
    std = tensor.std(dim=-1, unbiased=False, keepdim=True).clamp(min=eps)
    return (tensor - mean) / std


def guided_transition_scoring(
    x_t, u_t, weights, score_models, t, importance, args
):
    batch_size, seq_len, vocab_size = u_t.shape
    device = x_t.device
    guided_rates = u_t.clone()

    positions = torch.randint(
        low=0, high=seq_len, size=(batch_size,), device=device
    )
    batch_indices = torch.arange(batch_size, device=device)
    current_tokens = x_t[batch_indices, positions]

    all_candidate_tokens = (
        torch.arange(vocab_size, device=device)
        .unsqueeze(0)
        .expand(batch_size, vocab_size)
    )
    non_self_mask = all_candidate_tokens != current_tokens.unsqueeze(1)
    candidate_tokens = torch.masked_select(
        all_candidate_tokens, non_self_mask
    ).view(batch_size, vocab_size - 1)

    candidate_sequences = (
        x_t.unsqueeze(1).expand(batch_size, vocab_size, seq_len).clone()
    )
    candidate_sequences = candidate_sequences[non_self_mask].view(
        batch_size, vocab_size - 1, seq_len
    )
    candidate_sequences[batch_indices, :, positions] = candidate_tokens

    flat_candidate_sequences = candidate_sequences.view(
        batch_size * (vocab_size - 1), seq_len
    )
    improvement_columns = []
    with torch.no_grad():
        objective_count = 0
        for score_model in score_models:
            signature = (
                inspect.signature(score_model.forward)
                if hasattr(score_model, "forward")
                else inspect.signature(score_model)
            )
            if "t" in signature.parameters:
                candidate_scores = score_model(flat_candidate_sequences, t)
                base_score = score_model(x_t, t)
            else:
                candidate_scores = score_model(flat_candidate_sequences)
                base_score = score_model(x_t)

            if isinstance(candidate_scores, tuple):
                for output_index in range(len(candidate_scores)):
                    improvement = (
                        candidate_scores[output_index].view(
                            batch_size, vocab_size - 1
                        )
                        - base_score[output_index].unsqueeze(1)
                    )
                    improvement = improvement.float()
                    improvement *= importance[objective_count]
                    improvement_columns.append(improvement.unsqueeze(2))
                    objective_count += 1
            else:
                improvement = candidate_scores.view(
                    batch_size, vocab_size - 1
                ) - base_score.unsqueeze(1)
                improvement = improvement.float()
                improvement *= importance[objective_count]
                improvement_columns.append(improvement.unsqueeze(2))
                objective_count += 1

    improvement_values = torch.cat(improvement_columns, dim=2)
    if args.is_peptide:
        improvement_values[:, :4, :] = -10

    ranks = (
        torch.argsort(torch.argsort(improvement_values, dim=1), dim=1).float()
        + 1
    )
    normalized_ranks = ranks / float(vocab_size - 1)
    mean_normalized_rank = normalized_ranks.mean(dim=2)
    rank_component = z_score_norm(mean_normalized_rank)

    directional_score = (
        improvement_values * weights.view(1, 1, -1)
    ).sum(dim=2)
    direction_component = z_score_norm(directional_score)

    delta_score = rank_component + args.lambda_ * direction_component

    factor = torch.exp(args.beta * delta_score)
    factor = torch.clamp(factor, min=-100, max=100)

    guided_rates[
        batch_indices.unsqueeze(1),
        positions.unsqueeze(1),
        candidate_tokens,
    ] = (
        u_t[
            batch_indices.unsqueeze(1),
            positions.unsqueeze(1),
            candidate_tokens,
        ]
        * factor
    )

    updated_rates = guided_rates[batch_indices, positions, :]
    off_diagonal_sum = (
        updated_rates.sum(dim=1)
        - updated_rates[batch_indices, current_tokens]
    )
    guided_rates[batch_indices, positions, current_tokens] = -off_diagonal_sum

    return (
        guided_rates,
        positions,
        candidate_tokens,
        improvement_values,
        delta_score,
    )


def adaptive_hypercone_filtering(
    improvement_values,
    candidate_tokens,
    delta_score,
    weights,
    phi,
    args,
    ema_rejection_rate=None,
):
    batch_size, num_candidates, num_objectives = improvement_values.shape
    device = improvement_values.device
    epsilon = 1e-8

    improvement_norms = torch.norm(improvement_values.float(), dim=2)
    dot_product = (improvement_values * weights.view(1, 1, -1)).sum(dim=2)
    weight_norm = torch.norm(weights) + epsilon
    cosine_angles = dot_product / (improvement_norms * weight_norm + epsilon)
    cosine_angles = cosine_angles.clamp(-1.0, 1.0)
    angles = torch.acos(cosine_angles)

    valid_mask = angles < math.pi / 2
    accepted_mask = valid_mask & (angles <= phi)

    best_candidate = torch.empty(
        batch_size, dtype=torch.long, device=device
    )
    for batch_index in range(batch_size):
        if valid_mask[batch_index].any():
            if accepted_mask[batch_index].any():
                candidate_index = torch.argmax(
                    delta_score[batch_index].masked_fill(
                        ~accepted_mask[batch_index], float("-inf")
                    )
                )
            else:
                candidate_index = torch.argmax(
                    delta_score[batch_index].masked_fill(
                        ~valid_mask[batch_index], float("-inf")
                    )
                )
            best_candidate[batch_index] = candidate_tokens[
                batch_index, candidate_index
            ]
        else:
            best_candidate[batch_index] = -1

    rejection_rates = []
    for batch_index in range(batch_size):
        valid_candidates = valid_mask[batch_index]
        total_valid = valid_candidates.sum().item()
        if total_valid > 0:
            num_rejected = (
                valid_candidates.sum() - accepted_mask[batch_index].sum()
            ).item()
            rejection_rates.append(num_rejected / total_valid)
    if len(rejection_rates) > 0:
        mean_rejection_rate = sum(rejection_rates) / len(rejection_rates)
    else:
        mean_rejection_rate = 0.0

    if ema_rejection_rate is None:
        ema_rejection_rate = args.tau

    if valid_mask.any():
        updated_ema_rejection_rate = (
            args.alpha_r * ema_rejection_rate
            + (1 - args.alpha_r) * mean_rejection_rate
        )
        updated_phi = phi * torch.exp(
            torch.tensor(
                args.eta * (updated_ema_rejection_rate - args.tau),
                device=device,
            )
        )
        updated_phi = updated_phi.clamp(args.Phi_min, args.Phi_max).item()
    else:
        updated_ema_rejection_rate = ema_rejection_rate
        updated_phi = phi

    return (
        best_candidate,
        accepted_mask,
        valid_mask,
        updated_phi,
        updated_ema_rejection_rate,
    )


def get_best_candidate(improvement_values, candidate_tokens, delta_score):
    batch_size = improvement_values.shape[0]
    device = improvement_values.device
    best_candidate = torch.empty(
        batch_size, dtype=torch.long, device=device
    )

    for batch_index in range(batch_size):
        candidate_index = torch.argmax(delta_score[batch_index])
        best_candidate[batch_index] = candidate_tokens[
            batch_index, candidate_index
        ]

    return best_candidate


def euler_sample(x_t, positions, best_candidate, guided_rates):
    batch_size = guided_rates.shape[0]
    device = x_t.device
    rates = torch.zeros_like(guided_rates)

    valid_mask = best_candidate != -1
    if valid_mask.any():
        valid_indices = torch.nonzero(valid_mask).squeeze(-1)
        rates[
            valid_indices,
            positions[valid_indices],
            best_candidate[valid_indices],
        ] = guided_rates[
            valid_indices,
            positions[valid_indices],
            best_candidate[valid_indices],
        ]

    intensity = torch.zeros(batch_size, device=device)
    if valid_mask.any():
        intensity[valid_indices] = rates[
            valid_indices, positions[valid_indices]
        ].sum(dim=-1)

    jump_probability = 1 - torch.exp(-1 * intensity)

    uniform_draw = torch.rand(batch_size, device=device)

    jump_decision = (uniform_draw < jump_probability) & valid_mask

    x_t[jump_decision, positions[jump_decision]] = best_candidate[
        jump_decision
    ]

    return x_t
