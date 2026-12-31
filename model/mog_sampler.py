"""MOG guidence interface."""
import math
import torch
import torch.nn.functional as F

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from flow_matching.solver import MixtureDiscreteEulerSolver
from flow_matching.utils import ModelWrapper, categorical
from flow_matching.utils.multi_guidance import (
    adaptive_hypercone_filtering,
    euler_sample,
    guided_transition_scoring,
    select_random_weight_vector,
)
from config import PAD_TOKEN, VOCAB_CFM


class MOGArgs:
    def __init__(
        self,
        T=50,
        length=15,
        beta=5.0,
        lambda_=1.0,
        num_div=64,
        alpha_r=0.5,
        eta=1.0,
        Phi_init=math.radians(45.0),
        Phi_min=math.radians(15.0),
        Phi_max=math.radians(75.0),
        tau=0.3,
        is_peptide=False,
        temp_select=False,
        beta_sel=None,
        len_max=None,
    ):
        """Store the multi-objective guidance settings."""
        self.T = T
        self.length = length
        self.beta = beta
        self.lambda_ = lambda_
        self.num_div = num_div
        self.alpha_r = alpha_r
        self.eta = eta
        self.Phi_init = Phi_init
        self.Phi_min = Phi_min
        self.Phi_max = Phi_max
        self.tau = tau
        self.is_peptide = is_peptide
        self.temp_select = temp_select
        self.beta_sel = beta if beta_sel is None else beta_sel
        self.len_max = len_max


class WrappedModel(ModelWrapper):
    def forward(self, x, t, c=None, cls=None, **extras):
        """Return token probabilities for the current sequence and time."""
        logits = self.model(x, t, c=c, cls=cls)
        return torch.softmax(logits, dim=-1)


class MOGSampler:
    def __init__(self, model, args, vocab_size=VOCAB_CFM, schedule_n=2.0):
        """Set up the path, wrapped model, and solver."""
        self.model = model
        self.args = args
        self.path = MixtureDiscreteProbPath(
            scheduler=PolynomialConvexScheduler(n=schedule_n)
        )
        self.wrapped = WrappedModel(model)
        self.solver = MixtureDiscreteEulerSolver(
            model=self.wrapped, path=self.path, vocabulary_size=vocab_size
        )

    @torch.no_grad()
    def _sample_candidate(
        self,
        delta_score,
        accepted_mask,
        valid_mask,
        candidate_tokens,
        fallback_tokens,
    ):
        """Draw the candidate from softmax."""
        candidate_mask = accepted_mask.clone()
        no_accepted = ~candidate_mask.any(dim=-1)
        candidate_mask[no_accepted] = valid_mask[no_accepted]
        no_candidates = ~candidate_mask.any(dim=-1)
        logits = self.args.beta_sel * delta_score.masked_fill(
            ~candidate_mask, -1e9
        )
        probabilities = torch.softmax(logits, dim=-1)
        draws = torch.multinomial(probabilities, num_samples=1).squeeze(-1)
        drawn_tokens = candidate_tokens.gather(1, draws.unsqueeze(1)).squeeze(1)
        return torch.where(no_candidates, fallback_tokens, drawn_tokens)

    @torch.no_grad()
    def sample(
        self,
        x_init,
        score_models,
        importance,
        c=None,
        cls=None,
        verbose=False,
        flow=True,
    ):
        """Generate sequences with guidance or with the plain flow model."""
        if not flow:
            step_size = 1.0 / self.args.T
            time_grid = torch.tensor([0.0, 1.0 - 1e-3], device=x_init.device)
            model_extras = {}
            if c is not None:
                model_extras["c"] = c
            if cls is not None:
                model_extras["cls"] = cls
            return self.solver.sample(
                x_init=x_init,
                step_size=step_size,
                time_grid=time_grid,
                verbose=verbose,
                **model_extras,
            )
        return self._sample_flow(x_init, score_models, importance, c, cls)

    @torch.no_grad()
    def _clamp_len(self, x_t):
        """Set tokens beyond the maximum length to padding."""
        max_length = self.args.len_max
        if max_length is not None and max_length < x_t.shape[1]:
            x_t[:, max_length:] = PAD_TOKEN
        return x_t

    @torch.no_grad()
    def _sample_flow(self, x_init, score_models, importance, c, cls):
        """Generate sequences with multi-objective guided flow sampling."""
        batch_size, seq_len = x_init.shape
        device = x_init.device
        num_steps = self.args.T
        step_size = 1.0 / num_steps
        x_t = x_init.clone()
        weights, _ = select_random_weight_vector(
            len(importance), self.args.num_div
        )
        weights = weights.to(device)
        phi = self.args.Phi_init
        ema_rejection_rate = None
        batch_indices = torch.arange(batch_size, device=device)

        for step in range(num_steps):
            t = torch.tensor(
                [min(step * step_size, 1.0 - 1e-3)], device=device
            )
            probabilities = self.wrapped(
                x_t, t.repeat(batch_size), c=c, cls=cls
            )
            x_1 = categorical(probabilities)
            if step == num_steps - 1:
                x_t = self._clamp_len(x_1)
                break

            scheduler_output = self.path.scheduler(t=t)
            alpha_t = scheduler_output.alpha_t
            d_alpha_t = scheduler_output.d_alpha_t
            rate = (d_alpha_t / (1 - alpha_t)).clamp(max=1e4)

            unguided_rates = rate * probabilities
            (
                guided_rates,
                positions,
                candidate_tokens,
                improvements,
                delta_score,
            ) = guided_transition_scoring(
                x_t,
                unguided_rates,
                weights,
                score_models,
                t,
                importance,
                self.args,
            )
            (
                best_candidate,
                accepted_mask,
                valid_mask,
                phi,
                ema_rejection_rate,
            ) = adaptive_hypercone_filtering(
                improvements,
                candidate_tokens,
                delta_score,
                weights,
                phi,
                self.args,
                ema_rejection_rate=ema_rejection_rate,
            )
            if self.args.temp_select:
                best_candidate = self._sample_candidate(
                    delta_score,
                    accepted_mask,
                    valid_mask,
                    candidate_tokens,
                    best_candidate,
                )
            x_t = euler_sample(
                x_t, positions, best_candidate, guided_rates
            )

            target_one_hot = F.one_hot(x_1, VOCAB_CFM).to(probabilities.dtype)
            target_jump_rates = rate * target_one_hot
            current_one_hot = F.one_hot(x_t, VOCAB_CFM).to(torch.bool)
            target_jump_rates = torch.where(
                current_one_hot,
                torch.zeros_like(target_jump_rates),
                target_jump_rates,
            )
            jump_mask = torch.rand(
                batch_size, seq_len, device=device
            ) < 1 - torch.exp(-step_size * target_jump_rates.sum(dim=-1))
            jump_mask[batch_indices, positions] = False
            x_t = torch.where(jump_mask, x_1, x_t)
            x_t = self._clamp_len(x_t)

        return x_t
