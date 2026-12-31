"""Local wiring for the library's multi-objective guidance sampler.
Wraps the CFM network so it fits MixtureDiscreteEulerSolver
"""
import torch

from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from flow_matching.solver import MixtureDiscreteEulerSolver
from flow_matching.utils import ModelWrapper

from config import VOCAB_CFM
from mog_sampler import MOGArgs


class WrappedModel(ModelWrapper):
    """Return softmax probabilities, the format the library solver expects."""

    def forward(self, x, t, **extras):
        """Return token probabilities for the solver."""
        return torch.softmax(self.model(x, t, **extras), dim=-1)


class CFMWithMOG:
    """Run the CFM network through the library's guidance sampler."""

    def __init__(
        self,
        model,
        vocab_size=VOCAB_CFM,
        n_steps=50,
        schedule_n=2.0,
        args=None,
    ):
        """Set up the model wrapper, path, and solver."""
        self.model = model
        self.vocab_size = vocab_size
        self.n_steps = n_steps
        self.args = MOGArgs(T=n_steps) if args is None else args
        self.path = MixtureDiscreteProbPath(
            scheduler=PolynomialConvexScheduler(n=schedule_n)
        )
        self.wrapped = WrappedModel(model)
        self.solver = MixtureDiscreteEulerSolver(
            model=self.wrapped,
            path=self.path,
            vocabulary_size=vocab_size,
        )

    def sample(
        self,
        x_init,
        score_models,
        importance,
        c=None,
        cls=None,
        verbose=False,
    ):
        """Generate sequences with multi-objective guidance."""
        model_extras = {}
        if c is not None:
            model_extras["c"] = c
        if cls is not None:
            model_extras["cls"] = cls

        step_size = 1.0 / self.n_steps
        return self.solver.multi_guidance_sample(
            args=self.args,
            x_init=x_init,
            step_size=step_size,
            verbose=verbose,
            time_grid=torch.tensor(
                [0.0, 1.0 - 1e-3], device=x_init.device
            ),
            score_models=score_models,
            importance=importance,
            **model_extras,
        )
