"""Lazy import of data generating functions."""

from ._simulated import (
    tuned_bernoulli,
    tuned_categorical,
    tuned_gamma,
    tuned_gaussian,
    tuned_negative_binomial,
    tuned_poisson,
)

__all__ = [
    "tuned_bernoulli",
    "tuned_categorical",
    "tuned_poisson",
    "tuned_negative_binomial",
    "tuned_gamma",
    "tuned_gaussian",
]
