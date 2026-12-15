---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

(eval-vs-conv)=
(simple_basis_function)=
# Basis types

Many NeMoS basis families provide two variants:

- **`Eval`** evaluates basis functions at each input value, for example to
  represent how activity depends on position.
- **`Conv`** convolves the input with basis functions over a time window,
  for example to represent the effect of spike history.

Both construct a design matrix through `compute_features`. This page explains
their shared interface and the settings specific to each variant.

## Defining a Basis

Choose a family from the [available bases](table_basis), then initialize its
`Eval` or `Conv` class:

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numpy as np
import pynapple as nap

import nemos as nmo

eval_basis = nmo.basis.BSplineEval(n_basis_funcs=6, order=4)
conv_basis = nmo.basis.BSplineConv(
    n_basis_funcs=6, order=4, window_size=20
)
```

Both objects use six cubic B-splines (`order=4`). The convolution basis also
requires a `window_size`, measured in **samples**. Here, each filter spans
20 samples of the input.

Other parameters depend on the family; see the class documentation for
the available options.

### Visualizing the basis

`evaluate_on_grid` returns an evenly spaced grid and the value of each
basis function on that grid:

```{code-cell} ipython3
grid, values = eval_basis.evaluate_on_grid(100)

fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(grid, values)
ax.set(xlabel="Input value", ylabel="Basis value", title="B-spline basis")
fig.tight_layout()
```

Use this method to inspect the basis functions; use `compute_features` to
transform your data.

## Computing Features

### NumPy/JAX Inputs

Pass an array to `compute_features`, with samples along the first axis:

```{code-cell} ipython3
signal = np.cos(np.linspace(0, 4 * np.pi, 100))

eval_features = eval_basis.compute_features(signal)
conv_features = conv_basis.compute_features(signal)

eval_features.shape, conv_features.shape
```

Both outputs have shape `(100, 6)`: one row per sample and one column per
basis function. Their values differ:

- `eval_features[t]` depends only on `signal[t]`.
- `conv_features[t]` depends on a window of the signal.

Convolution preserves the number of samples by padding with `NaN` where
a complete window is unavailable. See [Convolution](basis-convolution) below.

JAX arrays can be passed through the same interface:

```{code-cell} ipython3
import jax.numpy as jnp

eval_basis.compute_features(jnp.asarray(signal)).shape
```

(basis-pynapple-inputs)=
### Pynapple Inputs

For a Pynapple time series, `compute_features` returns a `TsdFrame` with
the input timestamps and time support:

```{code-cell} ipython3
time_series = nap.Tsd(t=np.arange(100) * 0.01, d=signal)
features = eval_basis.compute_features(time_series)

features
```

Convolution is performed separately within each interval of the time
support. See [Handling disjoint epochs](disjoint_epochs.md) for details.

### Multi-dimensional Inputs

For inputs with multiple channels, the first axis still represents samples.
Each remaining entry is transformed independently, and the resulting
features are concatenated into a two-dimensional matrix:

```{code-cell} ipython3
rng = np.random.default_rng(0)
inputs = rng.normal(size=(50, 3, 2))

basis = nmo.basis.RaisedCosineLinearEval(
    n_basis_funcs=5, label="predictor"
)
features = basis.compute_features(inputs)

features.shape
```

The output has shape `(50, 30)`: each of the $3 \times 2$ input channels
produces five features. This transforms channels independently; it does
not create interactions between them.

`split_by_feature` restores the channel dimensions:

```{code-cell} ipython3
basis.split_by_feature(features, axis=1)["predictor"].shape
```

The result has shape `(50, 3, 2, 5)`, with basis functions along the last axis.

Convolution bases follow the same shape convention, filtering each channel
independently:

```{code-cell} ipython3
basis = nmo.basis.RaisedCosineLinearConv(
    n_basis_funcs=5, window_size=6
)
basis.compute_features(inputs).shape
```

## Eval Bases: Setting the Support

By default, bases such as `BSplineEval` determine their input range from
the supplied samples. Set `bounds` to use a fixed range, for example to
keep the same support across experimental sessions:

```{code-cell} ipython3
basis = nmo.basis.BSplineEval(
    n_basis_funcs=6, bounds=(0.2, 0.8)
)

basis.compute_features(np.array([0.5, 0.1]))
```

The value `0.5` is within the support; `0.1` is outside it. Samples outside
the bounds return `fill_value`, which defaults to `NaN`.

The following compares the default range with explicit bounds:

```{code-cell} ipython3
samples = np.linspace(0, 1, 200)
default_basis = nmo.basis.BSplineEval(n_basis_funcs=6)

fig, axes = plt.subplots(2, 1, sharex=True, figsize=(5, 4))

axes[0].plot(samples, default_basis.compute_features(samples))
axes[0].set_title("Support inferred from samples")

axes[1].plot(samples, basis.compute_features(samples))
axes[1].set(title="Fixed support: (0.2, 0.8)", xlabel="Input value")

fig.tight_layout()
```

(basis-convolution)=
(convolution_background)=
## Conv Bases: Convolution

A convolution basis uses its basis functions as temporal filters.
`compute_features` filters the input with each function, producing one
feature per filter and input channel. The model's fitted weights combine
these filters into a temporal response.

`window_size` sets the filter duration in samples. For example, a window
of 10 samples spans 100 ms when samples are 10 ms apart.

Here we construct three features from synthetic spike counts:

```{code-cell} ipython3
rng = np.random.default_rng(10)
spikes = rng.poisson(lam=0.1, size=100)

basis = nmo.basis.RaisedCosineLinearConv(
    n_basis_funcs=3, window_size=10
)
features = basis.compute_features(spikes)

features.shape
```

NeMoS computes convolution only where the full window overlaps the input
(`"valid"` mode), then pads the result with `NaN` to preserve sample
alignment. Missing history is therefore not treated as zero activity.

By default, predictors are causal and exclude the current sample.
For this example, the first 10 rows contain `NaN` because a complete
history is unavailable.

### Causal, Anti-Causal and Acausal Predictors

Set `predictor_causality` through `conv_kwargs` to choose which input
samples contribute to each feature:

| Setting | Input relative to the prediction | Example |
| --- | --- | --- |
| `"causal"` (default) | Past samples | Spike-history effects |
| `"anti-causal"` | Future samples | Activity preceding movement onset |
| `"acausal"` | Samples on both sides | Activity around an event |

These settings describe temporal alignment, not evidence of a causal
relationship.

```{code-cell} ipython3
causalities = ("causal", "anti-causal", "acausal")
features_by_causality = {}

for causality in causalities:
    basis = nmo.basis.RaisedCosineLinearConv(
        n_basis_funcs=3,
        window_size=10,
        conv_kwargs={"predictor_causality": causality},
    )
    features_by_causality[causality] = basis.compute_features(spikes)
```

Compare the features below. Gray regions mark samples where a complete
window is unavailable: at the start for causal predictors, at the end
for anti-causal predictors, and at both ends for acausal predictors.

```{code-cell} ipython3
fig, axes = plt.subplots(3, 1, sharex=True, figsize=(6, 5))
time = np.arange(spikes.size)

for ax, causality in zip(axes, causalities):
    features = features_by_causality[causality]
    invalid = np.isnan(features).any(axis=1)

    ax.plot(time, features)
    ax.vlines(time, -0.1, -0.1 - spikes, color="black", linewidth=1)
    ax.fill_between(
        time,
        0,
        1,
        where=invalid,
        transform=ax.get_xaxis_transform(),
        color="gray",
        alpha=0.2,
        step="mid",
    )
    ax.set_ylabel(causality)

axes[0].set_title("Filtered features; spike counts shown below zero")
axes[-1].set_xlabel("Sample")
fig.tight_layout()
```

For additional convolution settings, see
{func}`~nemos.convolve.create_convolutional_predictor`.
For recordings with gaps or multiple trials, see
[Handling disjoint epochs](disjoint_epochs.md).
