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

# Basis functions

In NeMoS, basis objects transform input signals into a **design matrix**:
the features a model uses to make predictions.
They can represent non-linear dependence on variables such as position or speed,
or temporal effects such as spike history and stimulus integration.

More formally, a basis is a collection of functions, $\psi_1, \ldots, \psi_n$,
whose weighted sum approximates a relationship of interest:

$$
f(x) \approx \sum_{i=1}^{n} \alpha_i \psi_i(x).
$$

You choose the basis, and the model learns the weights $\alpha_i$.
The choice of basis determines which shapes the model can represent.

For example, to describe how activity depends on position, each basis function
can cover a different part of the environment. Their weighted sum describes
the position-dependent contribution to the model prediction.

In a GLM, this sum contributes to the **linear predictor**, before the inverse
link function maps it to the predicted mean. The relationship can therefore
be non-linear in the input while remaining linear in the fitted weights.

The rest of this page lists the [supported bases](table_basis), shows
their shared [usage](basis-usage), explains how
[evaluation and convolution](basis-types) construct features, and covers
[recordings with disjoint epochs](basis-disjoint-epochs).

```{contents}
:local:
:depth: 2
```

## Supported bases

(table_basis)=
```{eval-rst}

.. role:: raw-html(raw)
    :format: html

.. list-table::
   :header-rows: 1
   :name: table-basis
   :align: center

   * - **Basis**
     - **Kernel visualization**
     - **Examples**
     - **Evaluation/convolution**
     - **Preferred mode**
   * - **B-Spline**
     - .. plot:: scripts/basis_figs.py plot_bspline
          :show-source-link: False
          :height: 80px
     - :ref:`Grid cells <grid_cells_nemos>`
     - :class:`~nemos.basis.BSplineEval` :raw-html:`<br />`
       :class:`~nemos.basis.BSplineConv`
     - 🟢 Eval
   * - **Cyclic B-Spline**
     - .. plot:: scripts/basis_figs.py plot_cyclic_bspline
          :show-source-link: False
          :height: 80px
     - :ref:`Place cells <basis_eval_place_cells>`
     - :class:`~nemos.basis.CyclicBSplineEval` :raw-html:`<br />`
       :class:`~nemos.basis.CyclicBSplineConv`
     - 🟢 Eval
   * - **M-Spline**
     - .. plot:: scripts/basis_figs.py plot_mspline
          :show-source-link: False
          :height: 80px
     - :ref:`Place cells <basis_eval_place_cells>`
     - :class:`~nemos.basis.MSplineEval` :raw-html:`<br />`
       :class:`~nemos.basis.MSplineConv`
     - 🟢 Eval
   * - **Linearly Spaced Raised Cosine**
     - .. plot:: scripts/basis_figs.py plot_raised_cosine_linear
          :show-source-link: False
          :height: 80px
     -
     - :class:`~nemos.basis.RaisedCosineLinearEval` :raw-html:`<br />`
       :class:`~nemos.basis.RaisedCosineLinearConv`
     - 🟢 Eval
   * - **Log Spaced Raised Cosine**
     - .. plot:: scripts/basis_figs.py plot_raised_cosine_log
          :show-source-link: False
          :height: 80px
     - :ref:`Head direction <head_direction_reducing_dimensionality>`
     - :class:`~nemos.basis.RaisedCosineLogEval` :raw-html:`<br />`
       :class:`~nemos.basis.RaisedCosineLogConv`
     - 🔵 Conv
   * - **Fourier Basis** :raw-html:`<sup>*</sup>`
     - .. plot:: scripts/basis_figs.py plot_fourier_basis
          :show-source-link: False
          :height: 80px
     -
     - :class:`~nemos.basis.FourierEval`
     - 🟢 Eval
   * - **Fourier GP** :raw-html:`<sup>*</sup>`
     - .. plot:: scripts/basis_figs.py plot_fourier_gp_basis
          :show-source-link: False
          :height: 80px
     - :doc:`GP regression <../efgp>`
     - :class:`~nemos.basis.FourierGP`
     - 🟢 Eval
   * - **Orthogonalized Exponential Decays**
     - .. plot:: scripts/basis_figs.py plot_orth_exp_basis
          :show-source-link: False
          :height: 80px
     -
     - :class:`~nemos.basis.OrthExponentialEval` :raw-html:`<br />`
       :class:`~nemos.basis.OrthExponentialConv`
     - 🟢 Eval
   * - **Identity Function** :raw-html:`<sup>*</sup>`
     - .. plot:: scripts/basis_figs.py plot_identity_basis
          :show-source-link: False
          :height: 80px
     - :ref:`Custom features <custom-features>`
     - :class:`~nemos.basis.IdentityEval`
     - 🟢 Eval
   * - **Category** :raw-html:`<sup>*</sup>`
     - .. plot:: scripts/basis_figs.py plot_category_basis
          :show-source-link: False
          :height: 80px
     - :ref:`Categorical predictors <categorical_design_matrices>`
     - :class:`~nemos.basis.Category`
     - 🟢 Eval
   * - **History Effects** :raw-html:`<sup>*</sup>`
     - .. plot:: scripts/basis_figs.py plot_history_basis
          :show-source-link: False
          :height: 80px
     - :ref:`Coupled GLM <fully_coupled_glm_how_to>`
     - :class:`~nemos.basis.HistoryConv`
     - 🔵 Conv
   * - **Zero Basis** :raw-html:`<sup>*</sup>` :raw-html:`<br />` *Model selection*
     - .. image:: ../../assets/Empty_set.svg
          :height: 80px
     - :ref:`Model selection <variable_selection>`
     - :class:`~nemos.basis.Zero`
     - 🟢 Eval
   * - **Custom Basis** :raw-html:`<sup>*</sup>`
     -
     - :doc:`Custom basis <../../how_to_guide/define_a_custom_basis>`
     - :class:`~nemos.basis.CustomBasis`
     -

```

\* These bases have their own API.

(basis-usage)=
## Usage

Many basis families provide `Eval` classes, which evaluate functions at
input values, and `Conv` classes, which filter inputs over time.
Both use the same methods to compute features and visualize the basis.

(simple_basis_function)=
### Defining a basis

Choose a [basis family](table_basis), then initialize its `Eval` or `Conv` class:

```{code-cell} ipython3
import numpy as np
import nemos as nmo

eval_basis = nmo.basis.BSplineEval(n_basis_funcs=6, order=4)
conv_basis = nmo.basis.BSplineConv(
    n_basis_funcs=6, order=4, window_size=20
)
```

Both objects use six cubic B-splines (`order=4`). More basis functions
generally allow more flexible shapes, but introduce more coefficients to fit.
The convolution basis also requires a `window_size`, measured in samples.

Other parameters depend on the family; see the class documentation.

(basis-computing-features)=
### Computing features

Call `compute_features` on an input signal, with samples along the first axis:

```{code-cell} ipython3
signal = np.cos(np.linspace(0, 4 * np.pi, 100))

eval_features = eval_basis.compute_features(signal)
conv_features = conv_basis.compute_features(signal)

eval_features.shape, conv_features.shape
```

Both outputs have shape `(100, 6)`: one row per sample and one column per
basis function. Either matrix can be used as model input.

Convolution features contain `NaN` where a complete window is unavailable;
see [Convolution](basis-convolution) for details.

NumPy and JAX arrays use the same interface:

```{code-cell} ipython3
import jax.numpy as jnp

eval_basis.compute_features(jnp.asarray(signal)).shape
```

(basis-pynapple-inputs)=
### Pynapple inputs

For a Pynapple time series, `compute_features` returns a `TsdFrame`
with the input timestamps and time support:

```{code-cell} ipython3
import pynapple as nap

time_series = nap.Tsd(t=np.arange(100) * 0.01, d=signal)
features = eval_basis.compute_features(time_series)

features
```

Convolution is performed separately within each interval of the time
support. See [Handling disjoint epochs](basis-disjoint-epochs) for details.

### Multi-dimensional inputs

For inputs with multiple channels, the first axis represents samples.
Each remaining entry is transformed independently, and the features
are concatenated into a two-dimensional matrix:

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

(basis-visualization)=
### Visualizing a basis

`evaluate_on_grid` returns an evenly spaced grid and the value of each
basis function on that grid:

```{code-cell} ipython3
grid, values = eval_basis.evaluate_on_grid(100)
```

```{code-cell} ipython3
:tags: [hide-input]

import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(grid, values)
ax.set(xlabel="Input value", ylabel="Basis value", title="B-spline basis")
fig.tight_layout()
```

Use this method to inspect the basis functions; use `compute_features`
to transform your data.

(basis-types)=
(eval-vs-conv)=
## Basis types

Evaluation and convolution use the same basis functions differently:
evaluation represents dependence on an input value, while convolution
represents dependence on time lags.

### Evaluation

For a one-dimensional input, an evaluation basis constructs features as

$$
X_{t,i} = \psi_i(x_t).
$$

The model's weighted sum of these features represents a function of the
input value. For example, it can describe how activity varies with position.

For fixed basis support, the features at sample $t$ depend only on $x_t$,
not on neighboring samples.

(basis-support)=
#### Setting the support

By default, bases such as `BSplineEval` determine their input range from
the supplied samples. Set `bounds` to use a fixed range, for example to
keep the same support across experimental sessions:

```{code-cell} ipython3
bounded_basis = nmo.basis.BSplineEval(
    n_basis_funcs=6, bounds=(0.2, 0.8)
)

bounded_basis.compute_features(np.array([0.5, 0.1]))
```

The value `0.5` is within the support; `0.1` is outside it. Samples outside
the bounds return `fill_value`, which defaults to `NaN`.

Compare the default range with explicit bounds:

```{code-cell} ipython3
:tags: [hide-input]

samples = np.linspace(0, 1, 200)

fig, axes = plt.subplots(2, 1, sharex=True, figsize=(5, 4))

axes[0].plot(samples, eval_basis.compute_features(samples))
axes[0].set_title("Support inferred from samples")

axes[1].plot(samples, bounded_basis.compute_features(samples))
axes[1].set(title="Fixed support: (0.2, 0.8)", xlabel="Input value")

fig.tight_layout()
```

(basis-convolution)=
(convolution_background)=
### Convolution

A convolution basis uses its basis functions as temporal filters.
`compute_features` filters each input channel with each function,
producing one feature per filter and channel.

The fitted coefficients combine these filters into a temporal response:

$$
h(\tau) = \sum_{i=1}^{n} \alpha_i \psi_i(\tau),
$$

where $\tau$ denotes the time lag.

`window_size` sets the filter duration in samples. For example, a window
of 10 samples spans 100 ms when samples are 10 ms apart.

Here we construct three features from synthetic spike counts:

```{code-cell} ipython3
rng = np.random.default_rng(10)
spikes = rng.poisson(lam=0.1, size=100)

history_basis = nmo.basis.RaisedCosineLinearConv(
    n_basis_funcs=3, window_size=10
)
history_features = history_basis.compute_features(spikes)

history_features.shape
```

NeMoS computes convolution only where the full window overlaps the input
(`"valid"` mode), then pads with `NaN` to preserve sample alignment.
Missing history is therefore not treated as zero activity.

By default, predictors are causal and exclude the current sample.
Here, the first 10 rows contain `NaN` because a complete history is
unavailable.

#### Causal, anti-causal and acausal predictors

Set `predictor_causality` through `conv_kwargs` to choose the temporal
alignment:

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
:tags: [hide-input]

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

(basis-disjoint-epochs)=
## Handling disjoint epochs

A recording may contain separate trials or intervals divided by gaps.
For Pynapple inputs, NeMoS uses the intervals in `time_support` to
convolve each epoch independently: samples from one epoch never contribute
to features in another.

Here we restrict a spike-count time series to two epochs:

```{code-cell} ipython3
rng = np.random.default_rng(20)
timestamps = np.arange(200) * 0.01
counts = nap.Tsd(
    t=timestamps,
    d=rng.poisson(lam=0.1, size=timestamps.size),
)
epochs = nap.IntervalSet(start=[0.0, 1.0], end=[0.49, 1.49])
epoch_counts = counts.restrict(epochs)

epoch_basis = nmo.basis.RaisedCosineLinearConv(
    n_basis_funcs=3, window_size=10
)
epoch_features = epoch_basis.compute_features(epoch_counts)

epoch_features.shape
```

The output has shape `(100, 3)` and retains the timestamps and time support
of `epoch_counts`.

### Undefined samples at epoch boundaries

Padding is applied separately within each epoch. With the default causal
settings, the first `window_size` samples of **each epoch** contain `NaN`.
In this example, that leaves 20 undefined rows:

```{code-cell} ipython3
invalid = np.isnan(epoch_features.values).any(axis=1)
invalid.sum()
```

Anti-causal predictors leave undefined samples at the end of each epoch;
acausal predictors leave them at both ends.

### Fitting with padded features

NeMoS GLMs exclude samples with `NaN` in the features or observations
when fitting. Pass the aligned features and observations directly:

```{code-cell} ipython3
model = nmo.glm.GLM()
model.fit(epoch_features, epoch_counts)
```

Here, the fit uses the remaining 80 samples. Do not replace the padded
values with zeros: they indicate unavailable history, not an absence of spikes.

:::{note}
Epoch boundaries must be represented in the Pynapple object's `time_support`.
A plain array has no epoch information: concatenating separate epochs before
convolution makes them appear continuous.
:::
