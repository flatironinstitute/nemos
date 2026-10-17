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
nemos_tags:
  model: [GLM, PopulationGLM]
  observation_model: [Poisson]
  regularizer: [Ridge]
  signal: [spike counts]
  topic: [regularization]
  data: simulated
  description: Set a different regularization strength for each feature group, each parameter, or each neuron.
---

```{code-cell} ipython3
:tags: [hide-input]

%matplotlib inline
import warnings

# Ignore the first specific warning
warnings.filterwarnings(
    "ignore",
    message="plotting functions contained within `_documentation_utils` are intended for nemos's documentation.",
    category=UserWarning,
)

# Ignore the second specific warning
warnings.filterwarnings(
    "ignore",
    message="Ignoring cached namespace 'core'",
    category=UserWarning,
)

warnings.filterwarnings(
    "ignore",
    message=(
        "invalid value encountered in div "
    ),
    category=RuntimeWarning,
)
```

(finegrained_regularization)=
# Fine-Grained Regularization

NeMoS allows for regularizing individual parameters with different regularization strengths. By passing a strength whose structure matches the parameters, you can penalize feature groups, single coefficients, or neurons differently. The [regularizers page](regularizers-finegrained-strengths) lists the structures each regularizer accepts; this guide sets them on a model.

## Data with two feature groups

:::{note}
We will store the features in a `dict`, but one can use any [JAX pytree](https://docs.jax.dev/en/latest/pytrees.html), take a look at [the background note on pytrees](pytrees_background) to find out what they are.
:::

```{code-cell} ipython3
import jax.numpy as jnp
import numpy as np
import nemos as nmo

np.random.seed(123)
n_samples = 500

# random design matrix, containing two feature groups: f1 and f2
X = dict(
    f1=0.5*np.random.normal(size=(n_samples, 5)),
    f2=0.5*np.random.normal(size=(n_samples, 2)),
)

# log-rates & weights
b_true = 1.0
w1_true = np.random.uniform(size=(5,))
w2_true = np.random.uniform(size=(2,))

# generate counts (spikes will be (n_samples, )
rate = jnp.exp(jnp.dot(X['f1'], w1_true) + jnp.dot(X['f2'], w2_true)+ b_true)
spikes = np.random.poisson(rate)

print(spikes.shape)
```

## One strength per feature group, or per coefficient

A scalar `regularizer_strength` applies the same strength to all 7 coefficients (the intercept is not regularized). For one strength per feature group, pass a dictionary matching the design matrix:

```{code-cell} ipython3
glm = nmo.glm.GLM(
    regularizer="Ridge",
    regularizer_strength=dict(f1=0.1, f2=0.2)
)
glm.fit(X, spikes)
```

For one strength per coefficient, put an array on a leaf. Leaves can mix the two forms: here every coefficient of `f1` has its own strength, and the coefficients of `f2` share one.

```{code-cell} ipython3
glm = nmo.glm.GLM(
    regularizer="Ridge",
    regularizer_strength=dict(
        f1=[0.1, 0.3, 0.3, 0.1, 1.0],
        f2=0.2
    )
)
glm.fit(X, spikes)
```

The same structures work with [`Lasso`](nemos.regularizer.Lasso). For [`ElasticNet`](nemos.regularizer.ElasticNet), which takes a strength and a ratio, and for [`GroupLasso`](nemos.regularizer.GroupLasso), which takes one strength per group, see the [regularizers page](regularizers-finegrained-strengths).

## One strength per neuron

A [`PopulationGLM`](nemos.glm.PopulationGLM) fits one set of coefficients per neuron, and each leaf of the strength takes one entry per neuron along its last axis:

```{code-cell} ipython3
# we'll create a second neuron with twice the amount of spikes
spikes = jnp.stack([spikes, spikes*2], axis=1)
glm = nmo.glm.PopulationGLM(
    regularizer="Ridge",
    regularizer_strength=dict(
        f1=[[0.1, 0.2], [0.1, 0.2], [0.1, 0.2], [0.1, 0.2], [0.1, 0.2]],
        f2=[[0.1, 0.2], [0.1, 0.2]]
    )
)
glm.fit(X, spikes)
```

For every coefficient (5 in `f1` and 2 in `f2`), two strengths are passed, one for each neuron.
