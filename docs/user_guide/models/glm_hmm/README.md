---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
kernelspec:
  name: python3
  display_name: Python 3 (ipykernel)
  language: python
---

(glm-hmm-user-guide)=
# Generalized Linear Model - Hidden Markov Model (GLM-HMM)

## Overview

GLM-HMMs, also known as input-output HMM models (Bengio & Frasconi, 1995) [1], is probabilistic model in which a time series of observables, such as behavioral responses (e.g. (Ashwood et al., 2022) [2]) or neural spike counts (Escola et al., 2011) [3], are modeled as a GLM whose weights switch according to an unobservable [hidden Markov model (HMM)](https://en.wikipedia.org/wiki/Hidden_Markov_model).

The HMM dynamics governs how the latent states evolve through time, while the hidden state determine which of set of weights of the GLM is active at a given time point.

The parameters of both the GLM and the GMM are learned via the [Expectation Maximization (EM) algorithm](https://en.wikipedia.org/wiki/Expectation%E2%80%93maximization_algorithm), an alternating procedure that switches between inferring the posterior probabilities of the latent states at each time point given all the observations (E-step) with the maximization of the expected log-likelihood of the model in terms of the parameters.

## Initializing a GLM object

Every argument of [`GLMHMM`](nemos.glm.GLMHMM) has a default value, except for the number of hidden states. If no other argument is specified, the model is a [Bernoulli](nemos.observation_model.BernoulliObservations) GLM-HMM with a [Ridge](nemos.regularizer.Ridge) regularization.

```{code-cell} ipython3
import nemos as nmo

n_states = 3
nmo.glm_hmm.GLMHMM(n_states)
```

The arguments specify:

- The number of hidden states.
- The data: the observation model and the inverse link function.
- The estimation of the parameters: the regularizer for the GLM coefficients, the [Dirichlet prior](https://en.wikipedia.org/wiki/Dirichlet_distribution) for the HMM parameters, the solver, the e-step implementation.

[Model configurations](glm-model-configuration) explains each argument.

```{code-cell} ipython3
import numpy as np

n_states = 4
# Dirichelet's alpha parameters
alpha_init_proba = np.array([1, 2, 2, 1.4])
alpha_trans_proba = np.ones((n_states, n_states))

model = nmo.glm_hmm.GLMHMM(
    n_states,
    observation_model="Gamma",
    regularizer="Lasso",
    dirichlet_initial_proba=alpha_init_proba,
    dirichlet_transition_proba=alpha_trans_proba,
    regularizer_strength=0.1,
    solver_name="ProximalNewton",
    estep_type="associative", # faster on GPU, usually slower on CPU
)
model
```

(glm-input-types)=

## Inputs

`y` is always an array. `X` can be an array, or a container of arrays with one group of predictors per leaf. JAX calls this container a [PyTree](https://docs.jax.dev/en/latest/pytrees.html) of arrays. The supported array formats are [numpy](https://numpy.org/), [jax](https://docs.jax.dev/), and [pynapple](https://www.pynapple.org) time series.

In addition to `X` and `y`, users can specify a `session_starts` vector indicating when a new Markov chain starts. Each individual session is modelled as an independent draw of the same GLM-HMM model: it shares the parameters with the other sessions, but it is a new draw of the markov chain. This is useful to fit jointly behavior over multiple experimental sessions, or neural recordings over multiple trials.

### Arrays


`X` has shape `(n_samples, n_features)` and `y` has shape `(n_samples,)`. Each of them can be a NumPy array, a JAX array, or a [pynapple](https://www.pynapple.org) time series.


#### NumPy

```{code-cell} ipython3
# X of shape (n_samples, n_features), y of shape (n_samples,)
X, y = nmo.datasets.tuned_bernoulli(n_samples=500)  # JAX arrays

X_np, y_np = np.asarray(X), np.asarray(y)


model_np = nmo.glm_hmm.GLMHMM(3).fit(X_np, y_np)
```

The fitted parameters and the output of `decode_state`, `filter_proba`, `decode_proba` and `simulate` are JAX arrays, also for a NumPy input.

```{code-cell} ipython3
type(model_np.decode_state(X_np, y_np))
```

#### JAX


`fit` gives the same parameters for JAX arrays and for NumPy arrays.

```{code-cell} ipython3
import jax.numpy as jnp

model_jax = nmo.glm_hmm.GLMHMM(3).fit(X, y)

model_np = nmo.glm_hmm.GLMHMM(3).fit(X_np, y_np)

np.allclose(model_jax.coef_, model_np.coef_)
```

#### Pynapple


`fit` also accepts [pynapple](https://www.pynapple.org) time series. A [pynapple](https://www.pynapple.org) object stores the timestamps with the values. It also stores a time support, which records the epochs of the session that the samples come from.

```{code-cell} ipython3
import pynapple as nap


# suppress jax to numpy conversion warning

nap.nap_config.suppress_conversion_warnings = True


# 10 ms bins

time = np.arange(X.shape[0]) / 100


# two epochs of different duration, labeled by trial type

epochs = nap.IntervalSet(

    start=[0.0, 3.0],

    end=[1.5, 5.],

    metadata={"contrast": ["high", "low"]},

)


predictors = nap.TsdFrame(t=time, d=np.asarray(X), time_support=epochs)

counts = nap.Tsd(t=time, d=np.asarray(y), time_support=epochs)


model_nap = nmo.glm_hmm.GLMHMM(3).fit(predictors, counts)

model_nap
```

If the input is a [pynapple](https://www.pynapple.org) object, [`predict`](nemos.glm.GLM.predict) and [`simulate`](nemos.glm.GLM.simulate) return a [pynapple](https://www.pynapple.org) object.


### PyTrees


`X` can also be a PyTree of arrays, with one leaf per group of predictors. All leaves must have the same number of samples. You do not need to concatenate the groups into a single design matrix. The coefficients have the same structure as `X`. Examples of PyTrees are dictionaries, lists, and your own classes registered as PyTree nodes.


With a dictionary:

```{code-cell} ipython3
X_dict = {"stimulus": X[:, :4], "history": X[:, 4:]}


model_dict = nmo.glm_hmm.GLMHMM(3).fit(X_dict, y)


model_dict.coef_
```

JAX flattens a dictionary in sorted key order. Thus, `history` comes before `stimulus`, whatever the order of the keys in the dictionary.


With a list:

```{code-cell} ipython3
# swap array order to match dict print order

model_list = nmo.glm_hmm.GLMHMM(3).fit([X[:, 4:], X[:, :4]], y)


model_list.coef_
```

With your own class, registered as a PyTree node:

```{code-cell} ipython3
import equinox as eqx

from jax import Array


class Input(eqx.Module):

    stimulus: Array

    history: Array



model_eqx = nmo.glm_hmm.GLMHMM(3).fit(Input(X[:, :4], X[:, 4:]), y)


model_eqx.coef_
```

The leaves can be [pynapple](https://www.pynapple.org) objects. In this case, the predicted rate keeps the time axis.

```{code-cell} ipython3
X_nap_tree = [predictors[:, :4], predictors[:, 4:]]


model_nap_tree = nmo.glm_hmm.GLMHMM(3).fit(X_nap_tree, counts)


model_nap_tree.smooth_proba(X_nap_tree, counts)
```

### Multiple Sessions

When modelling multiple sessions, for instance the behavior of a subject over the course of multiple days of experiment, you can specify the session boundaries. Each session is treated as an independent draw of the Markov chain sharing the parameters with the other sessions.

Session boundaries can be specified

- By providing the `session_starts` parameter to `fit`.
- As the `time_support` of `X` or `y` when `session_starts` is not provided explicitly. If both arrays are pynapple the `time_support` must match.

`session_starts` can be:
- A boolean vector of shape `n_samples`, `True` when a new session start happen, `False` otherwise.

```{code-cell} ipython3

n_sampels = len(y)

# define 3 sessions:
# - (0, n_samples/3)
# - (n_samples/3, 2/3 * n_samples)
# - (2/3 * n_samples, n_sample)
starts_bool = np.zeros(n_sampels, dtype=bool)
starts_bool[[n_sampels // 3, 2 * n_sampels // 3]] = True

# fit
model_bool = nmo.glm_hmm.GLMHMM(3).fit(X, y, session_starts=starts_bool)
```

- An integer vector of shape `n_sessions`, each value representing a session start index.

```{code-cell} ipython3

# define 3 sessions:
# - (0, n_samples/3)
# - (n_samples/3, 2/3 * n_samples)
# - (2/3 * n_samples, n_sample)
starts_idx = np.array([n_sampels // 3, 2 * n_sampels // 3])

# fit
model_bool = nmo.glm_hmm.GLMHMM(3).fit(X, y, session_starts=starts_idx)
```

- A `pynapple.IntervalSet` object, which is an array of starts and ends in seconds marking disjoint epochs. An `IntervalSet` is only allowed when `X` or `y` is a pynapple time-series.

```{code-cell} ipython3

# session boundaries in seconds
tend = counts.time_support.end[-1]
boundaries = np.array([0, tend/3, 2*tend/3, tend])

# epochs must be non-overlapping, subtract a small dt to the ends
ep = nap.IntervalSet(start=boundaries[:-1], end=boundaries[1:]-1e-6)

# intersect with time support to make sure each ep is contiguous
ep.intersect(counts.time_support)
print(ep)

# fit
model_nap = nmo.glm_hmm.GLMHMM(3).fit(predictors, counts, session_starts=ep)
```

## Methods

[`fit`](nemos.glm_hmm.GLMHMM.fit) estimates the parameters and returns the model. You can call it directly on the constructor.

```{code-cell} ipython3
model = nmo.glm_hmm.GLMHMM(3).fit(X, y)
model
```

#### Fitted attributes

The fit stores the estimated quantities as attributes with a trailing underscore.

```{code-cell} ipython3
# GLM parameters
print(f"coef_:       {model.coef_.shape}")
print(f"intercept_:  {model.intercept_.shape}")

# HMM parameters
print(f"initial_prob_: {model.initial_prob_}")
print(f"transition_prob_: {model.transition_prob_}")

# Other attributes
print(f"dof_resid_:  {model.dof_resid_}")

```

- `coef_`: `(n_features, n_states)`, where `n_features` is the number of columns of the design matrix.
- `intercept_`: `(n_states,)` the baseline, on the scale of the linear term.
- `initial_prob_`: `(n_states,)` the initial probability of each state, sums to 1.
- `transition_prob_`: `(n_states, n_states)` the transition probability. Entry `[i, j]` represents the probability of transitioning from state `i` to state `j`.
- `dof_resid_`: the residual degrees of freedom.
- `solver_state_`: the state of the EM at the end of the fit.

Observation models with an extra parameter add one attribute for it, see [Extra parameters of the distribution](glm-extra-params). Setting a different observation model or inverse link resets every fitted attribute to `None`.

```{code-cell} ipython3
import copy

model_poisson = copy.deepcopy(model)
model_poisson.observation_model = "Poisson"
print(f"coef_: {model_poisson.coef_}")
```

#### Missing values treatment

Missing values (samples with a NaN in `X` or `y`) are allowed at the start or end of a session.


```{code-cell} ipython3
X_nan = np.asarray(X).copy()

# invalid, missing value not at session start
X_nan[:10] = np.nan
X_nan[-10:] = np.nan

model_nan = nmo.glm_hmm.GLMHMM(3).fit(X_nan, y)

```

Any missing value in the middle of a session will result in an error.

```{code-cell} ipython3
:tags: [raises-exception]

X_nan = np.asarray(X).copy()

# invalid, missing value not at session start
X_nan[10] = np.nan

nmo.glm_hmm.GLMHMM(3).fit(X_nan, y)

```

## References

[1] Bengio, Y., & Frasconi, P. (1995). An input-output HMM architecture. In G. Tesauro, D. S. Touretzky, & T. K. Leen (Eds.), Advances in neural information processing systems (Vol. 7, pp. 427–434). MIT Press.

[2] Ashwood, Z. C., Roy, N. A., Stone, I. R., Laboratory, I. B., Urai, A. E., Churchland, A. K., Pouget, A., & Pillow, J. W. (2022). Mice alternate between discrete strategies during perceptual decision-making. Nature Neuroscience, 25(2), 201–212.

[3] Escola, S., Fontanini, A., Katz, D., & Paninski, L. (2011). Hidden Markov models for the stimulus-response relationships of multistate neural systems. Neural Computation, 23(5), 1071–1132.
