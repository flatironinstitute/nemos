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

A GLM-HMM, also known as an input-output HMM (Bengio & Frasconi, 1995) [1], models a time series of observations as a GLM whose weights switch over time. Examples of such observations are behavioral choices (Ashwood et al., 2022) [2] and spike counts (Escola et al., 2011) [3]. A [hidden Markov model (HMM)](https://en.wikipedia.org/wiki/Hidden_Markov_model) governs the switches: at each time point, the hidden state selects which set of GLM weights is active, and the state evolves according to Markov dynamics.

```{image} ../../../assets/glm_hmm.svg
:alt: GLM-HMM. The hidden state z_t evolves as a Markov chain with initial probabilities π and transition matrix A. At each time step, the state selects the weights w_{z_t}, one column of W, and the intercept c_{z_t}. The inverse link f of x_t · w_{z_t} + c_{z_t} gives the mean μ_t, and the observation y_t is drawn from the observation model with that mean.
:class: only-light
```

```{image} ../../../assets/glm_hmm_dark.svg
:alt: GLM-HMM. The hidden state z_t evolves as a Markov chain with initial probabilities π and transition matrix A. At each time step, the state selects the weights w_{z_t}, one column of W, and the intercept c_{z_t}. The inverse link f of x_t · w_{z_t} + c_{z_t} gives the mean μ_t, and the observation y_t is drawn from the observation model with that mean.
:class: only-dark
```

The fit learns the GLM weights and the HMM probabilities with the [Expectation Maximization (EM) algorithm](https://en.wikipedia.org/wiki/Expectation%E2%80%93maximization_algorithm). EM alternates two steps: the E-step computes the posterior probability of each hidden state at each time point given all the observations, and the M-step maximizes the expected log-likelihood over the parameters.

```{contents}
:local:
:depth: 3
```

## Initializing a GLM-HMM object

The number of hidden states is the only required argument of [`GLMHMM`](nemos.glm_hmm.GLMHMM). Without other arguments, the model is a [Bernoulli](nemos.observation_models.BernoulliObservations) GLM-HMM with [Ridge](nemos.regularizer.Ridge) regularization.

```{code-cell} ipython3
import nemos as nmo

nmo.glm_hmm.GLMHMM(n_states=3)
```

The arguments specify:

- The number of hidden states.
- The data: the observation model and the inverse link function.
- The estimation of the parameters: the regularizer of the GLM coefficients, the [Dirichlet prior](https://en.wikipedia.org/wiki/Dirichlet_distribution) of the HMM probabilities, the solver, and the E-step implementation.

[Model configurations](glm-model-configuration) explains the observation model, inverse link, regularizer and solver arguments.

```{code-cell} ipython3
import numpy as np

n_states = 4

# Dirichlet concentration parameters
alpha_init_proba = np.array([1, 2, 2, 1.4])
alpha_trans_proba = np.ones((n_states, n_states))

model = nmo.glm_hmm.GLMHMM(
    n_states,
    observation_model="Gamma",
    regularizer="Lasso",
    regularizer_strength=0.1,
    dirichlet_initial_proba=alpha_init_proba,
    dirichlet_transition_proba=alpha_trans_proba,
    solver_name="ProximalNewton",
    estep_type="associative",  # faster on GPU, usually slower on CPU
)
model
```

(glm-hmm-input-types)=
## Inputs

`y` is always an array. `X` can be an array, or a container of arrays with one group of predictors per leaf. JAX calls this container a [PyTree](https://docs.jax.dev/en/latest/pytrees.html) of arrays. The supported array formats are [numpy](https://numpy.org/), [jax](https://docs.jax.dev/), and [pynapple](https://www.pynapple.org) time series.

### Arrays

`X` has shape `(n_samples, n_features)` and `y` has shape `(n_samples,)`. Each of them can be a NumPy array, a JAX array, or a [pynapple](https://www.pynapple.org) time series.

#### NumPy

```{code-cell} ipython3
# X of shape (n_samples, n_features), y of shape (n_samples,)
X, y = nmo.datasets.tuned_bernoulli(n_samples=500)  # JAX arrays
X_np, y_np = np.asarray(X), np.asarray(y)

model_np = nmo.glm_hmm.GLMHMM(3).fit(X_np, y_np)
```

The fitted parameters and the outputs of `smooth_proba`, `filter_proba`, `decode_state` and `simulate` are JAX arrays, also for a NumPy input.

```{code-cell} ipython3
type(model_np.decode_state(X_np, y_np))
```

#### JAX

`fit` gives the same parameters for JAX arrays and for NumPy arrays.

```{code-cell} ipython3
model_jax = nmo.glm_hmm.GLMHMM(3).fit(X, y)

np.allclose(model_jax.coef_, model_np.coef_)
```

#### Pynapple

`fit` also accepts [pynapple](https://www.pynapple.org) time series. A [pynapple](https://www.pynapple.org) object stores the timestamps with the values. It also stores a time support, which records the epochs of the session that the samples come from. The GLM-HMM starts a new Markov chain at the beginning of each epoch, see [Multiple sessions](glm-hmm-sessions).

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
choices = nap.Tsd(t=time, d=np.asarray(y), time_support=epochs)

model_nap = nmo.glm_hmm.GLMHMM(3).fit(predictors, choices)
model_nap
```

If the input is a [pynapple](https://www.pynapple.org) object, [`smooth_proba`](nemos.glm_hmm.GLMHMM.smooth_proba), [`filter_proba`](nemos.glm_hmm.GLMHMM.filter_proba), [`decode_state`](nemos.glm_hmm.GLMHMM.decode_state) and [`simulate`](nemos.glm_hmm.GLMHMM.simulate) return a [pynapple](https://www.pynapple.org) object.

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

The leaves can be [pynapple](https://www.pynapple.org) objects. In this case, the state probabilities keep the time axis.

```{code-cell} ipython3
X_nap_tree = [predictors[:, :4], predictors[:, 4:]]

model_nap_tree = nmo.glm_hmm.GLMHMM(3).fit(X_nap_tree, choices)

model_nap_tree.smooth_proba(X_nap_tree, choices)
```

(glm-hmm-sessions)=
### Multiple sessions

A dataset can contain multiple sessions, for instance the behavior of a subject over several days, or the neural activity over several trials. The GLM-HMM models each session as an independent draw of the Markov chain. All sessions share the same parameters.

By default, a single session is assumed. When this is not the case, session boundaries can be specified:

- By providing the `session_starts` parameter to `fit`.
- As the `time_support` of `X` or `y` when `session_starts` is not provided explicitly. If both arrays are pynapple the `time_support` must match.

`session_starts` can take three forms:

1. A boolean vector of shape `(n_samples,)`, `True` at the first sample of each session:

```{code-cell} ipython3
n_samples = len(y)

# three sessions of equal length
starts_bool = np.zeros(n_samples, dtype=bool)
starts_bool[[n_samples // 3, 2 * n_samples // 3]] = True

model_bool = nmo.glm_hmm.GLMHMM(3).fit(X, y, session_starts=starts_bool)
```

2. An integer vector of shape `(n_sessions,)`, with the index of the first sample of each session:

```{code-cell} ipython3
# three sessions of equal length
starts_idx = np.array([n_samples // 3, 2 * n_samples // 3])

model_idx = nmo.glm_hmm.GLMHMM(3).fit(X, y, session_starts=starts_idx)
```

3. A `pynapple.IntervalSet`, with the start and end in seconds of each session. This form requires `X` or `y` to be a [pynapple](https://www.pynapple.org) object, which supplies the timestamps.

```{code-cell} ipython3
# session boundaries in seconds
t_end = choices.time_support.end[-1]
boundaries = np.array([0, t_end / 3, 2 * t_end / 3, t_end])

# epochs must not overlap: shorten each end by a small dt
sessions = nap.IntervalSet(start=boundaries[:-1], end=boundaries[1:] - 1e-6)

# restrict the sessions to the recorded epochs
sessions = sessions.intersect(choices.time_support)
print(sessions)

model_ep = nmo.glm_hmm.GLMHMM(3).fit(predictors, choices, session_starts=sessions)
```

(glm-hmm-methods)=
## Methods

### Fit

[`fit`](nemos.glm_hmm.GLMHMM.fit) estimates the parameters and returns the model. You can call it directly on the constructor.

```{code-cell} ipython3
model = nmo.glm_hmm.GLMHMM(3).fit(X, y)
model
```

#### Fitted attributes

The fit stores the estimated quantities as attributes with a trailing underscore.

```{code-cell} ipython3
# GLM parameters
print(f"coef_:            {model.coef_.shape}")
print(f"intercept_:       {model.intercept_.shape}")

# HMM parameters
print(f"initial_prob_:    {model.initial_prob_}")
print(f"transition_prob_: {model.transition_prob_}")

print(f"dof_resid_:       {model.dof_resid_}")
```

- `coef_`: `(n_features, n_states)`, one weight per column of the design matrix and per state, on the scale of the linear term.
- `intercept_`: `(n_states,)`, the baseline of each state, on the scale of the linear term.
- `initial_prob_`: `(n_states,)`, the probability of each state at the start of a session. It sums to 1.
- `transition_prob_`: `(n_states, n_states)`, the transition probabilities. Entry `[i, j]` is the probability of a transition from state `i` to state `j`. Each row sums to 1.
- `dof_resid_`: the residual degrees of freedom.
- `solver_state_`: the state of the EM algorithm at the end of the fit.

Observation models with an extra parameter add one attribute for it, see [Extra parameters of the distribution](glm-extra-params). Setting a different observation model or inverse link resets every fitted attribute to `None`.

```{code-cell} ipython3
import copy

model_poisson = copy.deepcopy(model)
model_poisson.observation_model = "Poisson"
print(f"coef_: {model_poisson.coef_}")
```

#### Missing values treatment

Missing values (samples with a NaN in `X` or `y`) are allowed at the start or the end of a session. The fit drops these samples.

```{code-cell} ipython3
X_nan = np.asarray(X).copy()

# valid: missing values at the start and at the end of the session
X_nan[:10] = np.nan
X_nan[-10:] = np.nan

model_nan = nmo.glm_hmm.GLMHMM(3).fit(X_nan, y)
```

A missing value inside a session raises an error. The fit cannot drop it: removing an interior sample joins its two neighbors by a single transition of the Markov chain, while two transitions separate them.

```{code-cell} ipython3
:tags: [raises-exception]

X_nan = np.asarray(X).copy()

# invalid: missing value inside the session
X_nan[10] = np.nan

nmo.glm_hmm.GLMHMM(3).fit(X_nan, y)
```

### Smooth proba

[`smooth_proba`](nemos.glm_hmm.GLMHMM.smooth_proba) returns the probability of each hidden state at each sample, given the observations of the session. All the observations are considered, past, present and future. To use only the observations up to the sample, see [Filter proba](glm-hmm-filter-proba).

```{code-cell} ipython3
proba = model.smooth_proba(X, y)

print(f"shape: {proba.shape}")
print(proba[:3])
```

The output has shape `(n_samples, n_states)`, and each row sums to 1. Missing values are allowed only at the start or the end of a session, and a missing value inside a session raises an error. A sample with a missing value gets a row of NaN, so the output keeps the length of the input.

With [pynapple](https://www.pynapple.org) inputs, the output is a `TsdFrame` with one column per state.

```{code-cell} ipython3
model_nap.smooth_proba(predictors, choices)
```

The Markov chain restarts at each session start, as in the fit. For array inputs, pass the `session_starts` used in the fit, otherwise the whole input is a single session.

```{code-cell} ipython3
proba_sessions = model_bool.smooth_proba(X, y, session_starts=starts_bool)
```

(glm-hmm-filter-proba)=
### Filter proba

[`filter_proba`](nemos.glm_hmm.GLMHMM.filter_proba) returns the probability of each hidden state at each sample, given the observations up to and including that sample. Future observations are not considered. Use it when the estimate at a sample must not depend on later observations, as in a closed-loop experiment.

```{code-cell} ipython3
proba_filter = model.filter_proba(X, y)

# the last sample has no future observations, the two methods agree
np.allclose(proba_filter[-1], proba[-1])
```

The output has shape `(n_samples, n_states)`, and each row sums to 1. Missing values are allowed only at the start or the end of a session, and a missing value inside a session raises an error. A sample with a missing value gets a row of NaN, so the output keeps the length of the input. With pynapple inputs, the output is a `TsdFrame` with one column per state.

The Markov chain restarts at each session start, as in the fit. For array inputs, pass the `session_starts` used in the fit, otherwise the whole input is a single session.

### Decode state

[`decode_state`](nemos.glm_hmm.GLMHMM.decode_state) returns the most likely sequence of hidden states, given all the observations of the session. By default, each sample gets a one-hot row with a 1 at the decoded state.

```{code-cell} ipython3
model.decode_state(X, y)[:3]
```

With `state_format="index"`, each sample gets the index of the decoded state instead.

```{code-cell} ipython3
states = model.decode_state(X, y, state_format="index")
states[:10]
```

The most likely sequence can differ from the most probable state of each sample, as given by `smooth_proba`. The sequence is evaluated as a whole, including the transitions between consecutive states.

```{code-cell} ipython3
# samples where the decoded state is not the most probable state of that sample
int((states != proba.argmax(axis=1)).sum())
```

Missing values are allowed only at the start or the end of a session, and a missing value inside a session raises an error. A sample with a missing value gets NaN, so the output keeps the length of the input. With pynapple inputs, the one-hot format returns a `TsdFrame`, and the index format a `Tsd`.

The Markov chain restarts at each session start, as in the fit. For array inputs, pass the `session_starts` used in the fit, otherwise the whole input is a single session.

### Score

[`score`](nemos.glm_hmm.GLMHMM.score) evaluates the model on data. By default, it returns the mean log-likelihood per sample. Each sample contributes the log-likelihood of its observation given the previous observations of the session. The hidden states are not observed, so every possible sequence of states contributes according to its probability.

```{code-cell} ipython3
model.score(X, y)
```

Unlike the [GLM score](glm-methods), there is no pseudo-$R^2$ option.

`aggregate_sample_scores` combines the per-sample terms into one value. The default is the mean. The function receives the array of per-sample terms. Thus, the identity function returns this array instead of a number.

```{code-cell} ipython3
model.score(X, y, aggregate_sample_scores=lambda x: x).shape
```

The sum gives the total log-likelihood of the data, also called the marginal log-likelihood.

```{code-cell} ipython3
import jax.numpy as jnp

model.score(X, y, aggregate_sample_scores=jnp.sum)
```

Missing values are allowed only at the start or the end of a session, and a missing value inside a session raises an error. Samples with missing values do not contribute to the score.

The Markov chain restarts at each session start, as in the fit. For array inputs, pass the `session_starts` used in the fit, otherwise the whole input is a single session.

:::{admonition} Regularization, priors and model evaluation
:class: dropdown

A score evaluates how well a model fits the data. The objective of the fit combines two terms: how well the model fits the data, and how well the parameters match the prior assumptions that the regularizer and the Dirichlet prior encode. For example, Ridge assumes that the coefficients have a small magnitude. The regularizer strength and the Dirichlet parameters set the weight of the second term relative to the first. When one assesses the quality of a model, how well it matches a prior assumption is not relevant. Thus, the score contains the log-likelihood only.
:::

### Simulate

[`simulate`](nemos.glm_hmm.GLMHMM.simulate) draws a sequence of hidden states from the Markov chain, with the probabilities `initial_prob_` and `transition_prob_`. At each sample, it then draws the observation from the observation model, with the mean given by the GLM of the active state. It returns the observations, the means and the states. The simulation needs the predictors only.

```{code-cell} ipython3
import jax

y_sim, mean_sim, states_sim = model.simulate(jax.random.key(0), X)

print(f"shapes: {y_sim.shape}, {mean_sim.shape}, {states_sim.shape}")
print(f"observations: {y_sim[:10]}")
print(f"states:       {states_sim[:10]}")
```

By default, each sample gets the index of its state. With `state_format="one-hot"`, each sample gets a one-hot row with a 1 at its state.

The random key makes the draw reproducible: the same key and the same predictors give the same states and observations.

Missing values are allowed only at the start or the end of a session, and a missing value inside a session raises an error. A sample with a missing value gets NaN in every output, so the outputs keep the length of the input.

The Markov chain restarts at each session start. For array inputs, pass `session_starts`, otherwise the whole input is a single session.

With pynapple inputs, the outputs are pynapple objects: a `Tsd` for a one-dimensional output, and a `TsdFrame` for a two-dimensional output, such as the one-hot states.

```{code-cell} ipython3
y_nap, mean_nap, states_nap = model_nap.simulate(jax.random.key(0), predictors)
states_nap
```

### Update

For full control of the EM loop, call [`update`](nemos.glm_hmm.GLMHMM.update) to do each iteration yourself. [`initialize_params`](nemos.glm_hmm.GLMHMM.initialize_params) returns the initial parameters. [`initialize_optimizer_and_state`](nemos.glm_hmm.GLMHMM.initialize_optimizer_and_state) sets up the solver of the M-step. Each call to `update` runs one EM iteration, an E-step and then an M-step, and sets the fitted attributes of the model.

```{code-cell} ipython3
model_em = nmo.glm_hmm.GLMHMM(3)

params = model_em.initialize_params(X, y)
opt_state = model_em.initialize_optimizer_and_state(params, X, y)

for _ in range(5):
    params, opt_state = model_em.update(params, opt_state, X, y)
    print(f"score: {model_em.score(X, y)}")
```

The loop body can contain any code. Examples are a log of the score at each iteration, or your own stopping rule.

Missing values are allowed only at the start or the end of a session, and a missing value inside a session raises an error. The EM iteration drops the samples with a missing value.

The Markov chain restarts at each session start, as in the fit. For array inputs, pass `session_starts` to `update`, otherwise the whole input is a single session.

(glm-hmm-model-configuration)=
## Model configurations

(glm-hmm-observation-model)=
### Observation models

(glm-hmm-inverse-link)=
### Inverse link function

(glm-hmm-regularizers)=
### Regularizers

(glm-hmm-dirichlet-priors)=
### Dirichlet priors

(glm-hmm-solvers)=
### Solvers

(glm-hmm-estep-type)=
### E-step type

(glm-hmm-initialization)=
### Initialization

## References

[1] Bengio, Y., & Frasconi, P. (1995). An input-output HMM architecture. In G. Tesauro, D. S. Touretzky, & T. K. Leen (Eds.), Advances in neural information processing systems (Vol. 7, pp. 427–434). MIT Press.

[2] Ashwood, Z. C., Roy, N. A., Stone, I. R., Laboratory, I. B., Urai, A. E., Churchland, A. K., Pouget, A., & Pillow, J. W. (2022). Mice alternate between discrete strategies during perceptual decision-making. Nature Neuroscience, 25(2), 201–212.

[3] Escola, S., Fontanini, A., Katz, D., & Paninski, L. (2011). Hidden Markov models for the stimulus-response relationships of multistate neural systems. Neural Computation, 23(5), 1071–1132.
