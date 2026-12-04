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

```{code-cell} ipython3
:tags: [hide-input]

%matplotlib inline
import warnings

warnings.filterwarnings(
    "ignore",
    message="plotting functions contained within `_documentation_utils` are intended for nemos's documentation.",
    category=UserWarning,
)

warnings.filterwarnings(
    "ignore",
    message="Ignoring cached namespace 'core'",
    category=UserWarning,
)
```

(observation-models)=
# Observation Models

An {class}`~nemos.observation_models.Observations` instance models one distribution of the [exponential family](https://en.wikipedia.org/wiki/Exponential_family). Given observations and a predicted mean it returns the statistics of that distribution.

```{image} ../assets/observation_model_scheme.svg
:alt: An Observations instance takes the observations y and a predicted mean and scale, and returns the log-likelihood, the deviance, the pseudo-R2, an estimate of the scale, and samples drawn from the distribution it models.
:class: only-light
```

```{image} ../assets/observation_model_scheme_dark.svg
:alt: An Observations instance takes the observations y and a predicted mean and scale, and returns the log-likelihood, the deviance, the pseudo-R2, an estimate of the scale, and samples drawn from the distribution it models.
:class: only-dark
```

Models such as {class}`~nemos.glm.GLM` and {class}`~nemos.glm_hmm.GLMHMM` use it to define their loss function and to compute model statistics and store the object as an attribute, so you can access it directly.

This page describes the object itself, which is of interest if you are writing a model of your own, or if you want these statistics for a model you fit elsewhere.

```{contents}
:local:
:depth: 2
```

## Supported Noise Distributions

| Observation model | Data modeled |
| --- | --- |
| {class}`~nemos.observation_models.PoissonObservations` | spike counts |
| {class}`~nemos.observation_models.NegativeBinomialObservations` | [overdispersed](https://en.wikipedia.org/wiki/Overdispersion) counts |
| {class}`~nemos.observation_models.GammaObservations` | positive continuous, e.g. calcium traces |
| {class}`~nemos.observation_models.GaussianObservations` | unbounded continuous, e.g. LFP |
| {class}`~nemos.observation_models.BernoulliObservations` | binary events, e.g. binary choices |
| {class}`~nemos.observation_models.CategoricalObservations` | one of $K$ labels, e.g. a choice among $K$ options |

## Usage

### In a model

A model takes its observation model by name, or as an object. See [Observation models as model attributes](obs-model-attributes) for more details.

```{code-cell} ipython3
import nemos as nmo

model = nmo.glm.GLM(observation_model="Gamma")
model
```

### On its own

Observations are initialized with no arguments. They then have a variety of [useful methods](obs-methods), which accept the observations, predictions, and the extra parameters of the family, if any (see [`extra_params`](obs-extra-params) for more details).

```{code-cell} ipython3
X, y = nmo.datasets.tuned_gamma(n_samples=500)
glm = nmo.glm.GLM(observation_model="Gamma").fit(X, y)

gamma = nmo.observation_models.GammaObservations()
gamma.log_likelihood(y, glm.predict(X), scale=glm.scale_)
```

For a guide to all the methods and attributes, see [Methods](obs-methods) and [Class attributes](obs-class-attributes).

(obs-usage-own-fit)=
### In your own fit

The negative log-likelihood is a loss that any JAX optimizer can minimize, for parameters of any structure. For example, with [Optimistix](https://docs.kidger.site/optimistix/):

```{code-cell} ipython3
import jax.numpy as jnp
import optimistix as optx

X, y = nmo.datasets.tuned_poisson(n_samples=500)
poisson = nmo.observation_models.PoissonObservations()

def loss(params, args):
    X, y = args
    rate = jnp.exp(X @ params["coef"] + params["intercept"])
    return -poisson.log_likelihood(y, rate)

init_params = {"coef": jnp.zeros(X.shape[1]), "intercept": jnp.zeros(1)}

solution = optx.minimise(
    loss,
    optx.BFGS(rtol=1e-6, atol=1e-6),
    init_params,
    args=(X, y),
)
solution.value
```

## Background

### The exponential family

A distribution belongs to the exponential family when its density can be written as

$$
f(y; \theta, \phi) = h(y, \phi) \exp\left( a(\phi) \left[ y\theta - k(\theta) \right] \right),
$$

with $\theta$ the canonical parameter, $k$ the cumulant function, $\phi$ the scale, and $h$ the factor that normalizes the density.

The first two moments of $Y$ are both obtained by differentiating $k$. The mean is

$$
\mu = \mathbb{E}[Y] = k'(\theta),
$$ (obs-eq-mean)

and the variance is

$$
\operatorname{var}(Y) = \frac{k''(\theta)}{a(\phi)}.
$$

The mean determines $\theta$ through {eq}`obs-eq-mean`, so the variance can be expressed as a function of the mean alone, $\operatorname{var}(Y) = V(\mu)/a(\phi)$, with $V = k'' \circ (k')^{-1}$ the variance function.

Both identities follow from differentiating the integral of the density under the parameter; the argument is worked out in Chapter 3, "Properties of distributions in the exponential family", of [Dobson & Barnett (2018)](#ref-dobson-barnett-2018).

### The parametrization used here

Every method below takes the mean of the distribution as its `predicted_rate` argument, named after the spike-count case where $\mu$ is a firing rate. To map back to the textbook parametrization, recover the canonical parameter by inverting $\mu = k'(\theta)$.

The families with an extra parameter take it as a keyword argument: `scale` for the Gamma and the Gaussian, `dispersion` for the Negative Binomial. The class attribute [`extra_params`](obs-extra-params) describes them.

Any model that produces a predicted mean can use these objects, however that mean was obtained.

:::{dropdown} Can $\mu = k'(\theta)$ always be inverted?
:color: info
:icon: info

Yes, for every family here. Differentiating twice gives $k''(\theta) = a(\phi)\operatorname{var}(Y)$, which is positive wherever $a(\phi) > 0$ and $\operatorname{var}(Y) > 0$. So $k'$ is strictly increasing, and it maps the canonical parameter onto the range of $\mu$ one to one.
:::

The mean, $\mu$, and scale, $\phi$, have a different interpretation under each observation model:

| Distribution | $\mu$ | Range of $\mu$ | $\phi$ |
| --- | --- | --- | --- |
| Poisson | rate $\lambda$ | $(0, \infty)$ | fixed to 1 |
| Negative Binomial | mean | $(0, \infty)$ | fixed to 1; the dispersion is a separate parameter |
| Gamma | mean | $(0, \infty)$ | $1/\phi$ the shape, $\mu\phi$ the scale |
| Gaussian | mean | $(-\infty, \infty)$ | variance $\sigma^2$ |
| Bernoulli | success probability $p$ | $(0, 1)$ | fixed to 1 |
| Categorical | probability $\mu_k$ of each label | $(0, 1)$ | fixed to 1 |

The Categorical methods take $\log \mu_k$ rather than $\mu_k$, which is what `log_softmax` produces, because fitting in log space is numerically more stable.

### The log-likelihood of each family

The following defines the log-likelihood $\ell$ of a single observation $y$ and the `predicted_rate` in terms of the model parameters.

::::{tab-set}

:::{tab-item} Poisson

$$
\ell(y; \mu) = y \log\mu - \mu - \log(y!)
$$

`predicted_rate` is $\mu$, the rate. The Poisson log-likelihood depends only on $\mu$, and the methods take no extra parameter.
:::

:::{tab-item} Negative Binomial

$$
\ell(y; \mu, r) = \log\Gamma(y + r) - \log\Gamma(y + 1) - \log\Gamma(r) + y \log\frac{\mu}{\mu + r} + r \log\frac{r}{\mu + r}
$$

`predicted_rate` is $\mu$, the mean, and $r$ is the shape, the reciprocal of the `dispersion` argument. The variance is $\mu + \mu^2/r$.
:::

:::{tab-item} Gamma

Shape $1/\phi$ and mean $\mu$, so the rate is $1/(\mu\phi)$,

$$
\ell(y; \mu, \phi) = \left( \frac{1}{\phi} - 1 \right)\log y - \frac{y}{\mu\phi} - \frac{1}{\phi}\log(\mu\phi) - \log\Gamma\!\left(\frac{1}{\phi}\right)
$$

`predicted_rate` is $\mu$, the mean. `scale` is $\phi$, and the variance is $\phi\mu^2$.
:::

:::{tab-item} Gaussian

$$
\ell(y; \mu, \phi) = -\frac{(y - \mu)^2}{2\phi} - \frac{1}{2}\log(2\pi\phi)
$$

`predicted_rate` is $\mu$, the mean. `scale` is the variance $\phi$.
:::

:::{tab-item} Bernoulli

$$
\ell(y; \mu) = y \log\mu + (1 - y)\log(1 - \mu)
$$

`predicted_rate` is $\mu$, the success probability. The Bernoulli log-likelihood depends only on $\mu$, and the methods take no extra parameter.
:::

:::{tab-item} Categorical

With $y$ one-hot over $K$ labels,

$$
\ell(y; \mu) = \sum_{k=1}^{K} y_k \log \mu_k
$$

`predicted_rate` is $\log \mu_k$, one log-probability per label. The Categorical log-likelihood depends only on $\log \mu_k$, and the methods take no extra parameter.

Since $y$ is one-hot encoded, multiplying $[\log\mu_1, \ldots, \log\mu_K]$ elementwise by $[y_1, \ldots, y_K]$ keeps only the entry of the label that occurred, and zeroes the rest. The log-likelihood of a sample is therefore the log-probability of the observed label. The likelihood needs only $\log\mu_k$, so `predicted_rate` is $\log\mu_k$. Computing a small $\mu_k$ first and then taking its logarithm loses precision.
:::

::::

(nb-dispersion-not-scale)=
:::{dropdown} Why the Negative Binomial's dispersion does not equal the scale
:color: info
:icon: info

The Negative Binomial variance is $\mu + \mu^2/r$, with $r$ the shape, the reciprocal of the dispersion. A scale would have to let the variance be written as $V(\mu)/a(r)$, with one variance function $V$ shared by every $r$. That cannot be done here, so unless $r$ is fixed the Negative Binomial does not conform to the exponential family.
:::

## Initialization

Observation models take no argument at initialization.

```{code-cell} ipython3
import nemos as nmo

poisson = nmo.observation_models.PoissonObservations()
gamma = nmo.observation_models.GammaObservations()

print(poisson)
print(gamma)
```

(obs-methods)=
## Methods

All {class}`~nemos.observation_models.Observations` instance methods accept the `predicted_rate` and any additional parameters (e.g., Negative Binomial's `dispersion`, Gamma's `scale`) as inputs.

The variance of the Negative Binomial is $\mu + \text{dispersion} \cdot \mu^2$: a larger `dispersion` means counts more overdispersed relative to a Poisson of the same mean, and a `dispersion` approaching zero recovers the Poisson.

The following examples use a small Gamma dataset and the mean predicted by a GLM fit to it.

```{code-cell} ipython3
X, y = nmo.datasets.tuned_gamma(n_samples=500)

glm = nmo.glm.GLM(observation_model="Gamma").fit(X, y)
predicted_rate = glm.predict(X)
```

### Log-likelihood

{meth}`~nemos.observation_models.Observations.log_likelihood` computes the mean log-likelihood of the observations given the predicted mean and the scale: the higher this value, the more probable the observations and thus the better the prediction.

Observations and mean have the same shape, one entry per sample.

```{code-cell} ipython3
gamma.log_likelihood(y, predicted_rate, scale=0.8)
```

By default, the per-sample values are averaged together. How these values are aggregated is determined by the `aggregate_sample_scores` argument, which can be any function. For the total log-likelihood,

```{code-cell} ipython3
import jax.numpy as jnp

gamma.log_likelihood(
    y, predicted_rate, scale=0.8, aggregate_sample_scores=jnp.sum
)
```

For the log-likelihood of each sample,

```{code-cell} ipython3
per_sample = gamma.log_likelihood(
    y, predicted_rate, scale=0.8, aggregate_sample_scores=lambda x: x
)
per_sample.shape
```

The {meth}`~nemos.observation_models.Observations.likelihood` method returns the exponential of the same quantity, and accepts the same arguments.

:::{admonition} Objective function
:class: note

A model objective is minimized, so what a model optimizes is the negative log-likelihood. The full log-likelihood usually includes normalization terms that do not depend on the parameters, and dropping them does not move the minimum. Models therefore optimize the private `_negative_log_likelihood`, which computes the parameter-dependent part alone.
:::

### Scale estimation

The scale $\phi$ sets the variance left over once the mean is fixed. {meth}`~nemos.observation_models.Observations.estimate_scale` estimates it from the residuals, correcting for the number of parameters in the model.

```{code-cell} ipython3
# the parameters free to vary in the model:
# one per column of X, plus the intercept
n_parameters = X.shape[1] + 1
n_samples = X.shape[0]

dof_resid = n_samples - n_parameters

gamma.estimate_scale(y, predicted_rate, dof_resid=dof_resid)
```

The Poisson has no scale to estimate: it is fixed at 1 by the family, and the method returns 1 whatever the data.

```{code-cell} ipython3
poisson.estimate_scale(y, predicted_rate, dof_resid=dof_resid)
```

The Bernoulli, the Categorical and the Negative Binomial behave the same way, and the Gaussian is estimated like the Gamma. `estimate_scale` does not estimate the Negative Binomial `dispersion`, which is not a scale (see [Why the Negative Binomial's dispersion does not equal the scale](nb-dispersion-not-scale)): a GLM fits it jointly with the mean, see [Negative Binomial dispersion](glm-nb-dispersion).

### Sampling

{meth}`~nemos.observation_models.Observations.sample_generator` draws from the distribution at a given mean. It takes a [JAX random key](https://docs.jax.dev/en/latest/random-numbers.html), so the same key and the same rate always give the same draw.

These samples can be understood as potential simulated observations. For example, the following can be interpreted as potential observed calcium fluorescences with the given mean:

```{code-cell} ipython3
import jax

gamma.sample_generator(jax.random.key(0), predicted_rate, scale=0.8)[:10]
```

### Deviance

The [deviance](https://en.wikipedia.org/wiki/Deviance_(statistics)) measures how far the model is from a perfect (or "saturated") model, one that fits every observation exactly:

$$
D(y, \hat{\mu}) = 2 \left[ \log p(y \mid y) - \log p(y \mid \hat{\mu}) \right].
$$

It is zero for a perfect fit and grows as the fit worsens, which makes it the natural residual for a non-Gaussian family: for the Gaussian it reduces to the sum of squared residuals. {meth}`~nemos.observation_models.Observations.deviance` returns one value per sample.

```{code-cell} ipython3
deviance = gamma.deviance(y, predicted_rate, scale=0.8)

print(deviance.shape)
print(deviance.sum())  # total residual deviance
```

(pseudo-r2)=
### Pseudo-$R^2$

The log-likelihood is unbounded, so its magnitude is not informative on its own. {meth}`~nemos.observation_models.Observations.pseudo_r2` compares the model to a null model that predicts the mean of `y` for every sample, giving a number close to 1 for a good fit and close to 0 for a model no better than the null.

```{code-cell} ipython3
mcfadden = gamma.pseudo_r2(
    y, predicted_rate, score_type="pseudo-r2-McFadden", scale=0.8
)
cohen = gamma.pseudo_r2(y, predicted_rate, score_type="pseudo-r2-Cohen", scale=0.8)

print(mcfadden, cohen)
```

(obs-class-attributes)=
## Class attributes

`extra_params`, `rate_range` and `glm_convexity_preserving_links` are class attributes: their value depends only on the observation model class.

(obs-extra-params)=
### `extra_params`

The extra parameters of the family, other than the mean. The attribute maps the name of each extra parameter to its description: the range of valid values, the default, and whether it is separable, that is, whether the mean that maximizes the likelihood is the same for every value of the parameter. The Poisson, the Bernoulli and the Categorical have none.

```{code-cell} ipython3
from nemos.observation_models import NegativeBinomialObservations

# read-only dict, maps each extra parameter name to its meta information
extra_params = NegativeBinomialObservations().extra_params

extra_params["dispersion"]
```

### `rate_range`

The interval the mean of the observations, $\mu = \mathbb{E}[Y]$, has to lie in.

```{code-cell} ipython3
gaussian = nmo.observation_models.GaussianObservations()
poisson = nmo.observation_models.PoissonObservations()
categorical = nmo.observation_models.CategoricalObservations()
print("Gaussian mean range: ", gaussian.rate_range)
print("Poisson mean range: ", poisson.rate_range)
# the mean of a one-hot observation is the frequency of that label
print("Categorical mean range: ", categorical.rate_range)
```

### `glm_convexity_preserving_links`

A GLM predicts the mean as $\mu = f(Xw + c)$, and $\mathbf{f}$ is what NeMoS calls the **inverse link function**. The log-likelihood is a function of $\mu$, so $f$ is part of it too. This means that the properties of the log-likelihood depends on which inverse link $f$ is chosen.

In particular, a fundamental property of the GLM log-likelihood, its convexity, also depends on the choice of $f$. Convexity guarantees a single optimal solution, independent of the initial parameter guess. NeMoS stores the inverse links known to preserve it in this class attribute.

```{code-cell} ipython3
nb = nmo.observation_models.NegativeBinomialObservations()

print("GLM convexity preserving inverse links:")
print("Poisson:          ", [f.__name__ for f in poisson.glm_convexity_preserving_links])
print("NegativeBinomial: ", [f.__name__ for f in nb.glm_convexity_preserving_links])
```

The Poisson keeps convexity with either `exp` or `softplus`. The Negative Binomial, for a fixed `dispersion`, keeps it only with `exp`, and thus you should not use it with the `softplus` function.

(obs-model-attributes)=
## Observation models as model attributes

A model takes its observation model by name,

```{code-cell} ipython3
model = nmo.glm.GLM(observation_model="Gamma")

model.observation_model
```

and instantiates the object internally, so the attribute is the object itself and all the methods above are reachable from the model.

```{code-cell} ipython3
type(model.observation_model)
```

You can also pass an instance, which is the way to use an observation model that you implement yourself.

```{code-cell} ipython3
model = nmo.glm.GLM(observation_model=nmo.observation_models.NegativeBinomialObservations())
model.observation_model
```

## References

(ref-dobson-barnett-2018)=
Dobson, A. J., & Barnett, A. G. (2018). *An introduction to generalized linear models* (4th ed.). Chapman and Hall/CRC. https://www.routledge.com/An-Introduction-to-Generalized-Linear-Models/Dobson-Barnett/p/book/9781138741515
