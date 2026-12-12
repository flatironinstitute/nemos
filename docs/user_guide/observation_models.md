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

In NeMoS, an {class}`~nemos.observation_models.Observations` object is the model component that specifies the distribution of the observations given the model prediction. For example, {class}`~nemos.observation_models.PoissonObservations` is a common choice for spike counts, and {class}`~nemos.observation_models.GammaObservations` for positive continuous signals such as calcium traces.

Its methods take the observations, the predicted mean and, for some families, one extra parameter, and compute the log-likelihood and other statistics of the distribution, or draw samples from it.

```{image} ../assets/observation_model_scheme.svg
:alt: An Observations instance takes the observations y and a predicted mean and scale, and returns the log-likelihood, the deviance, the pseudo-R2, an estimate of the scale, and samples drawn from the distribution it models.
:class: only-light
```

```{image} ../assets/observation_model_scheme_dark.svg
:alt: An Observations instance takes the observations y and a predicted mean and scale, and returns the log-likelihood, the deviance, the pseudo-R2, an estimate of the scale, and samples drawn from the distribution it models.
:class: only-dark
```

Models such as {class}`~nemos.glm.GLM` and {class}`~nemos.glm_hmm.GLMHMM` store an `Observations` object as an attribute and use it to define their loss function and to compute model statistics. You can access it directly as `model.observation_model`.

The rest of this page is organized as follows:

- [Usage](obs-usage) shows minimal examples of using {class}`~nemos.observation_models.Observations` objects in your own code.
- [Background](obs-background) explains the math behind these objects.
- The remaining sections document each method and class attribute in detail.

```{contents}
:local:
:depth: 2
```

## Supported Distributions

````{list-table}
:header-rows: 1

* - Observation model
  - Distribution
  - Data modeled
* - {class}`~nemos.observation_models.PoissonObservations`
  - ```{eval-rst}
    .. plot:: scripts/catalogue_figs.py plot_poisson_thumbnail
       :show-source-link: False
       :height: 80px
       :class: only-light

    .. plot:: scripts/catalogue_figs.py plot_poisson_thumbnail_dark
       :show-source-link: False
       :height: 80px
       :class: only-dark
    ```
  - {nemos-examples}`spike counts <observation_model=Poisson>`
* - {class}`~nemos.observation_models.NegativeBinomialObservations`
  - ```{eval-rst}
    .. plot:: scripts/catalogue_figs.py plot_neg_binomial_thumbnail
       :show-source-link: False
       :height: 80px
       :class: only-light

    .. plot:: scripts/catalogue_figs.py plot_neg_binomial_thumbnail_dark
       :show-source-link: False
       :height: 80px
       :class: only-dark
    ```
  - {nemos-examples}`overdispersed counts <observation_model=NegativeBinomial>`[^overdispersion]
* - {class}`~nemos.observation_models.GammaObservations`
  - ```{eval-rst}
    .. plot:: scripts/catalogue_figs.py plot_gamma_thumbnail
       :show-source-link: False
       :height: 80px
       :class: only-light

    .. plot:: scripts/catalogue_figs.py plot_gamma_thumbnail_dark
       :show-source-link: False
       :height: 80px
       :class: only-dark
    ```
  - {nemos-examples}`positive continuous, e.g. calcium traces <observation_model=Gamma>`
* - {class}`~nemos.observation_models.GaussianObservations`
  - ```{eval-rst}
    .. plot:: scripts/catalogue_figs.py plot_gaussian_thumbnail
       :show-source-link: False
       :height: 80px
       :class: only-light

    .. plot:: scripts/catalogue_figs.py plot_gaussian_thumbnail_dark
       :show-source-link: False
       :height: 80px
       :class: only-dark
    ```
  - {nemos-examples}`unbounded continuous, e.g. LFP <observation_model=Gaussian>`
* - {class}`~nemos.observation_models.BernoulliObservations`
  - ```{eval-rst}
    .. plot:: scripts/catalogue_figs.py plot_bernoulli_thumbnail
       :show-source-link: False
       :height: 80px
       :class: only-light

    .. plot:: scripts/catalogue_figs.py plot_bernoulli_thumbnail_dark
       :show-source-link: False
       :height: 80px
       :class: only-dark
    ```
  - {nemos-examples}`binary events, e.g. binary choices <observation_model=Bernoulli>`
* - {class}`~nemos.observation_models.CategoricalObservations`
  - ```{eval-rst}
    .. plot:: scripts/catalogue_figs.py plot_categorical_thumbnail
       :show-source-link: False
       :height: 80px
       :class: only-light

    .. plot:: scripts/catalogue_figs.py plot_categorical_thumbnail_dark
       :show-source-link: False
       :height: 80px
       :class: only-dark
    ```
  - {nemos-examples}`one of several labels, e.g. a choice among several options <observation_model=Categorical>`
````

[^overdispersion]: Counts whose variance exceeds their mean, while the Poisson variance equals the mean. See [overdispersion](https://en.wikipedia.org/wiki/Overdispersion).

(obs-usage)=
## Usage

### In a model

A model takes its observation model by name, or as an object, and stores an `Observations` instance as `model.observation_model`, so the [methods](obs-methods) on this page can be called from the model. See [Observation models as model attributes](obs-model-attributes) for more details.

```{code-cell} ipython3
import nemos as nmo

model = nmo.glm.GLM(observation_model="Gamma")
model.observation_model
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

:::{admonition} Advanced
:class: attention

This section is for users writing their own model or fitting algorithm.
:::

You can also use NeMoS `Observations` objects in your own models, independent of the rest of the package. The negative log-likelihood is a loss that any JAX optimizer can minimize, for parameters of any structure. For example, with [Optimistix](https://docs.kidger.site/optimistix/):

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

(obs-background)=
## Background

A model predicts one value for each sample, the mean $\mu$. The observation $y$ varies around $\mu$ from sample to sample. The observation model is the probability distribution of $y$ given $\mu$, $p(y \mid \mu)$, also called the noise distribution of the observations: for example Poisson for counts, Gaussian for unbounded continuous signals. Fitting a model maximizes the log-likelihood $\log p(y \mid \mu)$ of the observations. For more on this framework, see the Wikipedia page on [generalized linear models](https://en.wikipedia.org/wiki/Generalized_linear_model), or Dobson and Barnett[$^{[1]}$](#obs-ref-1) for a textbook introduction.

This section explains how NeMoS parametrizes each distribution. It is relevant for users who plan to use `Observations` objects in their own code.

### The parametrization used here

Every method takes the mean of the distribution, $\mu$, as its `predicted_rate` argument, named after the spike-count case where $\mu$ is a firing rate. Some families have one extra parameter, which the methods take as a keyword argument: `scale` for the Gamma and the Gaussian, `dispersion` for the Negative Binomial. The class attribute [`extra_params`](obs-extra-params) describes them.

| Distribution | $\mu$ | Range of $\mu$ | Extra parameter | Variance |
| --- | --- | --- | --- | --- |
| Poisson | rate | $(0, \infty)$ | none | $\mu$ |
| Negative Binomial | mean | $(0, \infty)$ | `dispersion` | $\mu + \text{dispersion} \cdot \mu^2$ |
| Gamma | mean | $(0, \infty)$ | `scale` $\phi$ | $\phi\mu^2$ |
| Gaussian | mean | $(-\infty, \infty)$ | `scale` $\phi$ | $\phi$ |
| Bernoulli | success probability | $(0, 1)$ | none | $\mu(1 - \mu)$ |
| Categorical | probability $\mu_k$ of each label | $(0, 1)$ | none | $\mu_k(1 - \mu_k)$ for each label |

Any model that produces a predicted mean can use these objects, however that mean was obtained.

The variance grows differently with the mean in each family: it is constant for the Gaussian, proportional to the mean for the Poisson, and proportional to its square for the Gamma. The Negative Binomial adds "$\text{dispersion} \cdot \mu^2$" to the Poisson variance.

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

For the Gamma and the Gaussian, up to terms that do not depend on $\mu$, the log-likelihood is

$$
-\frac{1}{\phi}\left(\frac{y}{\mu} + \log\mu\right) \quad \text{and} \quad -\frac{(y - \mu)^2}{2\phi}.
$$

The scale $\phi$ multiplies the whole $\mu$-dependent part, so changing it rescales the log-likelihood without moving its maximum. The mean that maximizes the likelihood does not depend on the scale: a model can fit the mean first and estimate $\phi$ afterwards from the residuals, which is what {meth}`~nemos.observation_models.Observations.estimate_scale` does.

For the Negative Binomial, the $\mu$-dependent part is

$$
y\log\mu - (y + r)\log(\mu + r),
$$

with $r$ the reciprocal of the dispersion. Here $r$ enters inside the logarithm, and the mean that maximizes the likelihood changes with it. The dispersion is therefore fitted together with the mean, see [Negative Binomial dispersion](glm-nb-dispersion).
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

Each tab fits a GLM to a small dataset of one family and computes the log-likelihood with the inputs that family takes. The other methods take the same inputs.

::::{tab-set}

:::{tab-item} Poisson

```ipython
X, y = nmo.datasets.tuned_poisson(n_samples=500)
glm = nmo.glm.GLM(observation_model="Poisson").fit(X, y)

obs = nmo.observation_models.PoissonObservations()
obs.log_likelihood(y, glm.predict(X))
```
:::

:::{tab-item} Negative Binomial

```ipython
X, y = nmo.datasets.tuned_negative_binomial(n_samples=500)
glm = nmo.glm.GLM(observation_model="NegativeBinomial").fit(X, y)

obs = nmo.observation_models.NegativeBinomialObservations()
obs.log_likelihood(y, glm.predict(X), dispersion=glm.dispersion_)
```
:::

:::{tab-item} Gamma

```ipython
X, y = nmo.datasets.tuned_gamma(n_samples=500)
glm = nmo.glm.GLM(observation_model="Gamma").fit(X, y)

obs = nmo.observation_models.GammaObservations()
obs.log_likelihood(y, glm.predict(X), scale=glm.scale_)
```
:::

:::{tab-item} Gaussian

```ipython
X, y = nmo.datasets.tuned_gaussian(n_samples=500)
glm = nmo.glm.GLM(observation_model="Gaussian").fit(X, y)

obs = nmo.observation_models.GaussianObservations()
obs.log_likelihood(y, glm.predict(X), scale=glm.scale_)
```
:::

:::{tab-item} Bernoulli

```ipython
X, y = nmo.datasets.tuned_bernoulli(n_samples=500)
glm = nmo.glm.GLM(observation_model="Bernoulli").fit(X, y)

obs = nmo.observation_models.BernoulliObservations()
obs.log_likelihood(y, glm.predict(X))
```
:::

:::{tab-item} Categorical

```ipython
import jax

X, y = nmo.datasets.tuned_categorical(n_samples=500, n_classes=3)
glm = nmo.glm.ClassifierGLM(classes=3).fit(X, y)

obs = nmo.observation_models.CategoricalObservations()
# one-hot observations, log-probabilities as the rate
y_one_hot = jax.nn.one_hot(y.astype(int), 3)
obs.log_likelihood(y_one_hot, glm.predict_proba(X))
```
:::

::::

The following examples use the Gamma dataset and the mean predicted by a GLM fit to it. The other `Observations` objects have the same methods with the same signature, except for [the additional parameter](obs-class-attributes).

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

By default, the per-sample values are averaged together. How these values are aggregated is determined by the `aggregate_sample_scores` argument, which can be any function. For the total log-likelihood, which information criteria such as the [AIC](../how_to_guide/compute_aic.md) use,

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

The {meth}`~nemos.observation_models.Observations.likelihood` method returns the exponential of the same quantity, and accepts the same arguments. For the likelihood of each sample,

```{code-cell} ipython3
per_sample_lik = gamma.likelihood(
    y, predicted_rate, scale=0.8, aggregate_sample_scores=lambda x: x
)
```

:::{admonition} When you may need the likelihood
:class: note

Some algorithms work with probabilities instead of log-probabilities, for example the E-step of a hidden Markov model, which weights each state by the likelihood of the observations under that state. These algorithms take the full likelihood as input.[^num-stability]
:::

[^num-stability]: A product of likelihoods over many samples underflows, so these algorithms need special care to stay numerically stable. Bishop[$^{[2]}$](#obs-ref-2) (Section 13.2.4) rescales the forward variables $\alpha$ of the recursion at every step, which keeps them of order one, and carries the normalizers separately.

:::{admonition} Objective function
:class: note

A model objective is minimized, so what a model optimizes is the negative log-likelihood. The full log-likelihood usually includes normalization terms that do not depend on the parameters, and dropping them does not move the minimum. Models therefore optimize the private `_negative_log_likelihood`, which computes the parameter-dependent part alone.
:::

### Scale estimation

:::{admonition} Only applies to the Gamma and the Gaussian
:class: note

The other observation models have no scale and thus this method always returns 1.
:::

The scale $\phi$ sets the variance left over once the mean is fixed. {meth}`~nemos.observation_models.Observations.estimate_scale` estimates it from the residuals, correcting for the number of parameters in the model.

A GLM calls this method after fitting and stores the result as `scale_`. When the mean comes from your own fit, you need the scale to simulate observations with [`sample_generator`](obs-sampling) and to evaluate the log-likelihood.

```{code-cell} ipython3
# the parameters free to vary in the model:
# one per column of X, plus the intercept
n_parameters = X.shape[1] + 1
n_samples = X.shape[0]

dof_resid = n_samples - n_parameters

gamma.estimate_scale(y, predicted_rate, dof_resid=dof_resid)
```

:::{attention}
`estimate_scale` does not estimate the Negative Binomial `dispersion`, which is not a scale (see [Why the Negative Binomial's dispersion does not equal the scale](nb-dispersion-not-scale)): a GLM fits it jointly with the mean, see [Negative Binomial dispersion](glm-nb-dispersion).
:::

(obs-sampling)=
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

It is zero for a perfect fit and grows as the fit worsens. For the Gaussian, it is the sum of squared residuals divided by the scale. {meth}`~nemos.observation_models.Observations.deviance` returns one value per sample, which shows the samples the model fits worst. To score a model, for example to compare fits across neurons or datasets, prefer the [pseudo-$R^2$](pseudo-r2), which is normalized by a null model.

By taking the difference between the deviances of two models with the same observation model, we can get a measure of how much better one model is than the other:

```{code-cell} ipython3
deviance = gamma.deviance(y, predicted_rate, scale=0.8)
print(deviance.shape)

# a model that uses only the first 4 columns of X
glm_subset = nmo.glm.GLM(observation_model="Gamma").fit(X[:, :4], y)
deviance_subset = gamma.deviance(y, glm_subset.predict(X[:, :4]), scale=0.8)

# positive: the model with all the columns fits better
deviance_subset.sum() - deviance.sum()
```

However, the two observation models must belong to the same family: the first term of $D$, $\log p(y \mid y)$, is the log-likelihood of a model that predicts every observation exactly. It depends only on the data and the family. For two models of the same family, fit to the same data with the same scale, this term cancels when the two deviances are subtracted, and the difference is twice the difference of their log-likelihoods. **However, for two different families, the first term differs, so their deviances cannot be compared.**

:::{dropdown} Other uses of the deviance
:color: info
:icon: info

The deviance is sometimes used to define optimization objectives. The deviance of each sample is zero for a perfect prediction and grows with the error, like a squared residual, and its expected value is approximately the scale. It can thus replace the squared residual in methods built for the Gaussian case:

- Modeling the dispersion: when the scale varies across samples, the deviance of each sample can be the response of a second GLM, with the scale as its mean, fit jointly with the GLM of the mean (McCullagh and Nelder[$^{[3]}$](#obs-ref-3), Section 10.2).
- Fitting a generalized additive model, a model that also learns how smooth the predicted mean is: one way of choosing the smoothness minimizes a score built on the deviance (Wood[$^{[4]}$](#obs-ref-4), Section 6.2.5).
:::

(pseudo-r2)=
### Pseudo-$R^2$

The log-likelihood is unbounded, so its magnitude is not informative on its own; {meth}`~nemos.observation_models.Observations.pseudo_r2` is an alternative score, normalized between 0 and 1[^negative-pseudo-r2]: the larger the score, the better the model. The normalization compares the model with a baseline that predicts the mean of `y` at every sample, called the null model. The pseudo-$R^2$ approaches 1 when the model predicts the observations much better than the null model, and drops towards 0 when it predicts them no better than the null model.

[^negative-pseudo-r2]: On a test set, the pseudo-$R^2$ can be negative, a sign of overfitting.

The two scores differ in the quantity they contrast: McFadden's uses the log-likelihood, $1 - \text{LL}_\text{model} / \text{LL}_\text{null}$, and Cohen's uses the deviance, $1 - D_\text{model} / D_\text{null}$.

:::{admonition} Why can't I use McFadden's score for Gamma or Gaussian observations?
:class: warning

Do not use McFadden's score for the Gamma and the Gaussian; use Cohen's score instead, for two reasons:

- McFadden's score can turn negative, and then a better model gets a lower score. This happens when the log-likelihood is positive, which is possible for continuous data because a density can exceed 1. Cohen's score does not have this problem: it is a ratio of deviances, and a deviance is never negative, because no mean gives the observations a higher likelihood than the observations themselves, $p(y \mid y)$.
- Cohen's score does not depend on the scale. For the Gaussian, it equals the usual $R^2$.
:::

The null model is fit to the same data as the model, so pseudo-$R^2$ can compare fits across datasets. The null model belongs to the same family as the model, so the pseudo-$R^2$ of two observation models are scored against different baselines; to compare observation models on the same data, compare their log-likelihoods, or their [AIC](../how_to_guide/compute_aic.md).

```{code-cell} ipython3
X_counts, y_counts = nmo.datasets.tuned_poisson(n_samples=500)
poisson_glm = nmo.glm.GLM().fit(X_counts, y_counts)
rate = poisson_glm.predict(X_counts)

mcfadden = poisson.pseudo_r2(y_counts, rate, score_type="pseudo-r2-McFadden")
cohen = poisson.pseudo_r2(y_counts, rate, score_type="pseudo-r2-Cohen")

print(mcfadden, cohen)
```

(obs-class-attributes)=
## Class attributes

`extra_params`, `rate_range` and `glm_convexity_preserving_links` are class attributes: their value depends only on the observation model class.

```{code-cell} ipython3
---
tags: [remove-input]
mystnb:
  markdown_format: myst
---
import re

from IPython.display import Markdown
from nemos._observation_model_builder import (
    AVAILABLE_OBSERVATION_MODELS,
    instantiate_observation_model,
)

rows = [
    "| distribution | `extra_params` | `rate_range` | `glm_convexity_preserving_links` |",
    "| --- | --- | --- | --- |",
]
for name in AVAILABLE_OBSERVATION_MODELS:
    obs = instantiate_observation_model(name)
    extra = ", ".join(obs.extra_params) or "-"
    rate = ", ".join(f"{b:g}" for b in obs.rate_range).replace("inf", r"\infty")
    links = ", ".join(f.__name__ for f in obs.glm_convexity_preserving_links)
    distribution = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
    rows.append(f"| {distribution} | {extra} | $({rate})$ | {links} |")
Markdown("\n".join(rows))
```

(obs-extra-params)=
### `extra_params`

The extra parameters of the family, other than the mean. The attribute maps the name of each extra parameter to its description: the range of valid values, the default, and whether it is separable, that is, whether the mean that maximizes the likelihood is the same for every value of the parameter. As the Poisson, the Bernoulli and the Categorical have no extra parameters, this attribute is empty for them.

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

and instantiates the object internally.

```{code-cell} ipython3
type(model.observation_model)
```

You can also pass an instance. For the built-in observation models, the name and the instance are equivalent. If you are using a custom observation model, you must pass it as an instance.

```{code-cell} ipython3
model = nmo.glm.GLM(observation_model=nmo.observation_models.NegativeBinomialObservations())
model.observation_model
```

## References
(obs-ref-1)=
[1] Dobson, A. J., & Barnett, A. G. (2018). *An introduction to generalized linear models* (4th ed.). CRC Press. [https://doi.org/10.1201/9781315182780](https://doi.org/10.1201/9781315182780)

(obs-ref-2)=
[2] Bishop, C. M. (2006). *Pattern recognition and machine learning*. Springer.

(obs-ref-3)=
[3] McCullagh, P., & Nelder, J. A. (1989). *Generalized linear models* (2nd ed.). Chapman and Hall.

(obs-ref-4)=
[4] Wood, S. N. (2017). *Generalized additive models: An introduction with R* (2nd ed.). Chapman and Hall/CRC.
