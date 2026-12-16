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

(composing_basis_function)=
# Composing multiple basis functions

In NeMoS, basis objects can be combined to describe dependence on multiple
inputs, such as position, speed, and head direction.

Two operators determine how their features are combined:

- **Addition** (`+`) concatenates features, giving each input its own contribution.
- **Multiplication** (`*`) forms products of features, allowing interactions
  between inputs.

The resulting objects use the same `compute_features` and `evaluate_on_grid`
methods as individual bases. They can also be combined with other bases.

In a GLM, these features contribute to the **linear predictor**. An additive
basis therefore describes additive contributions before the inverse link
function, not necessarily additive effects on the predicted mean.

This page shows how to [combine two bases](composite_basis_2d),
[build larger compositions](basis-larger-compositions), and
[access and configure their components](basis-component-access).

```{contents}
:local:
:depth: 2
```

(composite_basis_2d)=
## Combining two bases

Consider a model of activity as a function of two-dimensional position.
We define one basis for the x-coordinate and another for the y-coordinate:

```{code-cell} ipython3
import matplotlib.pyplot as plt
import numpy as np
import nemos as nmo

x_basis = nmo.basis.BSplineEval(
    n_basis_funcs=6, order=3, bounds=(0, 1), label="x"
)
y_basis = nmo.basis.MSplineEval(
    n_basis_funcs=5, order=3, bounds=(0, 1), label="y"
)

rng = np.random.default_rng(0)
x_coord = rng.uniform(size=200)
y_coord = rng.uniform(size=200)
```

Each array contains one coordinate per sample. The two bases need not belong
to the same family.

(basis-addition)=
### Addition: separate contributions

Add the bases to represent a sum of functions of the two coordinates:

$$
f(x, y) \approx
\sum_{i=0}^{k-1} \alpha_i a_i(x)
+
\sum_{j=0}^{h-1} \beta_j b_j(y).
$$

Here, $a_i$ and $b_j$ are the basis functions for x and y.
The contribution of x does not depend on y, and vice versa.

```{code-cell} ipython3
additive_basis = x_basis + y_basis
additive_basis
```

Pass one input per component, in left-to-right order:

```{code-cell} ipython3
additive_features = additive_basis.compute_features(x_coord, y_coord)
additive_features.shape
```

The output has shape `(200, 11)`: six features for x followed by five for y.
Addition **concatenates feature columns**; it does not add their values.

Equivalently, if the individual feature matrices are $X_x$ and $X_y$,

$$
X_{\mathrm{add}} = [X_x \mid X_y].
$$

```{code-cell} ipython3
x_features = x_basis.compute_features(x_coord)
y_features = y_basis.compute_features(y_coord)

np.allclose(
    additive_features,
    np.concatenate([x_features, y_features], axis=1),
)
```

(basis-multiplication)=
### Multiplication: interactions

Multiply the bases to represent dependence on combinations of x and y:

$$
f(x, y) \approx
\sum_{i=0}^{k-1}\sum_{j=0}^{h-1}
\alpha_{ij} a_i(x)b_j(y).
$$

The contribution associated with x can now vary with y.
The shapes that can be represented still depend on the chosen basis families
and numbers of functions.

```{code-cell} ipython3
product_basis = x_basis * y_basis
product_features = product_basis.compute_features(x_coord, y_coord)

product_features.shape
```

The output has shape `(200, 30)`: one column for each of the $6 \times 5$
pairs of basis functions.

Products are formed **within each sample**, not between different samples:

$$
X_{\mathrm{prod}}[t, ih+j]
=
X_x[t, i]X_y[t, j].
$$

```{code-cell} ipython3
expected = (
    x_features[:, :, None] * y_features[:, None, :]
).reshape(x_coord.size, -1)

np.allclose(product_features, expected)
```

For these one-dimensional inputs, the feature counts are:

| Composition | Feature count | Example |
| --- | --- | --- |
| `x_basis + y_basis` | $k + h$ | 11 |
| `x_basis * y_basis` | $k \times h$ | 30 |

:::{note}
Multiple channels passed to a single basis are transformed independently.
Multiplying bases explicitly creates interactions between their feature columns.
:::

(basis-composition-visualization)=
## Visualizing composed bases

`compute_features(x_coord, y_coord)` evaluates paired observations:
`x_coord[t]` and `y_coord[t]` belong to the same sample.

In contrast, `evaluate_on_grid` evaluates all combinations of grid coordinates:

```{code-cell} ipython3
grid_x, grid_y, additive_values = additive_basis.evaluate_on_grid(60, 60)
_, _, product_values = product_basis.evaluate_on_grid(60, 60)

additive_values.shape, product_values.shape
```

The shapes are `(60, 60, 11)` and `(60, 60, 30)`.
The first two axes index grid locations; the last indexes basis functions.

(plotting-2d-additive-basis-elements)=
### Additive and product elements

An additive element depends on only one coordinate, so it is constant along
the other coordinate. A product element combines dependence on both.

Here we select one function from each component and their product:

```{code-cell} ipython3
i, j = 2, 2

x_element = additive_values[..., i]
y_element = additive_values[..., x_basis.n_basis_funcs + j]
product_element = product_values[..., i * y_basis.n_basis_funcs + j]
```

```{code-cell} ipython3
:tags: [hide-input]

fig, axes = plt.subplots(
    1, 3, figsize=(9, 3), sharex=True, sharey=True
)
elements = (x_element, y_element, product_element)
titles = (
    rf"$a_{{{i}}}(x)$",
    rf"$b_{{{j}}}(y)$",
    rf"$a_{{{i}}}(x)b_{{{j}}}(y)$",
)

for ax, element, title in zip(axes, elements, titles):
    ax.contourf(grid_x, grid_y, element, cmap="Blues")
    ax.set(title=title, xlabel="x-coordinate", aspect="equal")

axes[0].set_ylabel("y-coordinate")
fig.tight_layout()
```

### Splitting additive features

Use `split_by_feature` to retrieve additive feature blocks by label,
without calculating column offsets:

```{code-cell} ipython3
feature_blocks = additive_basis.split_by_feature(
    additive_features, axis=1
)

feature_blocks["x"].shape, feature_blocks["y"].shape
```

The blocks have shapes `(200, 6)` and `(200, 5)`.

The same method works on grid values. Specify the last axis as the feature axis:

```{code-cell} ipython3
grid_blocks = additive_basis.split_by_feature(
    additive_values, axis=-1
)

x_element = grid_blocks["x"][..., i]
y_element = grid_blocks["y"][..., j]
```

Index basis functions along the **last axis**, leaving the grid axes intact.

(basis-larger-compositions)=
## Building larger compositions

Addition and multiplication can be nested to express different model structures.
Use parentheses to make the intended grouping clear.

### Combining interactions and separate contributions

For example, model a two-dimensional position effect together with a separate
speed effect:

$$
f(x, y, v) \approx
\sum_{i,j} \alpha_{ij} a_i(x)b_j(y)
+
\sum_{\ell} \gamma_\ell c_\ell(v).
$$

```{code-cell} ipython3
position_basis = x_basis * y_basis
position_basis.label = "position"

speed_basis = nmo.basis.RaisedCosineLinearEval(
    n_basis_funcs=4, bounds=(0, 1), label="speed"
)
combined_basis = position_basis + speed_basis

speed = rng.uniform(size=x_coord.size)
combined_features = combined_basis.compute_features(
    x_coord, y_coord, speed
)

combined_features.shape
```

The output has shape `(200, 34)`: 30 position features and four speed features.

Although the outer composition has two components, `compute_features`
takes **three inputs**, one for each atomic basis in left-to-right order.

Multiplying by the speed basis instead would allow position–speed interactions:

```{code-cell} ipython3
interaction_basis = position_basis * speed_basis
interaction_basis.compute_features(x_coord, y_coord, speed).shape
```

This produces `(200, 120)` features.

### Repeated products

The power operator is a shortcut for repeated multiplication:

```{code-cell} ipython3
base = nmo.basis.RaisedCosineLinearEval(
    n_basis_funcs=4, bounds=(0, 1)
)
power_basis = base**3

power_features = power_basis.compute_features(
    x_coord, y_coord, speed
)
power_features.shape
```

This is equivalent to `base * base * base`, producing `(200, 64)` features.
It still takes three inputs: it does not cube the values of a single
feature matrix.

:::{warning}
Product feature counts grow quickly. For $N$ one-dimensional inputs with
$K$ basis functions each, `compute_features` returns a matrix of shape
$(T, K^N)$, where $T$ is the number of samples.

Grid evaluation also grows with the number of grid locations. Using $G$
points per input produces $G^N K^N$ values.
:::

### Combining evaluation and convolution

Evaluation and convolution bases can also be composed. For example,
combine a position-dependent contribution with a spike-history contribution:

```{code-cell} ipython3
history_basis = nmo.basis.RaisedCosineLogConv(
    n_basis_funcs=3, window_size=10, label="history"
)
position_history_basis = position_basis + history_basis

spikes = rng.poisson(lam=0.1, size=x_coord.size)
position_history_features = position_history_basis.compute_features(
    x_coord, y_coord, spikes
)

position_history_features.shape
```

The output has shape `(200, 33)`: 30 position features and three history
features. Each component transforms its own input before the results are
combined.

The convolution block retains its usual padding. With the default causal
settings, its first 10 rows contain `NaN`.

Use `compute_features` to construct these model inputs.
`evaluate_on_grid` visualizes basis functions; it does not filter a recording.

(basis-component-access)=
## Accessing components

Composite bases store their two operands as `basis1` and `basis2`.
Larger compositions therefore form a tree:

```{code-cell} ipython3
combined_basis
```

For `combined_basis`, the first operand is the position product and the
second is the speed basis:

```{code-cell} ipython3
combined_basis.basis1, combined_basis.basis2
```

The x-coordinate basis can be reached through the nested structure:

```{code-cell} ipython3
combined_basis.basis1.basis1
```

### Retrieving components by label

Labels provide a more readable way to retrieve components:

```{code-cell} ipython3
combined_basis["x"]
```

They also work for composite components:

```{code-cell} ipython3
combined_basis["position"]
```

Without a custom label, a composite receives an expression-like label,
such as `"(x + y)"`:

```{code-cell} ipython3
additive_basis["(x + y)"]
```

A custom composite label can be assigned after composition, as above,
or supplied when constructing the composite explicitly:

```{code-cell} ipython3
named_basis = nmo.basis.AdditiveBasis(
    nmo.basis.BSplineEval(n_basis_funcs=5, label="input1"),
    nmo.basis.MSplineEval(n_basis_funcs=5, label="input2"),
    label="inputs",
)
```

### Unique labels

Explicit labels must be unique within a composition. Combining two bases
with the same explicit label raises an error:

```{code-cell} ipython3
:tags: [raises-exception]

nmo.basis.BSplineEval(
    n_basis_funcs=5, label="duplicate"
) + nmo.basis.MSplineEval(
    n_basis_funcs=5, label="duplicate"
)
```

If labels are omitted, NeMoS generates them from class names and adds
numerical suffixes when needed:

```{code-cell} ipython3
unnamed_basis = (
    nmo.basis.BSplineEval(n_basis_funcs=6)
    + nmo.basis.BSplineEval(n_basis_funcs=5)
)
unnamed_basis
```

Use informative labels to make component access and parameter configuration
easier to read.

(basis-composite-parameters)=
## Configuring component parameters

Retrieve a component by label to inspect or change its parameters:

```{code-cell} ipython3
combined_basis["x"].n_basis_funcs
```

```{code-cell} ipython3
combined_basis["x"].n_basis_funcs = 8

combined_features = combined_basis.compute_features(
    x_coord, y_coord, speed
)
combined_features.shape
```

The output now has shape `(200, 44)`: $8 \times 5$ position features plus
four speed features.

Changes to a component are reflected in its containing composite.
Previously computed feature arrays are not updated; recompute them after
changing parameters.

### Using `get_params` and `set_params`

`get_params` returns a dictionary of parameters, including component
parameters identified by their labels:

```{code-cell} ipython3
params = combined_basis.get_params()

params["x__n_basis_funcs"], params["speed__bounds"]
```

Component parameter keys use a double underscore:

```text
<label>__<parameter>
```

Pass these keys to `set_params` to update multiple parameters together:

```{code-cell} ipython3
combined_basis.set_params(
    x__n_basis_funcs=6,
    speed__n_basis_funcs=5,
)

combined_basis.compute_features(x_coord, y_coord, speed).shape
```

The output has shape `(200, 35)`.

Auto-generated labels can also be used as parameter prefixes. Inspect
`get_params()` for the available keys, or provide explicit labels to keep
them predictable.

:::{note}
`get_params` and `set_params` support scikit-learn parameter configuration.
These component keys are also used when defining parameter grids for
cross-validation. See the [pipeline tutorial](sklearn-how-to) for an example.
:::
