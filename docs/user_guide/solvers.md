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

import warnings

warnings.filterwarnings(
    "ignore",
    message="Solver state .* does not have a ``.converged``",
    category=UserWarning,
)
```

(solvers-overview)=
# Solvers

In NeMoS, a solver implements a general-purpose nonlinear optimization algorithm: it minimizes a loss over a pytree of parameters, optionally penalized by a [regularizer](regularizers-overview).

Models such as [`GLM`](nemos.glm.GLM) and [`GLMHMM`](nemos.glm_hmm.GLMHMM) create a solver from their `solver_name` and `solver_kwargs` and use it to minimize their loss. After fitting, you can access it directly as `model.solver`.

The rest of this page is organized as follows:

- [Available Solvers](solvers-available) lists the solvers, the regularizers each accepts, and which ones support stochastic optimization.
- [Usage](solvers-usage) shows minimal examples of using solvers in a model and on your own loss.
- The remaining sections document the initialization and the methods, and how to write and register your own solver.

```{contents}
:local:
:depth: 2
```

(solvers-available)=
## Available Solvers

Each algorithm is implemented by one or more backends. The table below is generated from a registry of the available solvers: the regularizers are those that accept the algorithm, and the last column marks the algorithms that support stochastic optimization. For a comparison of their speed and accuracy, see the [benchmarks](solver-selection).

```{code-cell} ipython3
---
tags: [hide-input]
mystnb:
  markdown_format: myst
---
from IPython.display import Markdown

from nemos import solvers
from nemos._regularizer_builder import (
    AVAILABLE_REGULARIZERS,
    instantiate_regularizer,
)

regularizers = {name: instantiate_regularizer(name) for name in AVAILABLE_REGULARIZERS}

rows = [
    "| algorithm | backends | regularizers | stochastic |",
    "| --- | --- | --- | --- |",
]
for algo in solvers.list_available_algorithms():
    backends = ", ".join(f"`{b}`" for b in solvers.list_algo_backends(algo))
    accepted = ", ".join(
        name for name, reg in regularizers.items() if algo in reg.allowed_solvers
    )
    stochastic = "yes" if solvers.supports_stochastic(algo) else ""
    rows.append(f"| `{algo}` | {backends} | {accepted} | {stochastic} |")
Markdown("\n".join(rows))
```

(solvers-usage)=
## Usage

### In a model

A model takes the algorithm by name, as `solver_name`, and its settings as `solver_kwargs`. The name is used to select a solver from a [registry](solvers-available), and the model stores the selection as `solver_spec`: the algorithm, the backend, and the class implementing it.

```{code-cell} ipython3
import nemos as nmo

model = nmo.glm.GLM(solver_name="LBFGS", solver_kwargs={"tol": 1e-8})
model.solver_spec
```

Append `[backend]` to the name to select a backend other than the default.

```{code-cell} ipython3
model = nmo.glm.GLM(solver_name="GradientDescent[optax+optimistix]")
model.solver_spec
```

### On its own

To minimize a loss of your own, select the solver with [`get_solver`](nemos.solvers.get_solver), and initialize its `implementation` class with the loss, a regularizer and its strength. The loss takes the parameters, a pytree of arrays, followed by any positional arguments, here the data.

```{code-cell} ipython3
import jax.numpy as jnp

X, y = nmo.datasets.tuned_gaussian(n_samples=500)


def least_squares(params, X, y):
    return jnp.mean((y - X @ params["coef"] - params["intercept"]) ** 2)


init_params = {"coef": jnp.zeros(X.shape[1]), "intercept": jnp.zeros(1)}

solver_class = nmo.solvers.get_solver("LBFGS").implementation
solver = solver_class(
    least_squares,
    nmo.regularizer.UnRegularized(),
    None,  # regularizer strength, none without a penalty
    has_aux=False,
    init_params=init_params,
)
```

`run` minimizes the loss, and passes the data on to it.

```{code-cell} ipython3
params, state, aux = solver.run(init_params, X, y)
params
```

See [Initialization](solvers-initialization) and [Methods](solvers-methods) for each argument and method.

(solvers-initialization)=
## Initialization

A solver is initialized with:

- the loss, called as `loss(params, *args)`;
- the regularizer and its strength, which define the penalty added to the loss: `UnRegularized()` and `None` for no penalty;
- `has_aux`, `True` if the loss returns a tuple of a scalar and auxiliary values, `False` if it returns a scalar;
- `init_params`, the initial parameters, which the regularizer uses to set up the penalty;
- the solver settings, as keyword arguments.

The settings are the same as the keys of a model's `solver_kwargs`. To see them, print the solver's documentation with [`get_solver_documentation`](nemos.solvers.get_solver_documentation). The next cell prints the start of the `LBFGS` docstring, up to the list of accepted arguments, which [`get_accepted_arguments`](nemos.solvers.AbstractSolver.get_accepted_arguments) also returns.

```{code-cell} ipython3
from nemos.solvers import get_solver_documentation

doc = get_solver_documentation("LBFGS")
print("\n".join(doc.splitlines()[:27]))
```

For example, a tighter tolerance and a larger number of iterations:

```{code-cell} ipython3
solver = solver_class(
    least_squares,
    nmo.regularizer.UnRegularized(),
    None,
    has_aux=False,
    init_params=init_params,
    tol=1e-10,
    maxiter=1000,
)
```

(solvers-methods)=
## Methods

Every method takes the parameters first, and passes its other positional arguments, here `X` and `y`, on to the loss.

### `init_state`

[`init_state`](nemos.solvers.AbstractSolver.init_state) returns the initial state of the solver, which holds what the algorithm carries from one step to the next. Its content depends on the solver.

```{code-cell} ipython3
state = solver.init_state(init_params, X, y)
```

### `update`

[`update`](nemos.solvers.AbstractSolver.update) takes one step from the current parameters and state. It returns the new parameters, the new state, and the auxiliary values of the loss, `None` when `has_aux=False`.

```{code-cell} ipython3
params = init_params
for _ in range(10):
    params, state, aux = solver.update(params, state, X, y)

least_squares(params, X, y)
```

A loop over `update` allows you to run your own code between steps, see the [manual batching guide](../how_to_guide/manual_batching_loop.md) for an example.

### `run`

[`run`](nemos.solvers.AbstractSolver.run) starts from the initial parameters and takes steps until the convergence criterion is met, or `maxiter` steps are taken. It returns the same three values as `update`.

```{code-cell} ipython3
params, state, aux = solver.run(init_params, X, y)

least_squares(params, X, y)
```

### `stochastic_run`

The solvers that support stochastic optimization, marked in [Available Solvers](solvers-available), also implement [`stochastic_run`](nemos.solvers.AbstractSolver.stochastic_run). It takes a [data loader](nemos.batching.DataLoader), such as [`ArrayDataLoader`](nemos.batching.ArrayDataLoader), in place of the data, and runs the algorithm on its batches, for `n_passes` passes over the data.

```{code-cell} ipython3
from nemos.batching import ArrayDataLoader

loader = ArrayDataLoader(X, y, batch_size=50, shuffle="full")

gd_class = nmo.solvers.get_solver("GradientDescent").implementation
gd = gd_class(
    least_squares,
    nmo.regularizer.UnRegularized(),
    None,
    has_aux=False,
    init_params=init_params,
    stepsize=0.05,
    acceleration=False,  # stochastic optimization requires no acceleration
)

params, state, aux = gd.stochastic_run(init_params, loader, n_passes=20)

least_squares(params, X, y)
```

:::{admonition} Stochastic solvers
:class: note

A stochastic solver takes each step on a batch of the data rather than on all of it, which allows fitting data that do not fit in memory. The stochastic solvers are of two kinds:

- `GradientDescent` and `ProximalGradient` step along the gradient of the loss on the batch. They need an explicit step size and no acceleration, as in the example above.
- `SVRG` and `ProxSVRG` correct the gradient on the batch with the full gradient at a reference point, computed once per pass over the data, which reduces the variance of the steps.

Models use these solvers through [`stochastic_fit`](nemos.glm.GLM.stochastic_fit), which takes a data loader in place of `X` and `y`. The how-to guides cover [stochastic optimization](../how_to_guide/stochastic_fit.md) and [writing a custom data loader](../how_to_guide/custom_dataloader.md).
:::

(solvers-custom)=
## Custom solvers

(solvers-writing)=
### Writing a solver

A solver does not need to inherit from a NeMoS class. Any class can be used as a solver, provided it has the methods listed below, with the same signatures. This list of methods is the [`SolverProtocol`](nemos.solvers.SolverProtocol), and its methods are the ones described in [Initialization](solvers-initialization) and [Methods](solvers-methods).

```{code-cell} ipython3
---
tags: [hide-input]
mystnb:
  markdown_format: myst
---
import ast
import inspect
import textwrap

from nemos.solvers import SolverProtocol

# the source of SolverProtocol, without its docstrings
source = textwrap.dedent(inspect.getsource(SolverProtocol))
docstring_lines = set()
for node in ast.walk(ast.parse(source)):
    if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(node):
        docstring_lines.update(range(node.body[0].lineno - 1, node.body[0].end_lineno))
lines = [line for i, line in enumerate(source.splitlines()) if i not in docstring_lines]
Markdown("```python\n" + "\n".join(lines) + "\n```")
```

In these signatures:

- `Params` is a pytree of arrays.
- `SolverState` can be any object. It usually stores the intermediate values that the algorithm uses to select the next step at each `update`, such as the current gradient or the current step size.
- `StepResult` is the tuple `(params, state, aux)`, with `aux` the auxiliary values of the loss.
- `get_accepted_arguments` returns the set of argument names that the solver takes as settings.

:::{admonition} No regularization
:class: note

A solver always receives a regularizer. For a loss without a penalty, pass `UnRegularized()` and strength `None` to `__init__`: the `penalized_loss` of `UnRegularized` returns the loss unchanged.
:::

For example, the class below implements gradient descent with a fixed step size. Its state records the number of steps taken and the last loss value.

```{code-cell} ipython3
import jax


class SimpleGD:
    """Gradient descent with a fixed step size."""

    def __init__(
        self,
        unregularized_loss,
        regularizer,
        regularizer_strength,
        has_aux,
        init_params=None,
        stepsize=0.01,
        maxiter=1000,
    ):
        loss = regularizer.penalized_loss(
            unregularized_loss, init_params, regularizer_strength
        )
        self.value_and_grad = jax.jit(jax.value_and_grad(loss, has_aux=has_aux))
        self.has_aux = has_aux
        self.stepsize = stepsize
        self.maxiter = maxiter

    @classmethod
    def get_accepted_arguments(cls):
        return {"stepsize", "maxiter"}

    def init_state(self, init_params, *args):
        return {"n_steps": 0, "loss": jnp.inf}

    def update(self, params, state, *args):
        value, grad = self.value_and_grad(params, *args)
        loss, aux = value if self.has_aux else (value, None)
        params = jax.tree.map(lambda p, g: p - self.stepsize * g, params, grad)
        # the loss is evaluated before the step
        return params, {"n_steps": state["n_steps"] + 1, "loss": loss}, aux

    def run(self, init_params, *args):
        params, state = init_params, self.init_state(init_params, *args)
        for _ in range(self.maxiter):
            params, state, aux = self.update(params, state, *args)
        return params, state, aux
```

:::{admonition} A minimal example
:class: warning

Do not use `SimpleGD` in real applications. It takes a fixed number of steps, `maxiter`, without checking for convergence, and loops in Python.
:::

(solvers-registering)=
### Registering a solver

Once a class follows the protocol above, registering it allows you to use it as any other solver: a model selects it by name, as `solver_name`, and takes its settings as `solver_kwargs`.

[`register`](nemos.solvers.register) adds the class under an algorithm name and a backend name, and validates it: it checks that the class has the methods and signatures above.

To be used in a model, a solver must also be allowed by the model's regularizer. Call [`allow_solver`](nemos.regularizer.Regularizer.allow_solver) with the algorithm name on each regularizer class that is compatible with the solver. A model with any other regularizer raises an error, which lists the allowed solvers and tells you how to allow yours.

For example, register `SimpleGD`, allow it for losses without a penalty, and fit a model with it. After fitting, the model stores the final state of the solver as `solver_state_`.

```{code-cell} ipython3
nmo.solvers.register("SimpleGD", SimpleGD, backend="mybackend")
nmo.regularizer.UnRegularized.allow_solver("SimpleGD")

model = nmo.glm.GLM(
    observation_model="Gaussian",
    solver_name="SimpleGD",
    solver_kwargs={"stepsize": 0.1, "maxiter": 500},
).fit(X, y)

model.solver_state_
```

:::{dropdown} Registration options
:color: info
:icon: info

With `test_ridge_without_aux=True` or `test_ridge_with_aux=True`, `register` also runs the solver on a small ridge regression, with a loss that returns a scalar or a tuple with auxiliary values. To validate a class without registering it, use [`validate_solver_class`](nemos.solvers.validate_solver_class). Registering a class under an algorithm and backend name that are already taken raises an error, unless you pass `replace=True`, for example when re-running a notebook cell.
:::

#### Default backend

An algorithm can have several backends, listed by [`list_algo_backends`](nemos.solvers.list_algo_backends), and a model given the algorithm name alone uses the default one. If your class implements an algorithm that is already available, register it under the same algorithm name with a new backend.

For example, register `SimpleGD` as a new backend of `GradientDescent`, and make it the default. A model given `solver_name="GradientDescent"` then selects it.

```{code-cell} ipython3
nmo.solvers.register(
    "GradientDescent",
    SimpleGD,
    backend="mybackend",
    default=True
)

nmo.glm.GLM(solver_name="GradientDescent").solver_spec
```

:::{admonition} Backends of the same algorithm
:class: note

The regularizers that accept the algorithm accept the new backend too, without calling `allow_solver`. A model selects a backend other than the default with `"algorithm[backend]"`, and [`set_default_backend`](nemos.solvers.set_default_backend) changes the default after registration.
:::

The [custom solver guide](../how_to_guide/custom_solvers.md) walks through a complete example, wrapping a SciPy optimizer.
