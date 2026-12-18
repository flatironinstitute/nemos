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

# Custom

A basis can be built from your own functions with `CustomBasis`.
Pass a list of functions, then call `compute_features()` to evaluate them on your input:

```{code-cell} ipython3
import jax.numpy as jnp
import nemos as nmo

x = jnp.linspace(0, 2 * jnp.pi, 100)

basis = nmo.basis.CustomBasis(funcs=[jnp.sin, jnp.cos])
features = basis.compute_features(x)

features.shape
```

Each column contains the output of one function, here sine and cosine, respectively.

See [How to Define A Custom Basis Class](../../how_to_guide/define_a_custom_basis.md) for more examples.
