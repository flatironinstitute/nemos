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

# scikit-learn Transformers

Any basis can be converted into a scikit-learn transformer using `to_transformer()`.
The resulting object provides `fit`, `transform`, and `fit_transform` methods for use in pipelines and cross-validation.

```{code-cell} ipython3
import numpy as np
import nemos as nmo

# Transformers accept a single 2D array: (n_samples, n_features)
x = np.linspace(0, 1, 100)[:, np.newaxis]

basis = nmo.basis.BSplineEval(n_basis_funcs=5, bounds=(0, 1))
transformer = basis.to_transformer()
features = transformer.fit_transform(x)

features.shape
```

For evaluation bases whose domain depends on `bounds`, set those bounds explicitly before transforming.
If a basis accepts more than one input column, use `set_input_shape()` to specify the input structure.

See [Using bases as scikit-learn transformers](../sklearn_compatibility/basis_transformer.md) for details,
including composite bases and inputs with multiple columns.
