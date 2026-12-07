(developers-example-tags)=
# Example tags

Every executable page under `docs/tutorials/` and `docs/how_to_guide/` includes a `nemos_tags` block in its frontmatter, next to `jupytext` and `kernelspec`.
The lists of examples the landing page links to are generated from it, so a page with no block, or with a value outside the vocabulary below, won't be listed.
```yaml
nemos_tags:
  model: [PopulationGLM]
  observation_model: [Poisson]
  regularizer: [Ridge]
  signal: [spike counts]
  topic: [stochastic fit, scalability]
  data: simulated
  description: Fit a population GLM by mini-batch stochastic optimization on data read from an NWB file.
```

| field | values                                                                                         |
| --- |------------------------------------------------------------------------------------------------|
| `model` | `GLM`, `PopulationGLM`, `GLMHMM`, `ClassifierGLM`                                              |
| `observation_model` | `Poisson`, `Gamma`, `Gaussian`, `Bernoulli`, `NegativeBinomial`, `Categorical`                 |
| `regularizer` | `Ridge`, `Lasso`, `ElasticNet`, `GroupLasso`                                              |
| `signal` | `spike counts`, `calcium imaging`, `lfp`, `behavior choices`, `behavior tracking`, `continuous` |
| `topic` | `feature design`, `variable selection`, `cross-validation`, `regularization`, `stochastic fit`, `scalability`, `functional connectivity`, `simulation`, `custom components`, `receptive fields`, `latent states`, `initialization`, `model comparison` |
| `data` | `recorded`, `simulated`                                                                        |
| `description` | free text, one sentence                                                                        |

- A new example **must** carry all seven fields, with `model`, `observation_model`, `regularizer`, `signal` and `topic` as lists, empty where nothing applies — `convolve_large_arrays.md` fits no model and leaves `model`, `observation_model` and `regularizer` empty, and a page that fits only unregularized models leaves `regularizer` empty.
- `description` **must** be a non-empty string; it is shown next to the example's title in the examples table, so it **should** say what the page fits or builds in one sentence.
- A new value **should** be added to this note in the same change, so the vocabulary stays discoverable.

Sphinx exposes the block as `env.metadata[docname]["nemos_tags"]`, where `myst_parser` leaves it as a **JSON string**; the generator has to `json.loads` it rather than index it as a dict.

The extension `sphinxext/nemos_examples.py` reads the tags back:

- `write_examples_index` runs on `build-finished` and writes `_build/html/_static/examples.json`, one entry per tagged page: its tags plus `title` and `url`, the latter relative to the site root. It is written into the build and not the sources, so it never needs committing.
- The `nemos-examples` directive renders a link to the Example Finder with its options as filters; values within a field are comma-separated. A page linking to its examples **should** use it, so the link is resolved relative to the page:

````md
```{nemos-examples}
:model: GLM, PopulationGLM
```
````

- The `nemos-examples` role renders the same link inline, for places a directive cannot go, such as a table cell. Fields are `field=values` pairs separated by `;`. The link text goes before the fields, which are then enclosed in `<>`; without it, the text is "examples":

```md
{nemos-examples}`spike counts <observation_model=Poisson>`
```
