import ast
import importlib
import inspect
import itertools
import pkgutil
import sys
import warnings
from contextlib import nullcontext as does_not_raise

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy as sp
import scipy.stats as sts
import statsmodels.api as sm
from numba import njit
from sklearn.base import clone

import nemos as nmo
from code_tree_utilities import (
    attribute_writes,
    computed_name_writes,
    public_fit_state_writers,
)

# Import helpers from conftest
from conftest import (
    AVAILABLE_OBSERVATION_MODELS,
    OBSERVATION_PER_MODEL,
    MockRegressor,
    _base_regressor_subclass_id,
    is_population_model,
)
from nemos._inverse_link_function_builder import LINK_NAME_TO_FUNC
from nemos._observation_model_builder import instantiate_observation_model
from nemos.batching import ArrayDataLoader
from nemos.glm.validation import (
    ClassifierGLMValidator,
    GLMValidator,
    PopulationClassifierGLMValidator,
    PopulationGLMValidator,
)
from nemos.glm_hmm.validation import GLMHMMValidator
from nemos.solvers._fista import OptimistixNAG
from nemos.solvers._optax_optimistix_solvers import OptimistixOptaxGradientDescent

# Import every submodule so all nemos classes are registered before collection.
# this is used to collect all classes that have an observation model present in
# the package.
for _, _modname, _ in pkgutil.walk_packages(nmo.__path__, prefix="nemos."):
    importlib.import_module(_modname)

MODEL_REGISTRY = {
    "GLM": nmo.glm.GLM,
    "ClassifierGLM": nmo.glm.ClassifierGLM,
    "PopulationGLM": nmo.glm.PopulationGLM,
    "GLMHMM": nmo.glm_hmm.GLMHMM,
}

VALIDATOR_REGISTRY = {
    "GLM": GLMValidator(),
    "ClassifierGLM": ClassifierGLMValidator(config={"n_classes": 4}),
    "ClassifierPopulationGLM": PopulationClassifierGLMValidator(
        config={"n_classes": 4}
    ),
    "PopulationGLM": PopulationGLMValidator(),
    "GLMHMM": GLMHMMValidator(n_states=3),  # n_states=3 matches the fixture default
}

MAX_PARAM_LENGTH = {
    "GLM": 3,
    "ClassifierGLM": 2,
    "ClassifierPopulationGLM": 2,
    "PopulationGLM": 3,
    "GLMHMM": 5,
}

DEFAULT_OBS_SHAPE = {
    "GLM": (500,),
    "ClassifierGLM": (500,),
    "ClassifierPopulationGLM": (500, 3),
    "PopulationGLM": (500, 3),
    "GLMHMM": (500,),
}

HARD_CODED_GET_PARAMS_KEYS = {
    "GLM": {
        "fit_intercept",
        "fix_params",
        "inverse_link_function",
        "observation_model",
        "regularizer",
        "regularizer_strength",
        "solver_kwargs",
        "solver_name",
    },
    "ClassifierGLM": {
        "fit_intercept",
        "fix_params",
        "inverse_link_function",
        "classes",
        "regularizer",
        "regularizer_strength",
        "solver_kwargs",
        "solver_name",
    },
    "ClassifierPopulationGLM": {
        "feature_mask",
        "fit_intercept",
        "fix_params",
        "inverse_link_function",
        "classes",
        "regularizer",
        "regularizer_strength",
        "solver_kwargs",
        "solver_name",
    },
    "PopulationGLM": {
        "feature_mask",
        "fit_intercept",
        "fix_params",
        "inverse_link_function",
        "observation_model",
        "regularizer",
        "regularizer_strength",
        "solver_kwargs",
        "solver_name",
    },
    "GLMHMM": {
        "dirichlet_initial_proba",
        "dirichlet_transition_proba",
        "estep_type",
        "hmm_initialization_funcs",
        "inverse_link_function",
        "maxiter",
        "model_initialization_funcs",
        "n_states",
        "observation_model",
        "regularizer",
        "regularizer_strength",
        "seed",
        "solver_kwargs",
        "solver_name",
        "tol",
    },
}

MODEL_WITH_LINK_FUNCTION_REGISTRY = {
    "GLM": nmo.glm.GLM,
    "ClassifierGLM": nmo.glm.ClassifierGLM,
    "ClassifierPopulationGLM": nmo.glm.ClassifierPopulationGLM,
    "PopulationGLM": nmo.glm.PopulationGLM,
    "GLMHMM": nmo.glm_hmm.GLMHMM,
}

DEFAULTS = {
    "GLM": dict(),
    "PopulationGLM": dict(),
    "ClassifierGLM": dict(),
    "ClassifierPopulationGLM": dict(),
    "GLMHMM": {"n_states": 3},
}

# Maps model name to a function that extracts the params seen by the GLM solver
# (i.e. what the regularizer/proximal operator operates on).
# Default (no entry) = identity: the full model_params IS the solver-level params.
# Add an entry only for models whose solver receives a nested sub-structure.
SOLVER_PARAMS_REGISTRY = {
    "GLMHMM": lambda p: p.model_params,
}


INSTANTIATE_MODEL_ONLY = [
    {"model": m, "obs_model": o, "simulate": False}
    for m in MODEL_REGISTRY.keys()
    for o in OBSERVATION_PER_MODEL[m]
]

INSTANTIATE_MODEL_AND_SIMULATE = [
    {"model": m, "obs_model": o, "simulate": True}
    for m in MODEL_REGISTRY.keys()
    for o in OBSERVATION_PER_MODEL[m]
]

INSTANTIATE_MODEL_ONLY_LINK = [
    {"model": m, "obs_model": o, "simulate": False}
    for m in MODEL_WITH_LINK_FUNCTION_REGISTRY.keys()
    for o in OBSERVATION_PER_MODEL[m]
]

INSTANTIATE_MODEL_AND_SIMULATE_LINK = [
    {"model": m, "obs_model": o, "simulate": True}
    for m in MODEL_WITH_LINK_FUNCTION_REGISTRY.keys()
    for o in OBSERVATION_PER_MODEL[m]
]


def _add_zeros(y):
    """Set some elements to zero so Bernoulli observation model doesn't raise."""
    zero_ind = np.random.choice(y.shape[0], y.shape[0] // 10, replace=False)
    y[zero_ind, ...] = 0
    return y


class _TwoLeafModule(eqx.Module):
    a: jnp.ndarray
    b: jnp.ndarray


# Pytree factories keyed by id; each takes n_samples and returns a pytree of arrays.
_PYTREE_X_FACTORIES = {
    "dict": lambda n: {"a": jnp.ones((n, 1)), "b": jnp.ones((n, 1))},
    "eqx_module": lambda n: _TwoLeafModule(a=jnp.ones((n, 1)), b=jnp.ones((n, 1))),
    "dict_list": lambda n: {"a": [jnp.ones((n, 1))], "b": jnp.ones((n, 1))},
}

# One entry per (model, obs_model) pair; all pytree types are tested for each.
_MODEL_CONFIGS = [
    ("GLM", "Poisson"),
    ("PopulationGLM", "Poisson"),
    ("ClassifierGLM", "Categorical"),
    ("ClassifierPopulationGLM", "Categorical"),
    ("GLMHMM", "Bernoulli"),
]

_MODEL_PYTREE_X_CASES = [
    pytest.param(
        {"model": model, "obs_model": obs_model, "simulate": True},
        factory(DEFAULT_OBS_SHAPE[model][0]),
        id=f"{model}-{pytree_id}",
    )
    for model, obs_model in _MODEL_CONFIGS
    for pytree_id, factory in _PYTREE_X_FACTORIES.items()
]


@pytest.fixture
def initial_param_length(instantiate_base_regressor_subclass):
    fixture = instantiate_base_regressor_subclass
    model = fixture.model
    return len(model.param_names)


@pytest.fixture
def validator(instantiate_base_regressor_subclass):
    model = instantiate_base_regressor_subclass.model
    validator = VALIDATOR_REGISTRY[model.__class__.__name__]
    orig_validator = model._validator
    return eqx.tree_at(
        lambda x: (x.to_model_params, x.from_model_params, x.model_param_names),
        validator,
        (
            orig_validator.to_model_params,
            orig_validator.from_model_params,
            orig_validator.model_param_names,
        ),
        is_leaf=lambda x: x is None,
    )


def _valid_init_params(fixture):
    """Return the canonical user-facing init_params tuple for any model fixture.

    Uses VALIDATOR_REGISTRY so the returned tuple has the right length and
    structure for the model (e.g. 2-tuple for GLM, 5-tuple for GLMHMM).
    """
    from_model_params = fixture.model._validator.from_model_params
    return from_model_params(fixture.params)


def _solver_params(model_params, model_name):
    """Return the params at the level seen by the GLM solver / regularizer.

    For flat models (GLM, PopulationGLM) this is model_params itself.
    For nested models (GLMHMM) the EM params wrap a GLM-level sub-pytree;
    SOLVER_PARAMS_REGISTRY provides the extractor for those cases.
    """
    return SOLVER_PARAMS_REGISTRY.get(model_name, lambda p: p)(model_params)


class TestModelVsPytree:
    """Test that public model API accepts arbitrary pytree X inputs."""

    @pytest.fixture(autouse=True)
    def _patch_optimizer(
        self,
        patch_optimizer_run,
        patch_optimizer_update,
        instantiate_base_regressor_subclass,
    ):
        model_cls = instantiate_base_regressor_subclass.model.__class__
        patch_optimizer_run(model_cls)
        patch_optimizer_update(model_cls)

    @pytest.mark.parametrize(
        "instantiate_base_regressor_subclass, pytree_x",
        _MODEL_PYTREE_X_CASES,
        indirect=["instantiate_base_regressor_subclass"],
    )
    @pytest.mark.solver_related
    def test_initialize_params_pytree_x(
        self, instantiate_base_regressor_subclass, pytree_x
    ):
        """initialize_params runs without error when X is an arbitrary pytree."""
        fixture = instantiate_base_regressor_subclass
        model = fixture.model
        model.initialize_params(pytree_x, fixture.y)

    @pytest.mark.parametrize(
        "instantiate_base_regressor_subclass, pytree_x",
        _MODEL_PYTREE_X_CASES,
        indirect=["instantiate_base_regressor_subclass"],
    )
    @pytest.mark.solver_related
    def test_initialize_optimizer_and_state_pytree_x(
        self, instantiate_base_regressor_subclass, pytree_x
    ):
        """initialize_optimizer_and_state runs without error when X is an arbitrary pytree."""
        fixture = instantiate_base_regressor_subclass
        model = fixture.model
        params = model.initialize_params(pytree_x, fixture.y)
        model.initialize_optimizer_and_state(params, pytree_x, fixture.y)

    @pytest.mark.parametrize(
        "instantiate_base_regressor_subclass, pytree_x",
        _MODEL_PYTREE_X_CASES,
        indirect=["instantiate_base_regressor_subclass"],
    )
    @pytest.mark.solver_related
    def test_update_pytree_x(self, instantiate_base_regressor_subclass, pytree_x):
        """update runs without error when X is an arbitrary pytree."""
        fixture = instantiate_base_regressor_subclass
        model = fixture.model
        params = model.initialize_params(pytree_x, fixture.y)
        if issubclass(model.__class__, nmo.glm_hmm.GLMHMM):
            # GLMHMM requires session_starts to be passed to update
            session_starts = jnp.zeros(fixture.y.shape[0], dtype=bool).at[0].set(True)
            opt_state = model.initialize_optimizer_and_state(
                params, pytree_x, fixture.y, session_starts=session_starts
            )
            model.update(params, opt_state, pytree_x, fixture.y, session_starts)
        else:
            opt_state = model.initialize_optimizer_and_state(
                params, pytree_x, fixture.y
            )
            model.update(params, opt_state, pytree_x, fixture.y)

    @pytest.mark.parametrize(
        "instantiate_base_regressor_subclass, pytree_x",
        _MODEL_PYTREE_X_CASES,
        indirect=["instantiate_base_regressor_subclass"],
    )
    @pytest.mark.solver_related
    def test_fit_pytree_x(self, instantiate_base_regressor_subclass, pytree_x):
        """fit runs without error when X is an arbitrary pytree."""
        fixture = instantiate_base_regressor_subclass
        model = fixture.model
        model.fit(pytree_x, fixture.y)

    @pytest.mark.parametrize(
        "instantiate_base_regressor_subclass, pytree_x",
        _MODEL_PYTREE_X_CASES,
        indirect=["instantiate_base_regressor_subclass"],
    )
    @pytest.mark.solver_related
    def test_predict_pytree_x(self, instantiate_base_regressor_subclass, pytree_x):
        """predict output shape matches y after fitting with pytree X."""
        fixture = instantiate_base_regressor_subclass
        model = fixture.model
        if not hasattr(model, "predict"):
            pytest.skip(f"{type(model).__name__} does not implement predict")
        model.fit(pytree_x, fixture.y)
        assert model.predict(pytree_x).shape == fixture.y.shape

    @pytest.mark.parametrize(
        "instantiate_base_regressor_subclass, pytree_x",
        _MODEL_PYTREE_X_CASES,
        indirect=["instantiate_base_regressor_subclass"],
    )
    @pytest.mark.solver_related
    def test_score_pytree_x(self, instantiate_base_regressor_subclass, pytree_x):
        """score returns a scalar after fitting with pytree X."""
        fixture = instantiate_base_regressor_subclass
        model = fixture.model
        model.fit(pytree_x, fixture.y)
        assert model.score(pytree_x, fixture.y).ndim == 0

    @pytest.mark.parametrize(
        "instantiate_base_regressor_subclass, pytree_x",
        _MODEL_PYTREE_X_CASES,
        indirect=["instantiate_base_regressor_subclass"],
    )
    @pytest.mark.solver_related
    def test_simulate_pytree_x(self, instantiate_base_regressor_subclass, pytree_x):
        """simulate runs without error and the simulated activity has the correct
        n_samples when X is an arbitrary pytree."""
        fixture = instantiate_base_regressor_subclass
        model = fixture.model
        model.fit(pytree_x, fixture.y)
        n_samples = jax.tree_util.tree_leaves(pytree_x)[0].shape[0]
        # simulate returns (counts, rates) for GLMs and (activity, rates, states)
        # for GLM-HMM; the first element is the simulated activity either way.
        activity, *_ = model.simulate(jax.random.key(123), pytree_x)
        assert activity.shape[0] == n_samples


def test_all_defaults_assigned():
    PARS_WITHOUT_DEFAULTS = {}
    for k, cls in MODEL_REGISTRY.items():
        PARS_WITHOUT_DEFAULTS[k] = {
            k: v
            for k, v in inspect.signature(cls.__init__).parameters.items()
            if v.default == inspect.Parameter.empty
        }

        PARS_WITHOUT_DEFAULTS[k].pop("self")
        PARS_WITHOUT_DEFAULTS[k].pop("kwargs", None)

    for k, pars_without_default in PARS_WITHOUT_DEFAULTS.items():
        if DEFAULTS[k].keys() != pars_without_default.keys():
            raise ValueError(
                f"The model {k} has the following required parameters:\n"
                f"{list(pars_without_default.keys())}\n"
                f"But the provided defaults are:\n{list(DEFAULTS[k].keys())}.\n"
                "Therefore, the following parameters do not have a default:\n"
                f"{set(pars_without_default.keys()).difference(DEFAULTS[k].keys())}\n"
                f"Please update the ``DEFAULTS`` dictionary for model {k}.\n"
            )


@pytest.mark.parametrize(
    "instantiate_base_regressor_subclass",
    INSTANTIATE_MODEL_ONLY,
    indirect=True,
    ids=_base_regressor_subclass_id,
)
def test_validate_lower_dimensional_data_X(instantiate_base_regressor_subclass):
    """Test behavior with lower-dimensional input data."""
    fixture = instantiate_base_regressor_subclass
    model = fixture.model
    X = jnp.array([1, 2, 3])
    y = jnp.array([0, 1, 1])
    if is_population_model(model):
        y = y[None]
    with pytest.raises(ValueError, match="X must be 2-dimensional"):
        model._validator.validate_inputs(X, y)


@pytest.mark.parametrize(
    "instantiate_base_regressor_subclass",
    INSTANTIATE_MODEL_ONLY,
    indirect=True,
    ids=_base_regressor_subclass_id,
)
def test_preprocess_fit_higher_dimensional_data_y(instantiate_base_regressor_subclass):
    """Test behavior with higher-dimensional input data."""
    fixture = instantiate_base_regressor_subclass
    model = fixture.model
    X = jnp.array([[1, 2], [3, 4]])  # Valid 2D X
    y = jnp.array([[[1.0, 1.0, 1.0]]])  # Invalid 3D y
    if is_population_model(model):
        err_msg = "y must be 2-dimensional"
    else:
        err_msg = "y must be 1-dimensional"
    with pytest.raises(ValueError, match=err_msg):
        model._validator.validate_inputs(X, y)


@pytest.mark.parametrize(
    "instantiate_base_regressor_subclass",
    INSTANTIATE_MODEL_ONLY,
    indirect=True,
    ids=_base_regressor_subclass_id,
)
def test_validate_higher_dimensional_data_X(instantiate_base_regressor_subclass):
    """Test behavior with higher-dimensional input data."""
    fixture = instantiate_base_regressor_subclass
    model = fixture.model
    X = jnp.array([[[[1, 2], [3, 4]]]])
    y = jnp.array([1, 1])
    if is_population_model(model):
        y = y[None]
    with pytest.raises(ValueError, match="X must be 2-dimensional"):
        model._validator.validate_inputs(X, y)


@pytest.mark.parametrize(
    "solver_name, expected_class",
    [
        ("GradientDescent[optimistix]", OptimistixNAG),
        ("GradientDescent[optax+optimistix]", OptimistixOptaxGradientDescent),
    ],
)
def test_instantiate_solver_backend_selection(solver_name, expected_class):
    """Specifying a non-default backend via the full name should instantiate the correct solver class."""
    mock = MockRegressor()
    mock.solver_name = solver_name
    solver = mock._instantiate_solver(
        lambda params, X, y: jnp.sum(params), init_params=None
    )
    assert isinstance(solver, expected_class)


@pytest.mark.parametrize(
    "instantiate_base_regressor_subclass",
    INSTANTIATE_MODEL_ONLY,
    indirect=True,
    ids=_base_regressor_subclass_id,
)
class TestModelCommons:
    """
    Unit tests for methods common to all BaseRegressor subclasses.
    """

    #######################
    # Test model.__init__
    #######################
    @pytest.mark.parametrize(
        "solver_name, expectation",
        [
            # test solver at initialization, where test_regularizers.py tests solvers with set_params
            (None, does_not_raise()),
            ("BFGS", does_not_raise()),
            ("ProximalGradient", does_not_raise()),
            ("LBFGS", does_not_raise()),
            ("NonlinearCG", does_not_raise()),
            ("SVRG", does_not_raise()),
            ("ProxSVRG", does_not_raise()),
            (1, pytest.raises(TypeError, match="solver_name must be a string")),
        ],
    )
    def test_init_solver_type(
        self, solver_name, expectation, instantiate_base_regressor_subclass
    ):
        """
        Test that an error is raised if a non-compatible solver is passed.
        """
        fixture = instantiate_base_regressor_subclass
        model = fixture.model.__class__
        pars = DEFAULTS[model.__name__].copy()
        pars.update(dict(solver_name=solver_name))
        with expectation:
            model(**pars)

    @pytest.mark.parametrize(
        "regularizer, expectation",
        [
            # regularizer with class objects are tested in test_regularizers.py
            # so here we only test the string input names and None type
            (None, does_not_raise()),
            ("UnRegularized", does_not_raise()),
            ("Ridge", does_not_raise()),
            ("Lasso", does_not_raise()),
            ("ElasticNet", does_not_raise()),
            ("GroupLasso", does_not_raise()),
            (
                nmo.regularizer.Ridge,
                pytest.raises(
                    TypeError, match="The regularizer should be either a string from "
                ),
            ),
        ],
    )
    def test_init_regularizer_type(
        self, regularizer, expectation, instantiate_base_regressor_subclass
    ):
        """
        Test initialization with different regularizer types.
        Test that an error is raised if a non-compatible regularizer is passed.
        """
        fixture = instantiate_base_regressor_subclass
        model_cls = fixture.model.__class__
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=UserWarning,
                message="Unused parameter `regularizer_strength`.*",
            )
            with expectation:
                model_cls(
                    **DEFAULTS[model_cls.__name__],
                    regularizer=regularizer,
                    regularizer_strength=1,
                )

    def test_mismatched_solver_regularizer_raises(
        self, instantiate_base_regressor_subclass
    ):
        """Lasso regularizer with LBFGS solver raises ValueError at init."""
        fixture = instantiate_base_regressor_subclass
        model_cls = fixture.model.__class__
        with pytest.raises(ValueError):
            model_cls(
                **DEFAULTS[model_cls.__name__],
                regularizer="Lasso",
                solver_name="LBFGS",
                regularizer_strength=1.0,
            )

    def test_get_params(self, instantiate_base_regressor_subclass):
        """
        Test that get_params() contains expected values.
        """
        fixture = instantiate_base_regressor_subclass
        model_cls = fixture.model.__class__

        expected_keys = HARD_CODED_GET_PARAMS_KEYS[model_cls.__name__]
        model = model_cls(**DEFAULTS[model_cls.__name__])
        expected_values = {
            par_name: getattr(model, par_name) for par_name in expected_keys
        }
        actual_values = model.get_params()
        assert set(model.get_params().keys()) == expected_keys
        assert all(np.all(actual_values[k] == v) for k, v in expected_values.items())

        # passing params
        model = model_cls(
            **DEFAULTS[model_cls.__name__],
            solver_name="LBFGS",
            regularizer="UnRegularized",
        )
        expected_values = {
            par_name: getattr(model, par_name) for par_name in expected_keys
        }
        actual_values = model.get_params()
        assert set(model.get_params().keys()) == expected_keys
        assert all(np.all(actual_values[k] == v) for k, v in expected_values.items())

        # changing regularizer
        model.set_params(
            **DEFAULTS[model_cls.__name__],
            regularizer="Ridge",
            regularizer_strength=1.0,
        )
        expected_values = {
            par_name: getattr(model, par_name) for par_name in expected_keys
        }
        actual_values = model.get_params()
        assert set(model.get_params().keys()) == expected_keys
        assert all(np.all(actual_values[k] == v) for k, v in expected_values.items())

        # changing solver
        model.solver_name = "ProximalGradient"
        expected_values = {
            par_name: getattr(model, par_name) for par_name in expected_keys
        }
        actual_values = model.get_params()
        assert set(model.get_params().keys()) == expected_keys
        assert all(np.all(actual_values[k] == v) for k, v in expected_values.items())

    @pytest.mark.solver_related
    def test_initialize_optimizer_mask_grouplasso(
        self, instantiate_base_regressor_subclass
    ):
        """Test that the group lasso initialize_optimizer_and_state goes through"""
        fixture = instantiate_base_regressor_subclass
        X, model, params = fixture.X, fixture.model, fixture.params
        # TODO: remove in next PR when GLM is compatible with categorical
        if isinstance(
            model.observation_model, nmo.observation_models.CategoricalObservations
        ):
            pytest.skip("GLM not compatible with CategoricalObservations yet")

        y = np.ones(DEFAULT_OBS_SHAPE[model.__class__.__name__])
        y = _add_zeros(y)
        n_groups = 2
        n_features = X.shape[1]
        model_name = model.__class__.__name__

        # Build mask at the level the GLM solver / regularizer operates on.
        # For flat models this is the full model_params; for nested models (GLMHMM)
        # the solver only sees the GLM sub-params. SOLVER_PARAMS_REGISTRY encodes
        # that difference so no model-specific branching is needed here.
        to_model_params = fixture.model._validator.to_model_params
        full_params = to_model_params(_valid_init_params(fixture))
        sp = _solver_params(full_params, model_name)
        struct = jax.tree_util.tree_structure(sp)
        mask = jax.tree_util.tree_unflatten(struct, [None] * struct.num_leaves)
        for where in sp.regularizable_subtrees():
            leaf = jnp.asarray(where(sp))
            mask_arr = (
                jnp.ones((n_groups, *leaf.shape), dtype=jnp.float32)
                .at[0, : n_features // 2]
                .set(0)
                .at[1, n_features // 2 :]
                .set(0)
            )
            mask = eqx.tree_at(where, mask, mask_arr, is_leaf=lambda m: m is None)

        model.set_params(
            regularizer=nmo.regularizer.GroupLasso(mask=mask),
            solver_name="ProximalGradient",
            regularizer_strength=1.0,
        )
        params = model.initialize_params(X, y)
        init_state = model.initialize_optimizer_and_state(params, X, y)
        # optimistix solvers do not have a velocity attr
        assert getattr(
            init_state, "velocity", model._validator.to_model_params(params)
        ) == model._validator.to_model_params(params)

    @pytest.mark.parametrize(
        "fill_val, expectation",
        [
            (0, does_not_raise()),
            (
                jnp.inf,
                pytest.raises(
                    ValueError, match="At least a NaN or an Inf at all sample points"
                ),
            ),
            (
                jnp.nan,
                pytest.raises(
                    ValueError, match="At least a NaN or an Inf at all sample points"
                ),
            ),
        ],
    )
    @pytest.mark.solver_related
    def test_initialize_optimizer_all_invalid_X(
        self, fill_val, expectation, instantiate_base_regressor_subclass
    ):
        fixture = instantiate_base_regressor_subclass
        X, model = fixture.X, fixture.model
        # TODO: remove in next PR when GLM is compatible with categorical
        if isinstance(
            model.observation_model, nmo.observation_models.CategoricalObservations
        ):
            pytest.skip("GLM not compatible with CategoricalObservations yet")

        y = np.ones(DEFAULT_OBS_SHAPE[model.__class__.__name__])
        y = _add_zeros(y)
        X.fill(fill_val)
        with expectation:
            params = model.initialize_params(X, y)
            init_state = model.initialize_optimizer_and_state(params, X, y)
            # optimistix solvers do not have a velocity attr
            assert getattr(
                init_state, "velocity", model._validator.to_model_params(params)
            ) == model._validator.to_model_params(params)

    @pytest.mark.parametrize("reg", ["Ridge", "Lasso", "GroupLasso", "ElasticNet"])
    def test_reg_strength_reset(self, reg, instantiate_base_regressor_subclass):
        fixture = instantiate_base_regressor_subclass
        model_cls = fixture.model.__class__
        model = model_cls(
            **DEFAULTS[model_cls.__name__], regularizer=reg, regularizer_strength=1.0
        )
        model.regularizer = "UnRegularized"
        assert model.regularizer_strength is None

    @pytest.mark.parametrize(
        "params, warns",
        [
            # set regularizer
            (
                {"regularizer": "Ridge"},
                does_not_raise(),
            ),
            (
                {"regularizer": "Lasso"},
                does_not_raise(),
            ),
            (
                {"regularizer": "GroupLasso"},
                does_not_raise(),
            ),
            (
                {"regularizer": "ElasticNet"},
                does_not_raise(),
            ),
            ({"regularizer": "UnRegularized"}, does_not_raise()),
            # set both None or number
            (
                {"regularizer": "Ridge", "regularizer_strength": None},
                does_not_raise(),
            ),
            ({"regularizer": "Ridge", "regularizer_strength": 1.0}, does_not_raise()),
            (
                {"regularizer": "Lasso", "regularizer_strength": None},
                does_not_raise(),
            ),
            ({"regularizer": "Lasso", "regularizer_strength": 1.0}, does_not_raise()),
            (
                {"regularizer": "GroupLasso", "regularizer_strength": None},
                does_not_raise(),
            ),
            (
                {"regularizer": "GroupLasso", "regularizer_strength": 1.0},
                does_not_raise(),
            ),
            (
                {"regularizer": "ElasticNet", "regularizer_strength": None},
                does_not_raise(),
            ),
            (
                {"regularizer": "ElasticNet", "regularizer_strength": 1.0},
                does_not_raise(),
            ),
            (
                {"regularizer": "ElasticNet", "regularizer_strength": (1.0, 0.5)},
                does_not_raise(),
            ),
            (
                {"regularizer": "UnRegularized", "regularizer_strength": None},
                does_not_raise(),
            ),
            (
                {"regularizer": "UnRegularized", "regularizer_strength": 1.0},
                does_not_raise(),
            ),
            # set regularizer str only
            (
                {"regularizer_strength": 1.0},
                does_not_raise(),
            ),
            ({"regularizer_strength": None}, does_not_raise()),
        ],
    )
    def test_reg_set_params(self, params, warns, instantiate_base_regressor_subclass):
        fixture = instantiate_base_regressor_subclass
        model_cls = fixture.model.__class__
        model = model_cls(**DEFAULTS[model_cls.__name__])
        with warns:
            model.set_params(**params)

    @pytest.mark.parametrize(
        "params, warns",
        [
            # set regularizer str only
            ({"regularizer_strength": 1.0}, does_not_raise()),
            (
                {"regularizer_strength": None},
                does_not_raise(),
            ),
        ],
    )
    @pytest.mark.parametrize("reg", ["Ridge", "Lasso", "GroupLasso"])
    def test_reg_set_params_reg_str_only(
        self, params, warns, reg, instantiate_base_regressor_subclass
    ):
        fixture = instantiate_base_regressor_subclass
        model_cls = fixture.model.__class__
        model = model_cls(
            **DEFAULTS[model_cls.__name__], regularizer=reg, regularizer_strength=1
        )
        with warns:
            model.set_params(**params)

    @pytest.mark.parametrize(
        "params, warns",
        [
            # set regularizer str only
            (
                {"regularizer_strength": 1.0},
                does_not_raise(),
            ),
            (
                {"regularizer_strength": None},
                does_not_raise(),
            ),
        ],
    )
    @pytest.mark.parametrize("reg", ["ElasticNet"])
    def test_reg_set_params_reg_str_only_elasticnet(
        self, params, warns, reg, instantiate_base_regressor_subclass
    ):
        fixture = instantiate_base_regressor_subclass
        model_cls = fixture.model.__class__
        model = model_cls(
            **DEFAULTS[model_cls.__name__], regularizer=reg, regularizer_strength=11
        )
        model.set_params(**params)
        assert model.regularizer_strength == (1.0, 0.5)

    ##########################################
    # Test model.initialize_optimizer_and_state #
    ##########################################
    @pytest.mark.solver_related
    def test_initialize_optimizer_set_solver_callable(
        self, instantiate_base_regressor_subclass
    ):
        fixture = instantiate_base_regressor_subclass
        X, model = fixture.X, fixture.model

        # TODO: remove in next PR when GLM is compatible with categorical
        if isinstance(
            model.observation_model, nmo.observation_models.CategoricalObservations
        ):
            pytest.skip("GLM not compatible with CategoricalObservations yet")

        y = np.ones(DEFAULT_OBS_SHAPE[model.__class__.__name__])
        y = _add_zeros(y)

        assert model.optimizer_init_state is None
        assert model.optimizer_update is None
        assert model.optimizer_run is None
        init_params = model.initialize_params(X, y)
        model.initialize_optimizer_and_state(init_params, X, y)
        assert callable(model.optimizer_init_state)
        assert callable(model.optimizer_update)
        assert callable(model.optimizer_run)


@pytest.mark.parametrize(
    "instantiate_base_regressor_subclass",
    INSTANTIATE_MODEL_ONLY_LINK,
    indirect=True,
    ids=_base_regressor_subclass_id,
)
class TestLinkFunctionModels:
    def test_non_differentiable_inverse_link(self, instantiate_base_regressor_subclass):
        fixture = instantiate_base_regressor_subclass
        model = fixture.model

        # define a jax non-diff function
        non_diff = lambda y: jnp.asarray(njit(lambda x: x)(np.atleast_1d(y)))

        with pytest.raises(
            ValueError,
            match="The `inverse_link_function` function cannot be differentiated",
        ):
            model.inverse_link_function = non_diff
        with pytest.raises(
            ValueError,
            match="The `inverse_link_function` function cannot be differentiated",
        ):
            model.__class__(
                **DEFAULTS[model.__class__.__name__], inverse_link_function=non_diff
            )

    @pytest.mark.parametrize(
        "link_function",
        [
            jnp.exp,
            lambda x: jnp.exp(x) if isinstance(x, jnp.ndarray) else "not a number",
        ],
    )
    def test_initialization_link_returns_scalar(
        self,
        link_function,
        instantiate_base_regressor_subclass,
    ):
        """Check that the observation model initializes when a callable is passed."""
        raise_exception = not isinstance(link_function(1.0), (jnp.ndarray, float))
        fixture = instantiate_base_regressor_subclass
        model = fixture.model

        if raise_exception:
            with pytest.raises(
                ValueError,
                match="The `inverse_link_function` must handle scalar inputs correctly",
            ):
                model.set_params(
                    **DEFAULTS[model.__class__.__name__],
                    inverse_link_function=link_function,
                )
        else:
            model.set_params(
                **DEFAULTS[model.__class__.__name__],
                inverse_link_function=link_function,
            )

    @pytest.mark.parametrize(
        "link_function",
        [jnp.exp, np.exp, lambda x: 1 / x, sm.families.links.Log()],
    )
    def test_initialization_link_is_jax(
        self,
        link_function,
        instantiate_base_regressor_subclass,
    ):
        """Check that the observation model initializes when a callable is passed."""
        fixture = instantiate_base_regressor_subclass
        model = fixture.model

        raise_exception = isinstance(link_function, np.ufunc) | isinstance(
            link_function, sm.families.links.Link
        )
        if raise_exception:
            with pytest.raises(
                ValueError,
                match="The `inverse_link_function` must return a jax.numpy.ndarray",
            ):
                model.__class__(
                    **DEFAULTS[model.__class__.__name__],
                    inverse_link_function=link_function,
                )
        else:
            model.__class__(
                **DEFAULTS[model.__class__.__name__],
                inverse_link_function=link_function,
            )

    @pytest.mark.parametrize(
        "link_function, expectation",
        [
            (jax.scipy.special.expit, does_not_raise()),
            (
                sp.special.expit,
                pytest.raises(
                    ValueError,
                    match="The `inverse_link_function` must return a jax.numpy.ndarray!",
                ),
            ),
            (jax.scipy.stats.norm.cdf, does_not_raise()),
            (
                sts.norm.cdf,
                pytest.raises(
                    ValueError,
                    match="The `inverse_link_function` must return a jax.numpy.ndarray!",
                ),
            ),
            (
                np.exp,
                pytest.raises(
                    ValueError,
                    match="The `inverse_link_function` must return a jax.numpy.ndarray!",
                ),
            ),
            (lambda x: x, does_not_raise()),
            (
                sm.families.links.Log(),
                pytest.raises(
                    ValueError,
                    match="The `inverse_link_function` must return a jax.numpy.ndarray!",
                ),
            ),
        ],
    )
    def test_initialization_link_is_jax_set_params(
        self, link_function, instantiate_base_regressor_subclass, expectation
    ):
        fixture = instantiate_base_regressor_subclass
        model_cls = fixture.model.__class__

        with expectation:
            model_cls(**DEFAULTS[model_cls.__name__]).set_params(
                inverse_link_function=link_function
            )

    @pytest.mark.parametrize("link_function", [jnp.exp, jax.nn.softplus, 1])
    def test_initialization_link_is_callable(
        self, link_function, instantiate_base_regressor_subclass
    ):
        """Check that the observation model initializes when a callable is passed."""
        fixture = instantiate_base_regressor_subclass
        model_cls = fixture.model.__class__
        raise_exception = not callable(link_function)
        if raise_exception:
            with pytest.raises(
                TypeError,
                match="The `inverse_link_function` function must be a Callable",
            ):
                model_cls(
                    **DEFAULTS[model_cls.__name__], inverse_link_function=link_function
                )
        else:
            model_cls(
                **DEFAULTS[model_cls.__name__], inverse_link_function=link_function
            )

    @pytest.mark.parametrize("link_function", [jnp.exp, jax.nn.softplus, 1])
    def test_initialization_link_is_callable_set_params(
        self, link_function, instantiate_base_regressor_subclass
    ):
        """Check that the observation model initializes when a callable is passed."""
        fixture = instantiate_base_regressor_subclass
        model_cls = fixture.model.__class__
        raise_exception = not callable(link_function)
        if raise_exception:
            with pytest.raises(
                TypeError,
                match="The `inverse_link_function` function must be a Callable",
            ):
                model_cls(**DEFAULTS[model_cls.__name__]).set_params(
                    inverse_link_function=link_function
                )
        else:
            model_cls(**DEFAULTS[model_cls.__name__]).set_params(
                inverse_link_function=link_function
            )

    @pytest.mark.parametrize(
        "link_func_string, expectation",
        [
            *((link_name, does_not_raise()) for link_name in LINK_NAME_TO_FUNC),
            (
                "nemos.utils.invalid_link",
                pytest.raises(ValueError, match="Unknown link function"),
            ),
            (
                "jax.numpy.invalid_link",
                pytest.raises(ValueError, match="Unknown link function"),
            ),
            ("invalid", pytest.raises(ValueError, match="Unknown link function")),
        ],
    )
    def test_link_func_from_string(
        self, link_func_string, expectation, instantiate_base_regressor_subclass
    ):
        fixture = instantiate_base_regressor_subclass
        model_cls = fixture.model.__class__
        with expectation:
            model_cls(
                **DEFAULTS[model_cls.__name__], inverse_link_function=link_func_string
            )


# private attribute -> public property whose setter is its only allowed writer
PRIVATE_ATTR_SETTERS = {
    "_observation_model": "observation_model",
    "_inverse_link_function": "inverse_link_function",
}
# this only works if all modules are imported
# as done above via importlib.
# the loop filters for nemos classes in every
# module, then checks that the class has a property
# that is settable with the name being one of the values
# of the dict above.
# sorting is necessary for xdist parallelization
NEMOS_CLASSES_WITH_SETTERS = sorted(
    {
        obj
        for _modname in sys.modules.copy()
        if _modname.startswith("nemos.")
        for obj in vars(sys.modules[_modname]).values()
        if inspect.isclass(obj)
        and obj.__module__.startswith("nemos.")
        and any(
            isinstance(getattr(obj, name, None), property)
            for name in PRIVATE_ATTR_SETTERS.values()
        )
    },
    key=lambda c: c.__qualname__,
)


@pytest.mark.metatest
@pytest.mark.parametrize("private_attr, public_name", PRIVATE_ATTR_SETTERS.items())
@pytest.mark.parametrize(
    "model_cls", NEMOS_CLASSES_WITH_SETTERS, ids=lambda c: c.__qualname__
)
def test_private_attr_written_only_by_its_setter(model_cls, private_attr, public_name):
    """The private attribute is written only inside the setter of its public property."""
    outside = [
        f"{c.__name__}.{f.name}"
        for c, f, _ in attribute_writes(model_cls, private_attr)
        if f"{public_name}.setter" not in [ast.unparse(d) for d in f.decorator_list]
    ]
    assert not outside, (
        f"{private_attr} is written outside the ``{public_name}`` setter in {outside}. "
        f"Assign ``self.{public_name}`` instead, so the fit state and solver are invalidated."
    )


# (class, method) -> why its computed-name setattr/delattr cannot write a PRIVATE_ATTR_SETTERS key
COMPUTED_NAME_WRITES_ALLOWED = {
    (
        "Base",
        "set_params",
    ): "sets public parameter names, which go through the property setters",
    (
        "BaseRegressor",
        "_invalidate_fit_state",
    ): "sets fit-state keys, which end with an underscore",
    ("GLM", "_set_model_params"): "sets extra-parameter keys plus an underscore",
    (
        "GLM",
        "observation_model",
    ): "sets and deletes extra-parameter keys plus an underscore",
    ("GLMHMM", "__init__"): "sets extra-parameter keys plus an underscore",
    ("GLMHMM", "_set_model_params"): "sets extra-parameter keys plus an underscore",
    (
        "GLMHMM",
        "observation_model",
    ): "sets and deletes extra-parameter keys plus an underscore",
}


@pytest.mark.metatest
def test_computed_name_writes_are_allowlisted():
    """Every setattr/delattr with a computed attribute name is reviewed in COMPUTED_NAME_WRITES_ALLOWED."""
    found = {
        (c.__name__, f.name)
        for model_cls in NEMOS_CLASSES_WITH_SETTERS
        for c, f, _ in computed_name_writes(model_cls)
    }
    assert found == COMPUTED_NAME_WRITES_ALLOWED.keys(), (
        f"Not reviewed: {sorted(found - COMPUTED_NAME_WRITES_ALLOWED.keys())}. "
        f"No longer present: {sorted(COMPUTED_NAME_WRITES_ALLOWED.keys() - found)}. "
        f"Check that a new site cannot write any of {list(PRIVATE_ATTR_SETTERS)}, "
        "then add it to COMPUTED_NAME_WRITES_ALLOWED with the reason."
    )


def _allowed_observation_models(model_cls):
    """Observation models accepted by ``model_cls``."""
    invalid = getattr(model_cls, "_invalid_observation_types", ())
    return [
        o
        for o in AVAILABLE_OBSERVATION_MODELS
        if not isinstance(instantiate_observation_model(o), invalid)
    ]


def _fake_fitted_model(model_name, **kwargs):
    """Model with every fit-state attribute and the solver set to a non-None placeholder."""
    model = MODEL_WITH_LINK_FUNCTION_REGISTRY[model_name](
        **DEFAULTS[model_name], **kwargs
    )
    for key in model._get_fit_state():
        setattr(model, key, 1.0)
    model._solver = "solver"
    return model


OBS_MODEL_SWITCH_ROUTES = {
    "string": lambda model, o: setattr(model, "observation_model", o),
    "instance": lambda model, o: setattr(
        model, "observation_model", instantiate_observation_model(o)
    ),
    "set_params": lambda model, o: model.set_params(observation_model=o),
}
MODELS_WITH_OBS_MODEL_PARAM = [
    name
    for name in MODEL_REGISTRY
    if "observation_model" in HARD_CODED_GET_PARAMS_KEYS[name]
]


class TestFitStateResetOnSwitch:
    @pytest.mark.parametrize("route", OBS_MODEL_SWITCH_ROUTES)
    @pytest.mark.parametrize(
        "model_name, old_obs, new_obs",
        [
            (name, old, new)
            for name in MODELS_WITH_OBS_MODEL_PARAM
            for old, new in itertools.permutations(
                _allowed_observation_models(MODEL_REGISTRY[name]), 2
            )
        ],
    )
    def test_observation_model_switch_resets_fit_state(
        self, model_name, old_obs, new_obs, route
    ):
        """Switching observation model resets the fit state to that of a new model and invalidates the solver."""
        model = _fake_fitted_model(model_name, observation_model=old_obs)
        OBS_MODEL_SWITCH_ROUTES[route](model, new_obs)
        expected = MODEL_REGISTRY[model_name](
            **DEFAULTS[model_name], observation_model=new_obs
        )._get_fit_state()
        assert model._get_fit_state() == expected
        assert model._solver is None

    @pytest.mark.parametrize(
        "model_name, obs",
        [
            (name, o)
            for name in MODELS_WITH_OBS_MODEL_PARAM
            for o in _allowed_observation_models(MODEL_REGISTRY[name])
        ],
    )
    def test_same_observation_model_type_keeps_fit_state(self, model_name, obs):
        """Setting a new instance of the same observation model type keeps the fit state and the solver."""
        model = _fake_fitted_model(model_name, observation_model=obs)
        state = model._get_fit_state()
        model.observation_model = instantiate_observation_model(obs)
        assert model._get_fit_state() == state
        assert model._solver == "solver"

    @pytest.mark.parametrize("model_name", MODEL_WITH_LINK_FUNCTION_REGISTRY)
    def test_link_switch_resets_fit_state(self, model_name):
        """Switching the inverse link resets the fit state to that of a new model and invalidates the solver."""
        model = _fake_fitted_model(model_name)
        model.inverse_link_function = "softplus"
        expected = MODEL_WITH_LINK_FUNCTION_REGISTRY[model_name](
            **DEFAULTS[model_name]
        )._get_fit_state()
        assert model._get_fit_state() == expected
        assert model._solver is None

    @pytest.mark.parametrize(
        "init_link, get_new_link",
        [
            (None, lambda model: None),
            (None, lambda model: model.inverse_link_function),
            ("softplus", lambda model: "softplus"),
        ],
        ids=["default-None", "default-current", "softplus-softplus"],
    )
    @pytest.mark.parametrize("model_name", MODEL_WITH_LINK_FUNCTION_REGISTRY)
    def test_same_link_keeps_fit_state(self, model_name, init_link, get_new_link):
        """Setting a link that resolves to the current one keeps the fit state and the solver."""
        model = _fake_fitted_model(model_name, inverse_link_function=init_link)
        state = model._get_fit_state()
        model.inverse_link_function = get_new_link(model)
        assert model._get_fit_state() == state
        assert model._solver == "solver"


def _one_observation_model_per_extra_params(model_name):
    """One observation model accepted by ``model_name`` for each distinct set of extra parameters."""
    model_cls = MODEL_WITH_LINK_FUNCTION_REGISTRY[model_name]
    candidates = (
        _allowed_observation_models(model_cls)
        if "observation_model" in inspect.signature(model_cls).parameters
        else OBSERVATION_PER_MODEL[model_name]
    )
    per_extra_params = {}
    for o in candidates:
        extra = "_".join(sorted(instantiate_observation_model(o).extra_params))
        per_extra_params.setdefault(extra, o)
    return list(per_extra_params.values())


class TestFitStateNames:
    @pytest.fixture(autouse=True)
    def _patch_optimizer(
        self,
        patch_optimizer_run,
        patch_optimizer_update,
        instantiate_base_regressor_subclass,
    ):
        model_cls = instantiate_base_regressor_subclass.model.__class__
        patch_optimizer_run(model_cls)
        patch_optimizer_update(model_cls)

    @pytest.mark.parametrize(
        "instantiate_base_regressor_subclass, method_name",
        [
            ({"model": name, "obs_model": o, "simulate": True}, method_name)
            for name, model_cls in MODEL_WITH_LINK_FUNCTION_REGISTRY.items()
            for o in _one_observation_model_per_extra_params(name)
            for method_name in public_fit_state_writers(model_cls)
        ],
        indirect=["instantiate_base_regressor_subclass"],
        ids=lambda p: _base_regressor_subclass_id(p) if isinstance(p, dict) else p,
    )
    def test_fit_state_names_match_init(
        self, instantiate_base_regressor_subclass, method_name
    ):
        """A public method that sets the fit state leaves the fit-state names of a new model."""
        fixture = instantiate_base_regressor_subclass
        X, y = fixture.X, fixture.y
        # a clone is at its init state; the fixture model may carry fit attributes
        model = clone(fixture.model)
        if method_name == "stochastic_fit":
            # stochastic optimization needs a fixed step, no linesearch and no acceleration
            model.set_params(
                solver_name="GradientDescent",
                solver_kwargs={"stepsize": 0.001, "acceleration": False},
            )
        init_names = set(model._get_fit_state())
        params = model.initialize_params(X, y)
        inputs = {
            "X": X,
            "y": y,
            "params": params,
            "opt_state": model.initialize_optimizer_and_state(params, X, y),
            "data": ArrayDataLoader(X, y, batch_size=100),
        }
        method = getattr(model, method_name)
        required = [
            k
            for k, p in inspect.signature(method).parameters.items()
            if p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        ]
        missing = set(required) - inputs.keys()
        assert not missing, f"Add an input for {sorted(missing)} of ``{method_name}``."
        method(**{k: inputs[k] for k in required})
        assert set(model._get_fit_state()) == init_names


@pytest.mark.parametrize(
    "instantiate_base_regressor_subclass",
    [
        {"model": m, "obs_model": "Poisson", "simulate": False}
        for m in MODEL_REGISTRY.keys()
    ],
    indirect=True,
    ids=_base_regressor_subclass_id,
)
class TestObservationModel:
    @pytest.mark.parametrize(
        "observation, expectation",
        [
            (nmo.observation_models.PoissonObservations(), does_not_raise()),
            (nmo.observation_models.GammaObservations(), does_not_raise()),
            (nmo.observation_models.BernoulliObservations(), does_not_raise()),
            (nmo.observation_models.NegativeBinomialObservations(), does_not_raise()),
            (
                nmo.regularizer.Regularizer,
                pytest.raises(
                    ValueError,
                    match="Invalid observation model",
                ),
            ),
            (
                1,
                pytest.raises(
                    ValueError,
                    match="Invalid observation model: 1",
                ),
            ),
        ],
    )
    def test_init_observation_type(
        self, observation, expectation, instantiate_base_regressor_subclass
    ):
        """
        Test initialization with different observation models. Check if an appropriate exception is raised
        when the observation model does not have the required attributes.
        """
        fixture = instantiate_base_regressor_subclass
        model_cls = fixture.model.__class__
        if "observation_model" not in HARD_CODED_GET_PARAMS_KEYS[model_cls.__name__]:
            pytest.skip(f"model {model_cls.__name__} don't require obervation model.")
        with expectation:
            model_cls(**DEFAULTS[model_cls.__name__], observation_model=observation)


@pytest.mark.parametrize(
    "instantiate_base_regressor_subclass",
    INSTANTIATE_MODEL_ONLY,
    indirect=True,
    ids=_base_regressor_subclass_id,
)
def test_simulate_requires_fit(instantiate_base_regressor_subclass):
    """simulate() raises before fit is called.

    The exact exception is subclass-specific:
      * GLM / PopulationGLM / GLMHMM raise ValueError ``not fitted``;
      * ClassifierGLM raises RuntimeError ``Classes are not set`` (label encoder
        is populated inside fit()).
    """
    fixture = instantiate_base_regressor_subclass
    model_cls = fixture.model.__class__
    fresh_model = model_cls(**DEFAULTS[model_cls.__name__])
    if not hasattr(fresh_model, "simulate"):
        pytest.skip(f"{model_cls.__name__} does not implement simulate")
    with pytest.raises(
        (ValueError, RuntimeError), match="not fitted|Classes are not set"
    ):
        fresh_model.simulate(jax.random.key(0), fixture.X)


@pytest.mark.parametrize(
    "instantiate_base_regressor_subclass",
    [
        {"model": m, "obs_model": "Poisson", "simulate": True}
        for m in MODEL_REGISTRY.keys()
    ],
    indirect=True,
    ids=_base_regressor_subclass_id,
)
class TestModelSimulation:
    @pytest.fixture(autouse=True)
    def _patch_optimizer(
        self, patch_optimizer_run, instantiate_base_regressor_subclass
    ):
        patch_optimizer_run(instantiate_base_regressor_subclass.model.__class__)

    @pytest.mark.parametrize(
        "n_params",
        list(range(max(MAX_PARAM_LENGTH.values()) + 2)),
    )
    @pytest.mark.solver_related
    def test_fit_param_length(
        self, n_params, instantiate_base_regressor_subclass, initial_param_length
    ):
        """
        Test the `fit` method with different numbers of initial parameters.
        Check for correct number of parameters.
        """
        fixture = instantiate_base_regressor_subclass
        X, y, model = fixture.X, fixture.y, fixture.model
        full_params = _valid_init_params(fixture)
        if n_params < initial_param_length:
            init_params = {
                k: v for i, (k, v) in enumerate(full_params.items()) if i < n_params
            }
            expectation = pytest.raises(
                ValueError,
                match="parameter dictionary is incomplete",
            )

        else:
            delta_params = n_params - initial_param_length
            init_params = full_params.copy()
            first_param = next(iter(full_params.values()))
            init_params.update(
                {f"invalid_{i}": first_param for i in range(delta_params)}
            )
            expectation = (
                pytest.raises(
                    ValueError,
                    match="Invalid parameter",
                )
                if delta_params > 0
                else does_not_raise()
            )

        with expectation:
            model.fit(X, y, init_params=init_params)

    @pytest.mark.parametrize(
        "delta_dim, expectation",
        [
            (-1, pytest.raises(ValueError, match="X must be 2-dimensional\\.")),
            (0, does_not_raise()),
            (1, pytest.raises(ValueError, match="X must be 2-dimensional\\.")),
        ],
    )
    @pytest.mark.solver_related
    def test_fit_x_dimensionality(
        self, delta_dim, expectation, instantiate_base_regressor_subclass
    ):
        """
        Test the `fit` method with X input data of different dimensionalities. Ensure correct dimensionality for X.
        """
        fixture = instantiate_base_regressor_subclass
        X, y, model = fixture.X, fixture.y, fixture.model
        if delta_dim == -1:
            X = np.zeros((X.shape[0],))
        elif delta_dim == 1:
            X = np.zeros((X.shape[0], 1, X.shape[1]))
        with expectation:
            model.fit(X, y, init_params=_valid_init_params(fixture))

    @pytest.mark.parametrize(
        "delta_dim, expectation",
        [
            (
                -1,
                pytest.raises(
                    ValueError,
                    match=r"y must be [12]-dimensional\.|Found only 1 unique class",
                ),
            ),
            (0, does_not_raise()),
            (1, pytest.raises(ValueError, match=r"y must be [12]-dimensional\.")),
        ],
    )
    @pytest.mark.solver_related
    def test_fit_y_dimensionality(
        self, delta_dim, expectation, instantiate_base_regressor_subclass
    ):
        """
        Test the `fit` method with y target data of different dimensionalities. Ensure correct dimensionality for y.
        """
        fixture = instantiate_base_regressor_subclass
        X, y, model = fixture.X, fixture.y, fixture.model
        if is_population_model(model):
            if delta_dim == -1:
                y = y[:, 0]
            elif delta_dim == 1:
                y = np.zeros((*y.shape, 1))
                for i in range(getattr(model, "n_classes", 0)):
                    y[i] = i
        else:
            if delta_dim == -1:
                y = np.zeros([])
            elif delta_dim == 1:
                y = np.zeros((y.shape[0], 1))
                for i in range(getattr(model, "n_classes", 0)):
                    y[i] = i
        with expectation:
            model.fit(X, y, init_params=_valid_init_params(fixture))

    @pytest.mark.parametrize(
        "delta_n_features, expectation",
        [
            (-1, pytest.raises(ValueError, match="Inconsistent number of features")),
            (0, does_not_raise()),
            (1, pytest.raises(ValueError, match="Inconsistent number of features")),
        ],
    )
    @pytest.mark.solver_related
    def test_fit_n_feature_consistency_x(
        self,
        delta_n_features,
        expectation,
        instantiate_base_regressor_subclass,
    ):
        """
        Test the `fit` method for inconsistencies between data features and model's expectations.
        Ensure the number of features in X aligns.
        """
        fixture = instantiate_base_regressor_subclass
        X, y, model = fixture.X, fixture.y, fixture.model
        if delta_n_features == 1:
            X = jnp.concatenate((X, jnp.zeros((X.shape[0], 1))), axis=1)
        elif delta_n_features == -1:
            X = X[..., :-1]
        with expectation:
            model.fit(X, y, init_params=_valid_init_params(fixture))

    @pytest.mark.parametrize(
        "delta_tp, expectation",
        [
            (
                -1,
                pytest.raises(
                    ValueError, match="X and y must have the same number of samples"
                ),
            ),
            (0, does_not_raise()),
            (
                1,
                pytest.raises(
                    ValueError, match="X and y must have the same number of samples"
                ),
            ),
        ],
    )
    @pytest.mark.solver_related
    def test_fit_time_points_x(
        self, delta_tp, expectation, instantiate_base_regressor_subclass
    ):
        """
        Test the `fit` method for inconsistencies in time-points in data X. Ensure the correct number of time-points.
        """
        fixture = instantiate_base_regressor_subclass
        X, y, model = fixture.X, fixture.y, fixture.model
        X = jnp.zeros((X.shape[0] + delta_tp,) + X.shape[1:])
        with expectation:
            model.fit(X, y, init_params=_valid_init_params(fixture))

    @pytest.mark.parametrize(
        "delta_tp, expectation",
        [
            (
                -1,
                pytest.raises(
                    ValueError, match="X and y must have the same number of samples"
                ),
            ),
            (0, does_not_raise()),
            (
                1,
                pytest.raises(
                    ValueError, match="X and y must have the same number of samples"
                ),
            ),
        ],
    )
    @pytest.mark.solver_related
    @pytest.mark.requires_x64
    def test_fit_time_points_y(
        self, delta_tp, expectation, instantiate_base_regressor_subclass
    ):
        """
        Test the `fit` method for inconsistencies in time-points in y. Ensure the correct number of time-points.
        """
        fixture = instantiate_base_regressor_subclass
        X, y, model = fixture.X, fixture.y, fixture.model
        n_samples = y.shape[0] + delta_tp
        y_samp = min(n_samples, y.shape[0])
        y = jnp.zeros((n_samples,) + y.shape[1:]).at[:y_samp].set(y[:y_samp])
        with expectation:
            model.fit(X, y, init_params=_valid_init_params(fixture))

    @pytest.mark.parametrize(
        "fill_val, expectation",
        [
            (0, does_not_raise()),
            (
                jnp.inf,
                pytest.raises(
                    ValueError, match="At least a NaN or an Inf at all sample points"
                ),
            ),
            (
                jnp.nan,
                pytest.raises(
                    ValueError, match="At least a NaN or an Inf at all sample points"
                ),
            ),
        ],
    )
    @pytest.mark.solver_related
    def test_fit_all_invalid_X(
        self, fill_val, expectation, instantiate_base_regressor_subclass
    ):
        fixture = instantiate_base_regressor_subclass
        X, y, model = fixture.X, fixture.y, fixture.model
        X.fill(fill_val)
        with expectation:
            model.fit(X, y)


@pytest.mark.parametrize(
    "instantiate_base_regressor_subclass",
    INSTANTIATE_MODEL_ONLY,
    indirect=True,
    ids=_base_regressor_subclass_id,
)
class TestModelValidator:
    @pytest.mark.parametrize(
        "n_params",
        list(range(max(MAX_PARAM_LENGTH.values()) + 2)),
    )
    @pytest.mark.solver_related
    def test_validate_param_length(
        self,
        n_params,
        instantiate_base_regressor_subclass,
        initial_param_length,
        validator,
    ):
        """
        Test the `_initialize_optimizer_and_state` method with different numbers of initial parameters.
        Check for correct number of parameters.
        """
        fixture = instantiate_base_regressor_subclass
        X, model = fixture.X, fixture.model

        # TODO: remove in next PR when GLM is compatible with categorical
        if isinstance(
            model.observation_model, nmo.observation_models.CategoricalObservations
        ):
            pytest.skip("GLM not compatible with CategoricalObservations yet")

        model_name = model.__class__.__name__
        y = np.zeros(DEFAULT_OBS_SHAPE[model_name])
        full_params = _valid_init_params(fixture)
        if n_params < initial_param_length:
            init_params = {
                k: v for i, (k, v) in enumerate(full_params.items()) if i < n_params
            }
            expectation = pytest.raises(
                ValueError,
                match="parameter dictionary is incomplete|The provided parameters include None",
            )

        else:
            delta_params = n_params - initial_param_length
            init_params = full_params.copy()
            first_param = next(iter(full_params.values()))
            init_params.update(
                {f"invalid_{i}": first_param for i in range(delta_params)}
            )
            expectation = (
                pytest.raises(
                    KeyError,
                    match="Parameters must have key",
                )
                if delta_params > 0
                else does_not_raise()
            )
        with expectation:
            params = validator.validate_and_cast_params(init_params)
            user_params = validator.from_model_params(params)
            # check that params are set
            init_state = model.initialize_optimizer_and_state(user_params, X, y)
            # optimistix solvers do not have a velocity attr
            assert getattr(init_state, "velocity", params) == params

    @pytest.mark.parametrize(
        "delta_dim, expectation",
        [
            (-1, pytest.raises(ValueError, match="X must be 2-dimensional\\.")),
            (0, does_not_raise()),
            (1, pytest.raises(ValueError, match="X must be 2-dimensional\\.")),
        ],
    )
    @pytest.mark.solver_related
    def test_validate_x_dimensionality(
        self, delta_dim, expectation, instantiate_base_regressor_subclass, validator
    ):
        """
        Test the `validate_inputs` method with X input data of different dimensionalities.

        Ensure correct dimensionality for X.
        """
        fixture = instantiate_base_regressor_subclass
        X, model = fixture.X, fixture.model
        y = np.zeros(DEFAULT_OBS_SHAPE[model.__class__.__name__])
        if delta_dim == -1:
            X = np.zeros((X.shape[0],))
        elif delta_dim == 1:
            X = np.zeros((X.shape[0], 1, X.shape[1]))
        with expectation:
            validator.validate_inputs(X, y)

    @pytest.mark.parametrize(
        "delta_dim, expectation",
        [
            (-1, pytest.raises(ValueError, match="y must be [12]-dimensional\\.")),
            (0, does_not_raise()),
            (1, pytest.raises(ValueError, match="y must be [12]-dimensional\\.")),
        ],
    )
    @pytest.mark.solver_related
    def test_validate_y_dimensionality(
        self, delta_dim, expectation, instantiate_base_regressor_subclass
    ):
        """
        Test the `validate_inputs` method with y target data of different dimensionalities.

        Ensure correct dimensionality for y.
        """
        fixture = instantiate_base_regressor_subclass
        X, model = fixture.X, fixture.model
        y = np.zeros(DEFAULT_OBS_SHAPE[model.__class__.__name__])
        if is_population_model(model):
            if delta_dim == -1:
                y = y[:, 0]
            elif delta_dim == 1:
                y = np.zeros((*y.shape, 1))
        else:
            if delta_dim == -1:
                y = np.zeros([])
            elif delta_dim == 1:
                y = np.zeros((y.shape[0], 1))
        _ = VALIDATOR_REGISTRY[model.__class__.__name__]
        with expectation:
            model._validator.validate_inputs(X, y)

    @pytest.mark.parametrize(
        "delta_n_features, expectation",
        [
            (-1, pytest.raises(ValueError, match="Inconsistent number of features")),
            (0, does_not_raise()),
            (1, pytest.raises(ValueError, match="Inconsistent number of features")),
        ],
    )
    @pytest.mark.solver_related
    def test_validate_feature_consistency_x(
        self,
        delta_n_features,
        expectation,
        instantiate_base_regressor_subclass,
        validator,
    ):
        """
        Test the `validate_consistency` method for inconsistencies between data features and model's expectations.
        Ensure the number of features in X aligns.
        """
        fixture = instantiate_base_regressor_subclass
        X, model = fixture.X, fixture.model
        y = np.ones(DEFAULT_OBS_SHAPE[model.__class__.__name__])
        y = _add_zeros(y)
        for i in range(getattr(model, "n_classes", 0)):
            y[i] = i
        params = model.initialize_params(X, y)
        params = validator.to_model_params(params)
        if delta_n_features == 1:
            X = jnp.concatenate((X, jnp.zeros((X.shape[0], 1))), axis=1)
        elif delta_n_features == -1:
            X = X[..., :-1]

        with expectation:
            validator.validate_consistency(params, X, y)

    @pytest.mark.parametrize(
        "delta_tp, expectation",
        [
            (
                -1,
                pytest.raises(
                    ValueError, match="X and y must have the same number of samples"
                ),
            ),
            (0, does_not_raise()),
            (
                1,
                pytest.raises(
                    ValueError, match="X and y must have the same number of samples"
                ),
            ),
        ],
    )
    @pytest.mark.solver_related
    def test_validate_time_points_x(
        self, delta_tp, expectation, instantiate_base_regressor_subclass, validator
    ):
        """
        Test the `validate_inputs` method for inconsistencies in time-points in data X.

        Ensure the correct number of time-points.
        """
        fixture = instantiate_base_regressor_subclass
        X, model = fixture.X, fixture.model
        y = np.zeros(DEFAULT_OBS_SHAPE[model.__class__.__name__])
        X = jnp.zeros((X.shape[0] + delta_tp,) + X.shape[1:])
        with expectation:
            validator.validate_inputs(X, y)

    @pytest.mark.parametrize(
        "delta_tp, expectation",
        [
            (
                -1,
                pytest.raises(
                    ValueError, match="X and y must have the same number of samples"
                ),
            ),
            (0, does_not_raise()),
            (
                1,
                pytest.raises(
                    ValueError, match="X and y must have the same number of samples"
                ),
            ),
        ],
    )
    @pytest.mark.solver_related
    def test_validate_time_points_y(
        self, delta_tp, expectation, instantiate_base_regressor_subclass
    ):
        """
        Test the `validate_inputs` method for inconsistencies in time-points in y.

        Ensure the correct number of time-points.
        """
        fixture = instantiate_base_regressor_subclass
        X, y, model = fixture.X, fixture.y, fixture.model
        shape = DEFAULT_OBS_SHAPE[model.__class__.__name__]
        y = jnp.zeros((shape[0] + delta_tp,) + shape[1:])
        validator = VALIDATOR_REGISTRY[model.__class__.__name__]
        with expectation:
            validator.validate_inputs(X, y)

    @pytest.mark.parametrize(
        "fill_val, expectation",
        [
            (0, does_not_raise()),
            (
                jnp.inf,
                pytest.raises(
                    ValueError, match="At least a NaN or an Inf at all sample points"
                ),
            ),
            (
                jnp.nan,
                pytest.raises(
                    ValueError, match="At least a NaN or an Inf at all sample points"
                ),
            ),
        ],
    )
    @pytest.mark.solver_related
    def test_all_invalid_X(
        self, fill_val, expectation, instantiate_base_regressor_subclass
    ):
        fixture = instantiate_base_regressor_subclass
        X, model = fixture.X, fixture.model
        y = np.ones(DEFAULT_OBS_SHAPE[model.__class__.__name__])
        X.fill(fill_val)
        validator = VALIDATOR_REGISTRY[model.__class__.__name__]
        with expectation:
            validator.validate_inputs(X, y)

    @pytest.mark.parametrize(
        "fill_val, expectation",
        [
            (0, does_not_raise()),
            (
                jnp.inf,
                pytest.raises(
                    ValueError, match="At least a NaN or an Inf at all sample points"
                ),
            ),
            (
                jnp.nan,
                pytest.raises(
                    ValueError, match="At least a NaN or an Inf at all sample points"
                ),
            ),
        ],
    )
    @pytest.mark.solver_related
    def test_all_invalid_y(
        self, fill_val, expectation, instantiate_base_regressor_subclass
    ):
        fixture = instantiate_base_regressor_subclass
        X, model = fixture.X, fixture.model
        y = np.ones(DEFAULT_OBS_SHAPE[model.__class__.__name__])
        y.fill(fill_val)
        validator = VALIDATOR_REGISTRY[model.__class__.__name__]
        with expectation:
            validator.validate_inputs(X, y)
