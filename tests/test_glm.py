import functools
import inspect
import itertools
import re
import typing
from contextlib import nullcontext as does_not_raise
from copy import deepcopy
from typing import Callable
from unittest.mock import MagicMock

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats as sts
import sklearn
import statsmodels.api as sm
from pynapple import Tsd, TsdFrame
from sklearn.linear_model import (
    GammaRegressor,
    LinearRegression,
    LogisticRegression,
    PoissonRegressor,
)
from sklearn.model_selection import GridSearchCV

import nemos as nmo
from code_tree_utilities import public_callers_of
from conftest import (
    OBSERVATION_PER_MODEL,
    freeze_first_coef_leaf,
    initialize_feature_mask_for_population_glm,
)
from nemos._hess import MatrixProperty
from nemos._observation_model_builder import instantiate_observation_model
from nemos._regularizer_builder import instantiate_regularizer
from nemos.batching import ArrayDataLoader
from nemos.glm.params import GLMParams
from nemos.inverse_link_function_utils import exp, identity, log_softmax
from nemos.solvers._no_op import NoOpSolver
from nemos.tree_utils import (
    pytree_map_and_reduce,
    tree_l2_norm,
    tree_slice,
    tree_sub,
)
from nemos.utils import _get_name

GLM_COMMON_PARAMS_NAMES = {
    "inverse_link_function",
    "observation_model",
    "regularizer",
    "regularizer_strength",
    "solver_kwargs",
    "solver_name",
}
OBSERVATION_MODEL_EXTRA_PARAMS_NAMES = {
    "NegativeBinomialObservations": {"observation_model__scale"},
}
POPULATION_GLM_EXTRA_PARAMS = {"feature_mask"}

# Comprehensive model configuration - single source of truth for all model types
# Each model class has its configuration for dimensions, fixtures, and properties
MODEL_CONFIG = {
    "GLM": {
        "coef_dim": 1,
        "intercept_dim": 1,
        "is_population": False,
        "is_classifier": False,
        "class_fixture": "glm_class",
        "instantiation_fixture": "poissonGLM_model_instantiation",
        "glm_type_prefix": "",  # Used in glm_type parametrization (e.g., "" + "poissonGLM_model_instantiation")
    },
    "PopulationGLM": {
        "coef_dim": 2,
        "intercept_dim": 1,
        "is_population": True,
        "is_classifier": False,
        "class_fixture": "population_glm_class",
        "instantiation_fixture": "population_poissonGLM_model_instantiation",
        "glm_type_prefix": "population_",
    },
    "ClassifierGLM": {
        "coef_dim": 2,
        "intercept_dim": 1,
        "is_population": False,
        "is_classifier": True,
        "class_fixture": "classifier_glm_class",
        "instantiation_fixture": "classifierGLM_model_instantiation",
        "glm_type_prefix": "classifier_",
    },
    "ClassifierPopulationGLM": {
        "coef_dim": 3,
        "intercept_dim": 2,
        "is_population": True,
        "is_classifier": True,
        "class_fixture": "classifier_population_glm_class",
        "instantiation_fixture": "population_classifierGLM_model_instantiation",
        "glm_type_prefix": "classifier_population_",
    },
}

# Derived lookups from MODEL_CONFIG for backwards compatibility and convenience
DIMENSIONALITY_PARAMS = {
    name: {"coef": cfg["coef_dim"], "intercept": cfg["intercept_dim"]}
    for name, cfg in MODEL_CONFIG.items()
}

POPULATION_MODEL_NAMES = {
    name for name, cfg in MODEL_CONFIG.items() if cfg["is_population"]
}

CLASSIFIER_MODEL_NAMES = {
    name for name, cfg in MODEL_CONFIG.items() if cfg["is_classifier"]
}

# Build mappings from various parametrization styles to class names
# Supports: glm_class_type (e.g., "glm_class"), glm_type prefix (e.g., "population_")
GLM_CLASS_TYPE_TO_NAME = {}
GLM_TYPE_PREFIX_TO_NAME = {}
MODEL_INSTANTIATION_FIXTURES = {}

for name, cfg in MODEL_CONFIG.items():
    # Map class fixture name to class name
    GLM_CLASS_TYPE_TO_NAME[cfg["class_fixture"]] = name
    # Map glm_type prefix to class name
    GLM_TYPE_PREFIX_TO_NAME[cfg["glm_type_prefix"]] = name
    # Map class fixture to instantiation fixture
    MODEL_INSTANTIATION_FIXTURES[cfg["class_fixture"]] = cfg["instantiation_fixture"]


def is_population_model(model) -> bool:
    """Check if a model is a population model based on its class name."""
    return model.__class__.__name__ in POPULATION_MODEL_NAMES


def is_classifier_model(model) -> bool:
    """Check if a model is a classifier model based on its class name."""
    return model.__class__.__name__ in CLASSIFIER_MODEL_NAMES


def is_population_glm_type(glm_type: str) -> bool:
    """Check if a glm_type parameter string indicates a population model."""
    class_name = GLM_TYPE_PREFIX_TO_NAME.get(glm_type)
    if class_name:
        return MODEL_CONFIG[class_name]["is_population"]
    return False


def get_model_config(model) -> dict:
    """Get the configuration for a model instance."""
    return MODEL_CONFIG[model.__class__.__name__]


def convert_to_nap(arr, t):
    return TsdFrame(t=t, d=getattr(arr, "d", arr))


def _create_grouplasso_mask(X, y, model):
    params = model._validator.to_model_params(model.initialize_params(X, y))

    def set_mask(par):
        msk = jax.tree_util.tree_map(
            lambda x: jnp.zeros((2, *x.shape), dtype=float), par
        )
        msk = jax.tree_util.tree_map(lambda x: x.at[0, ::2].set(1), msk)
        msk = jax.tree_util.tree_map(lambda x: x.at[1, 1::2].set(1), msk)
        return msk

    struct = jax.tree_util.tree_structure(params)
    mask = jax.tree_util.tree_unflatten(struct, [None] * struct.num_leaves)
    for where in params.regularizable_subtrees():
        mask = eqx.tree_at(
            where, mask, replace=set_mask(where(params)), is_leaf=lambda x: x is None
        )
    return mask


@pytest.fixture
def model_instantiation_type(glm_class_type):
    """
    Fixture to grab the appropriate model instantiation function based on the type of GLM class.
    Used by TestGLM and TestPoissonGLM classes.
    """
    return MODEL_INSTANTIATION_FIXTURES[glm_class_type]


@pytest.mark.parametrize("glm_class_type", ["glm_class", "population_glm_class"])
@pytest.mark.solver_related
@pytest.mark.filterwarnings("ignore:The fit did not converge:RuntimeWarning")
def test_get_fit_attrs(
    request, glm_class_type, model_instantiation_type, mock_glm_optimizer_run
):
    X, y, model = request.getfixturevalue(model_instantiation_type)[:3]
    expected_state = {
        "coef_": None,
        "intercept_": None,
        "solver_state_": None,
        "dof_resid_": None,
        "aux_": None,
        "stochastic_fit_summary_": None,
        **{k + "_": None for k in model.observation_model.extra_params},
    }
    assert model._get_fit_state() == expected_state
    model.fit(X, y)
    assert not model._has_aux
    # only stochastic_fit sets the summary
    assert model.stochastic_fit_summary_ is None
    assert all(
        val is not None
        for key, val in model._get_fit_state().items()
        if key not in ("aux_", "stochastic_fit_summary_")
    )
    assert model._get_fit_state().keys() == expected_state.keys()


def get_param_shape(model, X, y):
    if hasattr(model, "n_classes"):
        y = jax.nn.one_hot(y, model.n_classes)
    return model._get_params_shape(X, y)


def _group_lasso_model(mask_kind):
    """GLM with a GroupLasso over 5 features split into 2 groups."""
    group_mask = np.zeros((2, 5))
    group_mask[0, :2] = 1
    group_mask[1, 2:] = 1
    mask = (
        GLMParams(coef=group_mask, intercept=None)
        if mask_kind == "structured"
        else group_mask
    )
    model = nmo.glm.GLM(
        regularizer=nmo.regularizer.GroupLasso(mask=mask),
        regularizer_strength=0.1,
        solver_name="ProximalGradient",
    )
    return model, mask


@pytest.mark.parametrize("mask_kind", ["array", "structured"])
def test_save_and_load_group_lasso_mask(mask_kind, tmp_path):
    """A GroupLasso mask round-trips whether it is a plain array or a GLMParams."""
    model, mask = _group_lasso_model(mask_kind)

    save_path = tmp_path / "group_lasso.npz"
    model.save_params(save_path)
    loaded_mask = nmo.load_model(save_path).regularizer.mask

    if mask_kind == "structured":
        assert isinstance(loaded_mask, GLMParams)
        np.testing.assert_allclose(loaded_mask.coef, mask.coef)
        assert loaded_mask.intercept is None
    else:
        assert not isinstance(loaded_mask, GLMParams)
        np.testing.assert_allclose(loaded_mask, mask)


def test_structured_mask_saved_without_pickled_objects(tmp_path):
    """No entry is an object array, which ``load_model`` could never read back.

    ``load_model`` opens the archive with ``allow_pickle=False``, so a parameter numpy
    can only hold as an object array makes the whole file unloadable.
    """
    model, _ = _group_lasso_model("structured")
    save_path = tmp_path / "no_objects.npz"
    model.save_params(save_path)

    with np.load(save_path, allow_pickle=True) as data:
        pickled = [key for key in data.files if data[key].dtype == object]
    assert pickled == []


@pytest.mark.parametrize(
    "glm_class_type",
    [
        "glm_class",
        "population_glm_class",
        "classifier_glm_class",
        "classifier_population_glm_class",
    ],
)
class TestGLM:
    """
    Unit tests for the GLM class that do not depend on the observation model.
    i.e. tests that do not call observation model methods, or tests that do not check the output when
    observation model methods are called (e.g. error testing for input validation)
    """

    @staticmethod
    def fit_weights_dimensionality_expectation(
        model, expected_dim: int, param_name: str
    ):
        """
        Fixture to define the expected behavior for test_fit_weights_dimensionality based on the type of GLM class.
        """
        correct_dim = DIMENSIONALITY_PARAMS[model.__class__.__name__][param_name]

        if expected_dim == correct_dim:
            return does_not_raise()
        else:
            if param_name == "intercept":
                message = "Intercept term should be a|Invalid parameter dimensionality"
            else:
                message = r"coef must be an array or .* of shape \(n_features|Inconsistent number of features"
            return pytest.raises(ValueError, match=message)

    @pytest.mark.parametrize("dim_weights", [0, 1, 2, 3])
    @pytest.mark.solver_related
    def test_fit_weights_dimensionality(
        self,
        dim_weights,
        request,
        glm_class_type,
        model_instantiation_type,
        mock_glm_optimizer_run,
    ):
        """
        Test the `fit` method with weight matrices of different dimensionalities.
        Check for correct dimensionality.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation_type
        )
        expectation = self.fit_weights_dimensionality_expectation(
            model, dim_weights, "coef"
        )
        par_shape = get_param_shape(model, X, y)
        if dim_weights == 0:
            init_w = jnp.array([])
        elif dim_weights <= len(par_shape.coef):
            slc = (slice(None),) * dim_weights + (0,) * (
                len(par_shape.coef) - dim_weights
            )
            init_w = np.zeros(par_shape.coef)[slc]
        else:
            delta = dim_weights - len(par_shape.coef)
            init_w = jnp.zeros((*par_shape.coef, *(1,) * delta))

        with expectation:
            model.fit(
                X, y, init_params={"coef": init_w, "intercept": true_params.intercept}
            )

    @pytest.mark.parametrize("dim_intercepts", [0, 1, 2, 3, 4])
    @pytest.mark.solver_related
    def test_fit_intercepts_dimensionality(
        self,
        dim_intercepts,
        request,
        glm_class_type,
        model_instantiation_type,
        mock_glm_optimizer_run,
    ):
        """
        Test the `fit` method with intercepts of different dimensionalities. Check for correct dimensionality.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation_type
        )
        expectation = self.fit_weights_dimensionality_expectation(
            model, dim_intercepts, "intercept"
        )

        par_shape = get_param_shape(model, X, y)
        init_w = jnp.zeros(par_shape.coef)
        if dim_intercepts == 0:
            init_b = jnp.array([])
        elif dim_intercepts <= len(par_shape.intercept):
            slc = (slice(None),) * dim_intercepts + (0,) * (
                len(par_shape.intercept) - dim_intercepts
            )
            init_b = np.zeros(par_shape.intercept)[slc]
        else:
            delta = dim_intercepts - len(par_shape.intercept)
            init_b = jnp.zeros((*par_shape.intercept, *(1,) * delta))

        with expectation:
            model.fit(X, y, init_params={"coef": init_w, "intercept": init_b})

    """
    Parameterization used by test_fit_init_params_type and test_initialize_optimizer_init_params_type.
    Uses a dict keyed by model class name for model-specific params, or a single value for
    model-independent test cases. Easy to extend by adding new model keys to the dicts.
    """
    fit_init_params_type_init_params = (
        "expectation, init_params_by_model",
        [
            (
                does_not_raise(),
                {
                    "GLM": {"coef": jnp.zeros((5,)), "intercept": jnp.zeros((1,))},
                    "PopulationGLM": {
                        "coef": jnp.zeros((5, 3)),
                        "intercept": jnp.zeros((3,)),
                    },
                    "ClassifierGLM": {
                        "coef": jnp.zeros((5, 3)),
                        "intercept": jnp.zeros((3,)),
                    },
                    "ClassifierPopulationGLM": {
                        "coef": jnp.zeros((5, 3, 3)),
                        "intercept": jnp.zeros((3, 3)),
                    },
                },
            ),
            (
                pytest.raises(
                    ValueError,
                    match="The user-provided parameter dictionary is incomplete",
                ),
                {
                    "GLM": {"coef": jnp.zeros((5,))},
                    "PopulationGLM": {"coef": jnp.zeros((1, 5))},
                    "ClassifierGLM": {"coef": jnp.zeros((5, 3))},
                    "ClassifierPopulationGLM": {"coef": jnp.zeros((5, 3))},
                },
            ),
            (
                pytest.raises(TypeError, match="X and coef have mismatched structure"),
                {
                    "GLM": {
                        "coef": dict(p1=jnp.zeros((5,)), p2=jnp.zeros((1,))),
                        "intercept": jnp.zeros((1,)),
                    },
                    "PopulationGLM": {
                        "coef": dict(p1=jnp.zeros((3, 3)), p2=jnp.zeros((2, 3))),
                        "intercept": jnp.zeros((3,)),
                    },
                    "ClassifierGLM": {
                        "coef": dict(p1=jnp.zeros((5, 3)), p2=jnp.zeros((1, 3))),
                        "intercept": jnp.zeros((3,)),
                    },
                    "ClassifierPopulationGLM": {
                        "coef": dict(p1=jnp.zeros((5, 3, 3)), p2=jnp.zeros((1, 3, 3))),
                        "intercept": jnp.zeros((3, 3)),
                    },
                },
            ),
            (
                pytest.raises(TypeError, match="X and coef have mismatched structure"),
                {
                    "GLM": {
                        "coef": {"p1": jnp.zeros((5,)), "p2": jnp.zeros((5,))},
                        "intercept": jnp.zeros((1,)),
                    },
                    "PopulationGLM": {
                        "coef": {"p1": jnp.zeros((3, 3)), "p2": jnp.zeros((3, 2))},
                        "intercept": jnp.zeros((3,)),
                    },
                    "ClassifierGLM": {
                        "coef": {"p1": jnp.zeros((5, 3)), "p2": jnp.zeros((5, 3))},
                        "intercept": jnp.zeros((3,)),
                    },
                    "ClassifierPopulationGLM": {
                        "coef": {
                            "p1": jnp.zeros((5, 3, 3)),
                            "p2": jnp.zeros((5, 3, 3)),
                        },
                        "intercept": jnp.zeros((3, 3)),
                    },
                },
            ),
            # Model-independent invalid params - single value used for all models
            (pytest.raises(TypeError, match="Parameters must of dictionary type"), 0),
            (
                pytest.raises(
                    TypeError, match="Failed to convert parameters to JAX arrays"
                ),
                {"coef": jnp.zeros((1, 5)), "intercept": ""},
            ),
            (
                pytest.raises(
                    TypeError, match="Failed to convert parameters to JAX arrays"
                ),
                {"coef": "", "intercept": jnp.zeros((1,))},
            ),
        ],
    )

    @staticmethod
    def get_init_params_for_model(init_params_by_model, model):
        """Get init_params for a specific model from dict or return as-is if model-independent.

        If init_params_by_model is a dict keyed by model class names and the model's class
        is not present, raises KeyError. This ensures test data is explicitly added for new models.
        """
        model_name = model.__class__.__name__
        if isinstance(init_params_by_model, dict):
            return init_params_by_model.get(model_name, init_params_by_model)
        return init_params_by_model

    @pytest.mark.parametrize(*fit_init_params_type_init_params)
    @pytest.mark.solver_related
    def test_fit_init_params_type(
        self,
        request,
        glm_class_type,
        model_instantiation_type,
        expectation,
        init_params_by_model,
        mock_glm_optimizer_run,
    ):
        """
        Test the `fit` method with various types of initial parameters. Ensure that the provided initial parameters
        are array-like.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation_type
        )
        init_params = self.get_init_params_for_model(init_params_by_model, model)
        with expectation:
            model.fit(X, y, init_params=init_params)

    @pytest.mark.parametrize(
        "delta_n_features, expectation",
        [
            (-1, pytest.raises(ValueError, match="Inconsistent number of features")),
            (0, does_not_raise()),
            (1, pytest.raises(ValueError, match="Inconsistent number of features")),
        ],
    )
    @pytest.mark.solver_related
    def test_fit_n_feature_consistency_weights(
        self,
        delta_n_features,
        expectation,
        request,
        glm_class_type,
        model_instantiation_type,
        mock_glm_optimizer_run,
    ):
        """
        Test the `fit` method for inconsistencies between data features and initial weights provided.
        Ensure the number of features align.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation_type
        )
        par_shape = get_param_shape(model, X, y)
        # Create init_w with wrong number of features (first dim)
        wrong_coef_shape = (par_shape.coef[0] + delta_n_features,) + par_shape.coef[1:]
        init_w = jnp.zeros(wrong_coef_shape)
        init_b = jnp.zeros(par_shape.intercept)
        with expectation:
            model.fit(X, y, init_params={"coef": init_w, "intercept": init_b})

    #######################
    # Test model.score
    #######################
    @pytest.mark.parametrize(
        "delta_dim, expectation",
        [
            (-1, pytest.raises(ValueError, match="X must be 2-dimensional")),
            (0, does_not_raise()),
            (1, pytest.raises(ValueError, match="X must be 2-dimensional")),
        ],
    )
    def test_score_x_dimensionality(
        self, delta_dim, expectation, request, glm_class_type, model_instantiation_type
    ):
        """
        Test the `score` method with X input data of different dimensionalities. Ensure correct dimensionality for X.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation_type
        )
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        if delta_dim == -1:
            X = np.zeros((X.shape[0],))
        elif delta_dim == 1:
            X = np.zeros((X.shape[0], X.shape[1], 1))
        with expectation:
            model.score(X, y)

    @pytest.mark.parametrize(
        "delta_dim, expectation",
        [
            (
                -1,
                pytest.raises(ValueError, match=r"y must be [12]-dimensional."),
            ),
            (0, does_not_raise()),
            (
                1,
                pytest.raises(ValueError, match=r"y must be [12]-dimensional."),
            ),
        ],
    )
    def test_score_y_dimensionality(
        self, delta_dim, expectation, request, glm_class_type, model_instantiation_type
    ):
        """
        Test the `score` method with y of different dimensionalities.
        Ensure correct dimensionality for y.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation_type
        )
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        if is_population_model(model):
            if delta_dim == -1:
                y = y[:, 0]
            elif delta_dim == 1:
                y = np.zeros((*y.shape, 1))
        else:
            if delta_dim == -1:
                y = np.zeros([])
            elif delta_dim == 1:
                y = np.zeros((X.shape[0], X.shape[1]))
        with expectation:
            model.score(X, y)

    @pytest.mark.parametrize(
        "delta_n_features, expectation",
        [
            (-1, pytest.raises(ValueError, match="Inconsistent number of features")),
            (0, does_not_raise()),
            (1, pytest.raises(ValueError, match="Inconsistent number of features")),
        ],
    )
    def test_score_n_feature_consistency_x(
        self,
        delta_n_features,
        expectation,
        request,
        glm_class_type,
        model_instantiation_type,
    ):
        """
        Test the `score` method for inconsistencies in features of X.
        Ensure the number of features in X aligns with the model params.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation_type
        )
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        if delta_n_features == 1:
            X = jnp.concatenate((X, jnp.zeros((X.shape[0], 1))), axis=1)
        elif delta_n_features == -1:
            X = X[..., :-1]
        with expectation:
            model.score(X, y)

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
    def test_score_time_points_x(
        self, delta_tp, expectation, request, glm_class_type, model_instantiation_type
    ):
        """
        Test the `score` method for inconsistencies in time-points in X.
        Ensure that the number of time-points in X and y matches.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation_type
        )
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        X = jnp.zeros((X.shape[0] + delta_tp,) + X.shape[1:])
        with expectation:
            model.score(X, y)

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
    def test_score_time_points_y(
        self, delta_tp, expectation, request, glm_class_type, model_instantiation_type
    ):
        """
        Test the `score` method for inconsistencies in time-points in y.
        Ensure that the number of time-points in X and y matches.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation_type
        )
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        y = jnp.zeros((y.shape[0] + delta_tp,) + y.shape[1:])
        with expectation:
            model.score(X, y)

    #######################
    # Test model.predict
    #######################
    @pytest.mark.parametrize(
        "is_fit, expectation",
        [
            (True, does_not_raise()),
            (
                False,
                pytest.raises(ValueError, match="This GLM instance is not fitted yet"),
            ),
        ],
    )
    def test_predict_is_fit(
        self,
        is_fit,
        expectation,
        request,
        glm_class_type,
        model_instantiation_type,
        mock_glm_fit,
    ):
        """
        Test the `score` method on models based on their fit status.
        Ensure scoring is only possible on fitted models.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation_type
        )
        if is_fit:
            model.fit(X, y)
        with expectation:
            model.predict(X)

    @pytest.mark.parametrize(
        "delta_dim, expectation",
        [
            (-1, pytest.raises(ValueError, match="X must be 2-dimensional.")),
            (0, does_not_raise()),
            (1, pytest.raises(ValueError, match="X must be 2-dimensional.")),
        ],
    )
    def test_predict_x_dimensionality(
        self, delta_dim, expectation, request, glm_class_type, model_instantiation_type
    ):
        """
        Test the `predict` method with x input data of different dimensionalities.
        Ensure correct dimensionality for x.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation_type
        )
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        if is_population_model(model):
            model._feature_mask = initialize_feature_mask_for_population_glm(
                X, y.shape[1], coef=true_params.coef
            )
        if delta_dim == -1:
            X = np.zeros((X.shape[0],))
        elif delta_dim == 1:
            X = np.zeros((X.shape[0], X.shape[1], 1))
        with expectation:
            model.predict(X)

    @pytest.mark.parametrize(
        "delta_n_features, expectation",
        [
            (-1, pytest.raises(ValueError, match="Inconsistent number of features")),
            (0, does_not_raise()),
            (1, pytest.raises(ValueError, match="Inconsistent number of features")),
        ],
    )
    def test_predict_n_feature_consistency_x(
        self,
        delta_n_features,
        expectation,
        request,
        glm_class_type,
        model_instantiation_type,
    ):
        """
        Test the `predict` method ensuring the number of features in x input data
        is consistent with the model's `model.coef_`.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation_type
        )
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        if is_population_model(model):
            model._feature_mask = initialize_feature_mask_for_population_glm(
                X, y.shape[1], coef=true_params.coef
            )
        if delta_n_features == 1:
            X = jnp.concatenate((X, jnp.zeros((X.shape[0], 1))), axis=1)
        elif delta_n_features == -1:
            X = X[..., :-1]
        with expectation:
            model.predict(X)

    @pytest.fixture
    def initialize_optimizer_weights_dimensionality_expectation(self, glm_class_type):
        class_name = GLM_CLASS_TYPE_TO_NAME[glm_class_type]
        expected_coef_dim = DIMENSIONALITY_PARAMS[class_name]["coef"]
        # Build expectation dict: correct dim passes, others fail
        expectations = {}
        for dim in range(4):
            if dim == expected_coef_dim:
                expectations[dim] = does_not_raise()
            else:
                # Use pattern that matches multiple possible error messages
                expectations[dim] = pytest.raises(
                    ValueError,
                    match=r"Inconsistent number of features|Invalid parameter dimensionality|coef must be an array",
                )
        return expectations

    @pytest.mark.parametrize("dim_weights", [0, 1, 2, 3])
    @pytest.mark.solver_related
    def test_initialize_optimizer_weights_dimensionality(
        self,
        dim_weights,
        request,
        glm_class_type,
        model_instantiation_type,
        initialize_optimizer_weights_dimensionality_expectation,
    ):
        """
        Test the `initialize_optimizer` method with weight matrices of different dimensionalities.
        Check for correct dimensionality.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation_type
        )
        expectation = initialize_optimizer_weights_dimensionality_expectation[
            dim_weights
        ]
        par_shape = get_param_shape(model, X, y)
        n_samples, n_features = X.shape
        # Build init_w of the requested dimensionality
        if dim_weights == 0:
            init_w = jnp.array([])
        elif dim_weights <= len(par_shape.coef):
            # Use correct shape up to dim_weights, then slice off extra dims
            slc = (slice(None),) * dim_weights + (0,) * (
                len(par_shape.coef) - dim_weights
            )
            init_w = jnp.zeros(par_shape.coef)[slc]
        else:
            # Add extra dimensions beyond what's expected
            init_w = jnp.zeros(
                par_shape.coef + (1,) * (dim_weights - len(par_shape.coef))
            )
        with expectation:
            model.initialize_optimizer_and_state(
                {"coef": init_w, "intercept": true_params.intercept}, X, y
            )

    @pytest.mark.parametrize("dim_intercepts", [0, 1, 2, 3])
    @pytest.mark.solver_related
    def test_initialize_optimizer_intercepts_dimensionality(
        self,
        dim_intercepts,
        request,
        glm_class_type,
        model_instantiation_type,
    ):
        """
        Test the `initialize_optimizer` method with intercepts of different dimensionalities.
        Check for correct dimensionality.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation_type
        )
        par_shape = get_param_shape(model, X, y)
        expected_intercept_dim = DIMENSIONALITY_PARAMS[model.__class__.__name__][
            "intercept"
        ]

        # Determine expectation based on model's expected intercept dimensionality
        if dim_intercepts == expected_intercept_dim:
            expectation = does_not_raise()
        else:
            expectation = pytest.raises(
                ValueError, match=r"Invalid parameter dimensionality"
            )

        # Build init_b of the requested dimensionality
        if dim_intercepts == 0:
            init_b = jnp.array([])
        elif dim_intercepts <= len(par_shape.intercept):
            slc = (slice(None),) * dim_intercepts + (0,) * (
                len(par_shape.intercept) - dim_intercepts
            )
            init_b = jnp.zeros(par_shape.intercept)[slc]
        else:
            init_b = jnp.zeros(
                par_shape.intercept + (1,) * (dim_intercepts - len(par_shape.intercept))
            )

        init_w = jnp.zeros(par_shape.coef)
        with expectation:
            model.initialize_optimizer_and_state(
                {"coef": init_w, "intercept": init_b}, X, y
            )

    @pytest.mark.parametrize(*fit_init_params_type_init_params)
    @pytest.mark.solver_related
    def test_initialize_optimizer_init_params_type(
        self,
        request,
        glm_class_type,
        model_instantiation_type,
        expectation,
        init_params_by_model,
    ):
        """
        Test the `initialize_optimizer` method with various types of initial parameters.
        Ensure that the provided initial parameters are array-like.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation_type
        )
        init_params = self.get_init_params_for_model(init_params_by_model, model)
        with expectation:
            model.initialize_optimizer_and_state(init_params, X, y)

    @pytest.mark.parametrize(
        "delta_n_features, expectation",
        [
            (-1, pytest.raises(ValueError, match="Inconsistent number of features")),
            (0, does_not_raise()),
            (1, pytest.raises(ValueError, match="Inconsistent number of features")),
        ],
    )
    @pytest.mark.solver_related
    def test_initialize_optimizer_n_feature_consistency_weights(
        self,
        delta_n_features,
        expectation,
        request,
        glm_class_type,
        model_instantiation_type,
    ):
        """
        Test the `initialize_optimizer` method for inconsistencies between data features and initial weights provided.
        Ensure the number of features align.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation_type
        )
        par_shape = get_param_shape(model, X, y)
        # Create init_w with wrong number of features (first dim)
        wrong_coef_shape = (par_shape.coef[0] + delta_n_features,) + par_shape.coef[1:]
        init_w = jnp.zeros(wrong_coef_shape)
        init_b = jnp.zeros(par_shape.intercept)
        with expectation:
            model.initialize_optimizer_and_state(
                {"coef": init_w, "intercept": init_b}, X, y
            )

    #######################
    # Test model.simulate
    #######################
    @pytest.mark.parametrize(
        "delta_dim, expectation",
        [
            (-1, pytest.raises(ValueError, match="X must be 2-dimensional.")),
            (0, does_not_raise()),
            (1, pytest.raises(ValueError, match="X must be 2-dimensional.")),
        ],
    )
    def test_simulate_input_dimensionality(
        self, delta_dim, expectation, request, glm_class_type, model_instantiation_type
    ):
        """
        Test the `simulate` method with input data of different dimensionalities.
        Ensure correct dimensionality for input.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation_type
        )
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        if is_population_model(model):
            model._feature_mask = initialize_feature_mask_for_population_glm(
                X, y.shape[1], coef=true_params.coef
            )
        if delta_dim == -1:
            X = np.zeros(X.shape[:-1])
        elif delta_dim == 1:
            X = np.zeros(X.shape + (1,))
        with expectation:
            model.simulate(
                random_key=jax.random.key(123),
                feedforward_input=X,
            )

    @pytest.mark.parametrize(
        "is_fit, expectation",
        [
            (True, does_not_raise()),
            (
                False,
                pytest.raises(ValueError, match="This GLM instance is not fitted yet"),
            ),
        ],
    )
    def test_simulate_is_fit(
        self, is_fit, expectation, request, glm_class_type, model_instantiation_type
    ):
        """
        Test if the model raises a ValueError when trying to simulate before it's fitted.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation_type
        )
        if is_fit:
            model.coef_ = true_params.coef
            model.intercept_ = true_params.intercept
            if is_population_model(model):
                model._feature_mask = initialize_feature_mask_for_population_glm(
                    X,
                    y.shape[1],
                    coef=model._get_empty_params(
                        X.astype(np.float32), y.astype(np.float32)
                    ).coef,
                )
        with expectation:
            model.simulate(
                random_key=jax.random.key(123),
                feedforward_input=X,
            )

    @pytest.mark.parametrize(
        "delta_features, expectation",
        [
            (
                -1,
                pytest.raises(
                    ValueError,
                    match="Inconsistent number of features.",
                ),
            ),
            (0, does_not_raise()),
            (
                1,
                pytest.raises(
                    ValueError,
                    match="Inconsistent number of features.",
                ),
            ),
        ],
    )
    def test_simulate_feature_consistency_input(
        self,
        delta_features,
        expectation,
        request,
        glm_class_type,
        model_instantiation_type,
    ):
        """
        Test the `simulate` method ensuring the number of features in `feedforward_input` is
        consistent with the model's expected number of features.

        Notes
        -----
        The total feature number `model.coef_.shape[1]` must be equal to
        `feedforward_input.shape[2] + coupling_basis.shape[1]*n_neurons`
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation_type
        )
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        if is_population_model(model):
            model._feature_mask = initialize_feature_mask_for_population_glm(
                X, y.shape[1], coef=true_params.coef
            )
        feedforward_input = jnp.zeros(
            (
                X.shape[0],
                X.shape[1] + delta_features,
            )
        )
        with expectation:
            model.simulate(
                random_key=jax.random.key(123),
                feedforward_input=feedforward_input,
            )

    @pytest.mark.parametrize(
        "regularizer", ["Ridge", "UnRegularized", "Lasso", "ElasticNet"]
    )
    @pytest.mark.parametrize(
        "obs_model",
        [
            "PoissonObservations",
            "BernoulliObservations",
            "GammaObservations",
        ],
    )
    @pytest.mark.parametrize(
        "solver_name",
        [
            "GradientDescent",
            "BFGS",
            "LBFGS",
            "NonlinearCG",
            "ProximalGradient",
            "SVRG",
            "ProxSVRG",
        ],
    )
    @pytest.mark.parametrize(
        "model_class, fit_state_attrs, fix_params",
        [
            (
                nmo.glm.GLM,
                {
                    "coef_": jnp.zeros(
                        3,
                    ),
                    "intercept_": jnp.array([1.0]),
                    "dof_resid_": 3,
                    "aux_": None,
                },
                # coef pinned, intercept left learnable: a spec with both an array and a
                # ``None`` leaf, the latter being the fragile half of the round-trip
                {"coef": jnp.ones((3,)), "intercept": None},
            ),
            (
                nmo.glm.PopulationGLM,
                {
                    "coef_": jnp.zeros((3, 1)),
                    "intercept_": jnp.array([1.0]),
                    "dof_resid_": 3,
                    "aux_": None,
                },
                {"coef": jnp.ones((3, 1)), "intercept": None},
            ),
            (
                nmo.glm.ClassifierGLM,
                {
                    "coef_": jnp.zeros((3, 2, 1)),
                    "intercept_": jnp.array([1.0]),
                    "dof_resid_": 3,
                    "aux_": None,
                    "classes": np.array([2, 3]),
                },
                {"coef": jnp.ones((3, 2)), "intercept": None},
            ),
            (
                nmo.glm.ClassifierPopulationGLM,
                {
                    "coef_": jnp.zeros((3, 2, 1)),
                    "intercept_": jnp.ones((2, 1)),
                    "dof_resid_": 3,
                    "aux_": None,
                    "classes": np.array([2, 3]),
                },
                {"coef": jnp.ones((3, 1, 2)), "intercept": None},
            ),
        ],
    )
    def test_save_and_load(
        self,
        regularizer,
        obs_model,
        solver_name,
        fix_params,
        tmp_path,
        glm_class_type,
        fit_state_attrs,
        model_class,
    ):
        """
        Test saving and loading a model with various observation models and regularizers.
        Ensure all parameters are preserved.
        """
        if (
            regularizer == "Lasso"
            or regularizer == "GroupLasso"
            or regularizer == "ElasticNet"
            and solver_name not in ["ProximalGradient", "ProxSVRG"]
        ):
            pytest.skip(
                f"Skipping {solver_name} for Lasso type regularizer; not an approximate solver."
            )

        kwargs = dict(
            observation_model=obs_model,
            solver_name=solver_name,
            regularizer=regularizer,
            regularizer_strength=2.0,
            solver_kwargs={"tol": 10**-6},
            fix_params=fix_params,
        )
        clean_kwargs = dict(
            (k, p) for k, p in kwargs.items() if k in model_class._get_param_names()
        )

        if regularizer == "UnRegularized":
            kwargs.pop("regularizer_strength")

        model = model_class(**clean_kwargs)

        initial_params = model.get_params()
        # set fit states, plus one attribute per extra parameter of the observation model
        fit_state_attrs = {
            **fit_state_attrs,
            **{k + "_": 2.0 for k in model.observation_model.extra_params},
        }
        for key, val in fit_state_attrs.items():
            setattr(model, key, val)
            initial_params[key] = val

        # Save
        save_path = tmp_path / "test_model.npz"
        model.save_params(save_path)

        # Load
        loaded_model = nmo.load_model(save_path)
        loaded_params = loaded_model.get_params()
        fit_state = loaded_model._get_fit_state()
        fit_state.pop("solver_state_")
        fit_state.pop("stochastic_fit_summary_")
        loaded_params.update(fit_state)

        # Assert matching keys and values
        assert initial_params.keys() == loaded_params.keys(), (
            "Parameter keys mismatch after load."
        )

        for key in initial_params:
            init_val = initial_params[key]
            load_val = loaded_params[key]
            if isinstance(init_val, (int, float, str, type(None))):
                assert init_val == load_val, f"{key} mismatch: {init_val} != {load_val}"
            elif isinstance(init_val, dict):
                tree = jax.tree_util.tree_map(
                    lambda x, y: jnp.all(x == y),
                    init_val,
                    load_val,
                    is_leaf=lambda x: x is None,
                )
                assert all(jax.tree_util.tree_leaves(tree)), (
                    f"{key} dict mismatch: {init_val} != {load_val}"
                )
            elif isinstance(init_val, (np.ndarray, jnp.ndarray)):
                assert np.allclose(np.array(init_val), np.array(load_val)), (
                    f"{key} array mismatch"
                )
            elif isinstance(init_val, tuple):
                # e.g. ``fix_params``: compare leafwise, keeping ``None`` a leaf so a
                # dropped one cannot pass as an empty pytree node
                is_none = lambda leaf: leaf is None
                init_leaves = jax.tree_util.tree_leaves(init_val, is_leaf=is_none)
                load_leaves = jax.tree_util.tree_leaves(load_val, is_leaf=is_none)
                assert len(init_leaves) == len(load_leaves), (
                    f"{key} structure mismatch: {init_val} != {load_val}"
                )
                for init_leaf, load_leaf in zip(init_leaves, load_leaves):
                    if init_leaf is None:
                        assert load_leaf is None, f"{key} lost a None leaf"
                    else:
                        np.testing.assert_allclose(load_leaf, init_leaf)
            elif isinstance(init_val, Callable):
                assert _get_name(init_val) == _get_name(load_val), (
                    f"{key} function mismatch: {_get_name(init_val)} != {_get_name(load_val)}"
                )

    @pytest.mark.parametrize("regularizer", ["Ridge"])
    @pytest.mark.parametrize(
        "obs_model",
        [
            "PoissonObservations",
        ],
    )
    @pytest.mark.parametrize(
        "solver_name",
        [
            "ProxSVRG",
        ],
    )
    @pytest.mark.parametrize(
        "model_class, fit_state_attrs",
        [
            (
                nmo.glm.GLM,
                {
                    "coef_": jnp.zeros(
                        3,
                    ),
                    "intercept_": jnp.array([1.0]),
                    "dof_resid_": 3,
                    "aux_": None,
                },
            ),
            (
                nmo.glm.PopulationGLM,
                {
                    "coef_": jnp.zeros(
                        (3, 1),
                    ),
                    "intercept_": jnp.array([1.0]),
                    "dof_resid_": 3,
                    "aux_": None,
                },
            ),
        ],
    )
    @pytest.mark.parametrize(
        "mapping_dict, expectation",
        [
            ({}, does_not_raise()),
            (
                {
                    "observation_model": nmo.observation_models.GammaObservations,
                    "regularizer": nmo.regularizer.Lasso,
                    "inverse_link_function": lambda x: x**2,
                },
                pytest.warns(
                    UserWarning, match="The following keys have been replaced"
                ),
            ),
            (
                {
                    "observation_model": nmo.observation_models.GammaObservations(),  # fails, only class or callable
                    "regularizer": nmo.regularizer.Lasso,
                    "inverse_link_function": lambda x: x**2,
                },
                pytest.raises(ValueError, match="Invalid map parameter types detected"),
            ),
            (
                {
                    "observation_model": "GammaObservations",  # fails, only class or callable
                    "regularizer": nmo.regularizer.Lasso,
                },
                pytest.raises(ValueError, match="Invalid map parameter types detected"),
            ),
            (
                {
                    "regularizer": nmo.regularizer.Lasso,
                    "regularizer_strength": 3.0,  # fails, only class or callable
                },
                pytest.raises(ValueError, match="Invalid map parameter types detected"),
            ),
            (
                {
                    "solver_kwargs": {"tol": 10**-1},
                },
                pytest.raises(ValueError, match="Invalid map parameter types detected"),
            ),
            (
                {
                    "some__nested__dictionary": {"tol": 10**-1},
                },
                pytest.raises(
                    ValueError,
                    match="The following keys in your mapping do not match",
                ),
            ),
            # valid mapping dtype, invalid name
            (
                {
                    "some__nested__dictionary": nmo.regularizer.Ridge,
                },
                pytest.raises(
                    ValueError,
                    match="The following keys in your mapping do not match",
                ),
            ),
        ],
    )
    def test_save_and_load_with_custom_mapping(
        self,
        regularizer,
        obs_model,
        solver_name,
        mapping_dict,
        tmp_path,
        glm_class_type,
        fit_state_attrs,
        model_class,
        expectation,
    ):
        """
        Test saving and loading a model with various observation models and regularizers.
        Ensure all parameters are preserved.
        """

        if (
            regularizer == "Lasso"
            or regularizer == "GroupLasso"
            and solver_name not in ["ProximalGradient", "SVRG", "ProxSVRG"]
        ):
            pytest.skip(
                f"Skipping {solver_name} for Lasso type regularizer; not an approximate solver."
            )

        model = model_class(
            observation_model=obs_model,
            solver_name=solver_name,
            regularizer=regularizer,
            regularizer_strength=2.0,
        )

        initial_params = model.get_params()
        # set fit states, plus one attribute per extra parameter of the observation model
        fit_state_attrs = {
            **fit_state_attrs,
            **{k + "_": 2.0 for k in model.observation_model.extra_params},
        }
        for key, val in fit_state_attrs.items():
            setattr(model, key, val)
            initial_params[key] = val

        # Save
        save_path = tmp_path / "test_model.npz"
        model.save_params(save_path)

        # Load
        with expectation:
            loaded_model = nmo.load_model(save_path, mapping_dict=mapping_dict)
            loaded_params = loaded_model.get_params()
            fit_state = loaded_model._get_fit_state()
            fit_state.pop("solver_state_")
            fit_state.pop("stochastic_fit_summary_")
            loaded_params.update(fit_state)
            # a remapped observation model brings its own extra-parameter attributes, unset
            for k in loaded_model.observation_model.extra_params:
                initial_params.setdefault(k + "_", None)

            # Assert matching keys and values
            assert initial_params.keys() == loaded_params.keys(), (
                "Parameter keys mismatch after load."
            )

            unexpected_keys = set(mapping_dict) - set(initial_params)
            raise_exception = bool(unexpected_keys)
            if raise_exception:
                with pytest.raises(
                    ValueError, match="mapping_dict contains unexpected keys"
                ):
                    raise ValueError(
                        f"mapping_dict contains unexpected keys: {unexpected_keys}"
                    )

            for key in initial_params:
                init_val = initial_params[key]
                load_val = loaded_params[key]

                if key == "observation_model__inverse_link_function":
                    if "observation_model" in mapping_dict:
                        continue
                if key in mapping_dict:
                    if key == "observation_model":
                        if isinstance(mapping_dict[key], str):
                            mapping_obs = instantiate_observation_model(
                                mapping_dict[key]
                            )
                        else:
                            mapping_obs = mapping_dict[key]
                        assert _get_name(mapping_obs) == _get_name(load_val), (
                            f"{key} observation model mismatch: {mapping_dict[key]} != {load_val}"
                        )
                    elif key == "regularizer":
                        if isinstance(mapping_dict[key], str):
                            mapping_reg = instantiate_regularizer(mapping_dict[key])
                        else:
                            mapping_reg = mapping_dict[key]
                        assert _get_name(mapping_reg) == _get_name(load_val), (
                            f"{key} regularizer mismatch: {mapping_dict[key]} != {load_val}"
                        )
                    elif key == "solver_name":
                        assert mapping_dict[key] == load_val, (
                            f"{key} solver name mismatch: {mapping_dict[key]} != {load_val}"
                        )
                    elif key == "regularizer_strength":
                        assert mapping_dict[key] == load_val, (
                            f"{key} regularizer strength mismatch: {mapping_dict[key]} != {load_val}"
                        )
                    continue

            if isinstance(init_val, (int, float, str, type(None))):
                assert init_val == load_val, f"{key} mismatch: {init_val} != {load_val}"

            elif isinstance(init_val, dict):
                assert init_val == load_val, (
                    f"{key} dict mismatch: {init_val} != {load_val}"
                )

            elif isinstance(init_val, (np.ndarray, jnp.ndarray)):
                assert np.allclose(np.array(init_val), np.array(load_val)), (
                    f"{key} array mismatch"
                )

            elif isinstance(init_val, Callable):
                assert _get_name(init_val) == _get_name(load_val), (
                    f"{key} function mismatch: {_get_name(init_val)} != {_get_name(load_val)}"
                )

    def test_save_and_load_nested_class(
        self, nested_regularizer, tmp_path, glm_class_type
    ):
        """Test that save and load works with nested classes."""
        model = nmo.glm.GLM(regularizer=nested_regularizer, regularizer_strength=1.0)
        save_path = tmp_path / "test_model.npz"
        model.save_params(save_path)

        mapping_dict = {
            "regularizer": nested_regularizer.__class__,
            "regularizer__func": jnp.exp,
        }
        with pytest.warns(UserWarning, match="The following keys have been replaced"):
            loaded_model = nmo.load_model(save_path, mapping_dict=mapping_dict)

        assert isinstance(loaded_model.regularizer, nested_regularizer.__class__)
        assert isinstance(
            loaded_model.regularizer.sub_regularizer,
            nested_regularizer.sub_regularizer.__class__,
        )
        assert loaded_model.regularizer.func == mapping_dict["regularizer__func"]

        # change mapping
        mapping_dict = {
            "regularizer": nested_regularizer.__class__,
            "regularizer__sub_regularizer": nmo.regularizer.Ridge,
            "regularizer__func": lambda x: x**2,
        }
        with pytest.warns(UserWarning, match="The following keys have been replaced"):
            loaded_model = nmo.load_model(save_path, mapping_dict=mapping_dict)
        assert isinstance(loaded_model.regularizer, nested_regularizer.__class__)
        assert isinstance(
            loaded_model.regularizer.sub_regularizer, nmo.regularizer.Ridge
        )
        assert loaded_model.regularizer.func == mapping_dict["regularizer__func"]

    @pytest.mark.parametrize(
        "fitted_glm_type",
        [
            "poissonGLM_fitted_model_instantiation",
            "population_poissonGLM_fitted_model_instantiation",
        ],
    )
    def test_save_and_load_fitted_model(
        self, request, fitted_glm_type, glm_class_type, tmp_path
    ):
        """
        Test saving and loading a fitted model with various observation models and regularizers.
        Ensure all parameters are preserved.
        """
        _, _, fitted_model, _, _ = request.getfixturevalue(fitted_glm_type)

        initial_params = fitted_model.get_params()
        fit_state = fitted_model._get_fit_state()
        fit_state.pop("solver_state_")
        initial_params.update(fit_state)

        # Save
        save_path = tmp_path / "test_model.npz"
        fitted_model.save_params(save_path)

        # Load
        loaded_model = nmo.load_model(save_path)
        loaded_params = loaded_model.get_params()
        fit_state = loaded_model._get_fit_state()
        fit_state.pop("solver_state_")
        loaded_params.update(fit_state)

        # Assert states are close
        for k, v in fit_state.items():
            if v is None:
                assert initial_params[k] is None
            else:
                assert np.allclose(initial_params[k], v), f"{k} mismatch after load."

    @pytest.mark.parametrize(
        "fitted_glm_type",
        [
            "poissonGLM_fitted_model_instantiation",
            "population_poissonGLM_fitted_model_instantiation",
        ],
    )
    @pytest.mark.parametrize(
        "param_name, param_value, expectation",
        [
            # Replace observation model class name  with a string
            (
                "observation_model::class",
                "InvalidObservations",
                pytest.raises(
                    ValueError, match="The class '[A-z]+' is not a native NeMoS"
                ),
            ),
            # Full path string
            (
                "observation_model::class",
                "nemos.observation_models.InvalidObservations",
                pytest.raises(
                    ValueError, match="The class '[A-z]+' is not a native NeMoS"
                ),
            ),
            # Replace observation model class name  with an instance
            (
                "observation_model::class",
                nmo.observation_models.GammaObservations(),
                pytest.raises(
                    ValueError,
                    match="Object arrays cannot be loaded when allow_pickle=False",
                ),
            ),
            # Replace observation model class name with class
            (
                "observation_model::class",
                nmo.observation_models.GammaObservations,
                pytest.raises(
                    ValueError,
                    match="Object arrays cannot be loaded when allow_pickle=False",
                ),
            ),
            # Replace link function with another callable
            (
                "observation_model::params::inverse_link_function",
                np.exp,
                pytest.raises(
                    ValueError,
                    match="Object arrays cannot be loaded when allow_pickle=False",
                ),
            ),
            # Unexpected dtype for class name
            (
                "dict::regularizer::item::class",
                1,
                pytest.raises(
                    ValueError, match="Parameter ``regularizer`` cannot be initialized"
                ),
            ),
            # Invalid fit parameter
            (
                "scales_",  # wrong name for the params
                1,
                pytest.raises(ValueError, match="Unrecognized attribute 'scales_'"),
            ),
        ],
    )
    def test_modified_saved_file_raises(
        self,
        param_name,
        param_value,
        expectation,
        glm_class_type,
        fitted_glm_type,
        request,
        tmp_path,
    ):
        _, _, fitted_model, _, _ = request.getfixturevalue(fitted_glm_type)
        save_path = tmp_path / "test_model.npz"
        fitted_model.save_params(save_path)
        # load and edit
        data = np.load(save_path, allow_pickle=True)
        load_data = dict((k, v) for k, v in data.items())
        load_data[param_name] = param_value
        np.savez(save_path, **load_data, allow_pickle=True)

        with expectation:
            nmo.load_model(save_path)

    @pytest.mark.parametrize(
        "fitted_glm_type",
        [
            "poissonGLM_fitted_model_instantiation",
            "population_poissonGLM_fitted_model_instantiation",
        ],
    )
    def test_key_suggestions(self, fitted_glm_type, request, glm_class_type, tmp_path):
        _, _, fitted_model, _, _ = request.getfixturevalue(fitted_glm_type)
        save_path = tmp_path / "test_model.npz"
        fitted_model.save_params(save_path)

        invalid_mapping = {
            "regulsriaer": nmo.regularizer.Ridge,
            "observatino_mdels": nmo.observation_models.GammaObservations,
            "inv_link_function": jax.numpy.exp,
            "total_nonsense": jax.numpy.exp,
        }
        match = (
            r"The following keys in your mapping do not match any parameters in the loaded model:\n\n"
            r"\t- 'inv_link_function', did you mean 'inverse_link_function'\?\n"
            r"\t- 'observatino_mdels', did you mean 'observation_model'\?\n"
            r"\t- 'regulsriaer', did you mean 'regularizer'\?\n"
            r"\t- 'total_nonsense'\n\n"
            r"Please double-check your mapping dictionary\."
        )

        with pytest.raises(ValueError, match=match):
            nmo.load_model(save_path, mapping_dict=invalid_mapping)

        with pytest.raises(ValueError, match=match):
            nmo.load_model(save_path, mapping_dict=invalid_mapping)


class _TwoLeafModule(eqx.Module):
    a: jnp.ndarray
    b: jnp.ndarray


# Factories that build a two-leaf pytree X given n_samples. Used to parametrize
# coef-structure tests over different pytree types.
_PYTREE_X_FACTORIES = [
    pytest.param(
        lambda n: {"a": jnp.ones((n, 1)), "b": jnp.ones((n, 1))},
        id="dict",
    ),
    pytest.param(
        lambda n: _TwoLeafModule(a=jnp.ones((n, 1)), b=jnp.ones((n, 1))),
        id="eqx_module",
    ),
    pytest.param(
        lambda n: {"a": [jnp.ones((n, 1))], "b": jnp.ones((n, 1))},
        id="dict_list",
    ),
]


class TestNormalizeUserParams:
    """Unit tests for ``GLM._normalize_user_params`` (the ``fit_intercept=False`` path)."""

    @pytest.mark.filterwarnings("error::UserWarning")
    def test_fit_intercept_true_is_passthrough(self, poissonGLM_model_instantiation):
        """With ``fit_intercept=True`` the user params are returned unchanged."""
        X, y, model, true_params, _ = poissonGLM_model_instantiation
        model.fit_intercept = True
        init_params = {"coef": true_params.coef, "intercept": true_params.intercept}
        assert model._normalize_user_params(init_params, X, y) is init_params

    @pytest.mark.filterwarnings("error::UserWarning")
    @pytest.mark.parametrize(
        "supply_intercept, expectation",
        [
            (False, does_not_raise()),
            (True, pytest.warns(UserWarning, match="fit_intercept=False")),
        ],
    )
    def test_fit_intercept_false_fills_intercept_with_zeros(
        self, poissonGLM_model_instantiation, supply_intercept, expectation
    ):
        """With ``fit_intercept=False`` the intercept is filled with zeros and the
        coefficients are left untouched. Omitting the intercept (``None``) is accepted
        quietly; supplying one raises a ``UserWarning`` and the value is ignored."""
        X, y, model, true_params, _ = poissonGLM_model_instantiation
        model.fit_intercept = False
        intercept = true_params.intercept + 5.0 if supply_intercept else None

        with expectation:
            norm_params = model._normalize_user_params(
                {"coef": true_params.coef, "intercept": intercept},
                X.astype(np.float32),
                y.astype(np.float32),
            )

        np.testing.assert_array_equal(norm_params["coef"], true_params.coef)
        np.testing.assert_array_equal(
            norm_params["intercept"], jnp.zeros_like(true_params.intercept)
        )


@pytest.mark.parametrize(
    "glm_class",
    [
        nmo.glm.GLM,
        nmo.glm.PopulationGLM,
        nmo.glm.ClassifierGLM,
        nmo.glm.ClassifierPopulationGLM,
    ],
)
class TestFitInterceptProperty:
    """Tests for the ``GLM.fit_intercept`` property: getter, bool coercion, the
    active-parameter partition it drives, and the solver-invalidation-on-flip
    contract."""

    @pytest.mark.parametrize(
        "value, expected",
        [(True, True), (False, False), (1, True), (0, False), ("x", True), ("", False)],
    )
    def test_value_is_coerced_to_bool(self, glm_class, value, expected):
        model = glm_class()
        model.fit_intercept = value
        assert model.fit_intercept is expected

    @pytest.mark.parametrize("value", [True, False])
    def test_partition_tracks_fit_intercept(self, glm_class, value):
        """coef is always active; the intercept is active iff ``fit_intercept``."""
        model = glm_class()
        model.fit_intercept = value
        params = nmo.glm.params.GLMParams(
            coef=jnp.array([1.0, 2.0, 3.0]), intercept=jnp.array([5.0])
        )
        active, frozen = model._partition_active(params)
        np.testing.assert_array_equal(active.coef, params.coef)
        assert frozen.coef is None
        if value:
            np.testing.assert_array_equal(active.intercept, params.intercept)
            assert frozen.intercept is None
        else:
            assert active.intercept is None
            np.testing.assert_array_equal(frozen.intercept, params.intercept)

    def test_invalidates_solver_only_on_flip(self, glm_class, monkeypatch):
        """``_invalidate_solver`` runs only when the flag actually changes value,
        not when it is re-assigned the same value."""
        model = glm_class()  # constructed with the default fit_intercept=True
        spy = MagicMock(wraps=model._invalidate_solver)
        monkeypatch.setattr(model, "_invalidate_solver", spy)

        model.fit_intercept = True  # no change
        spy.assert_not_called()

        model.fit_intercept = False  # flip
        assert spy.call_count == 1

        model.fit_intercept = False  # no change
        assert spy.call_count == 1

        model.fit_intercept = True  # flip back
        assert spy.call_count == 2


class TestPartitionActive:
    """Tests for ``BaseRegressor._partition_active`` as driven by the GLM."""

    @pytest.fixture
    def params(self):
        return nmo.glm.params.GLMParams(
            coef=jnp.array([1.0, 2.0, 3.0]), intercept=jnp.array([5.0])
        )

    def test_all_active_when_fit_intercept_true(self, params):
        """fit_intercept=True keeps every leaf active; the frozen tree is all-None."""
        model = nmo.glm.GLM()
        model.fit_intercept = True
        active, frozen = model._partition_active(params)
        np.testing.assert_array_equal(active.coef, params.coef)
        np.testing.assert_array_equal(active.intercept, params.intercept)
        assert frozen.coef is None
        assert frozen.intercept is None

    def test_intercept_frozen_when_fit_intercept_false(self, params):
        """fit_intercept=False moves the intercept into the frozen tree and leaves
        the coefficients active."""
        model = nmo.glm.GLM()
        model.fit_intercept = False
        active, frozen = model._partition_active(params)
        np.testing.assert_array_equal(active.coef, params.coef)
        assert active.intercept is None
        assert frozen.coef is None
        np.testing.assert_array_equal(frozen.intercept, params.intercept)

    def test_default_settings_return_full_and_empty(self, params):
        """With the defaults (``_fix_params=None``, ``fit_intercept=True``, neither
        ever assigned) every value stays active and the frozen tree is all-None."""
        model = nmo.glm.GLM()
        active, frozen = model._partition_active(params)
        np.testing.assert_array_equal(active.coef, params.coef)
        np.testing.assert_array_equal(active.intercept, params.intercept)
        assert jax.tree_util.tree_leaves(frozen) == []
        assert frozen.coef is None
        assert frozen.intercept is None


class TestHessianTag:
    """The tag the GLM resolves: its sign from the inverse link, its claims from the
    parameters left active."""

    # One model per observation model, with every link that observation model declares
    # convexity preserving, plus ``None`` for the default it picks itself.
    _DECLARED_LINKS = [
        pytest.param(
            {
                "model": model_name,
                "obs_model": observation_model,
                "simulate": False,
                "init_kwargs": {"inverse_link_function": link},
            },
            id=f"{observation_model}-{'default' if link is None else link.__name__}",
        )
        for model_name in ("GLM", "ClassifierGLM")
        for observation_model in OBSERVATION_PER_MODEL[model_name]
        for link in (
            None,
            *instantiate_observation_model(
                observation_model
            ).glm_convexity_preserving_links,
        )
    ]

    _UNDECLARED_LINK = [
        pytest.param(
            {
                "model": model_name,
                "obs_model": observation_model,
                "simulate": False,
                "init_kwargs": {"inverse_link_function": jnp.square},
            },
            id=observation_model,
        )
        for model_name in ("GLM", "ClassifierGLM")
        for observation_model in OBSERVATION_PER_MODEL[model_name]
    ]

    _CASES = [
        ("none", "UnRegularized", MatrixProperty.POSITIVE_SEMI_DEFINITE),
        ("none", "Ridge", MatrixProperty.POSITIVE_DEFINITE),
        ("coef", "UnRegularized", MatrixProperty.POSITIVE_DEFINITE),
        ("coef", "Ridge", MatrixProperty.POSITIVE_DEFINITE),
        ("intercept", "UnRegularized", MatrixProperty.POSITIVE_SEMI_DEFINITE),
        ("intercept", "Ridge", MatrixProperty.POSITIVE_DEFINITE),
    ]

    def _configure(
        self, model, true_params, freeze, regularizer_name, link, strength=0.1
    ):
        """Pin the leaves named by ``freeze`` at their true values, and set up Newton."""
        model.inverse_link_function = link
        model.regularizer = regularizer_name
        model.regularizer_strength = (
            None if regularizer_name == "UnRegularized" else strength
        )
        model.solver_name = "Newton"
        if freeze == "coef_leaf":
            freeze_first_coef_leaf(model, true_params)
        elif freeze != "none":
            model.fix_params = dict(
                [
                    ("coef", true_params.coef if freeze in ("coef", "both") else None),
                    (
                        "intercept",
                        true_params.intercept
                        if freeze in ("intercept", "both")
                        else None,
                    ),
                ]
            )

    @pytest.mark.parametrize(
        "instantiate_base_regressor_subclass", _DECLARED_LINKS, indirect=True
    )
    def test_declared_link_keeps_the_loss_semidefinite(
        self, instantiate_base_regressor_subclass
    ):
        """Every link an observation model declares leaves the loss semidefinite.

        ``link=None`` is the marker for the observation model's own default, so a default
        swapped for something outside the declared list shows up here rather than as a
        Cholesky solve quietly turning into a least-squares one.
        """
        model = instantiate_base_regressor_subclass.model
        if any(not v.separable for v in model.observation_model.extra_params.values()):
            prop = MatrixProperty.SYMMETRIC
        else:
            prop = MatrixProperty.POSITIVE_SEMI_DEFINITE
        assert model._resolve_hess_property() is prop

    @pytest.mark.parametrize(
        "instantiate_base_regressor_subclass", _UNDECLARED_LINK, indirect=True
    )
    def test_undeclared_link_leaves_the_loss_unsigned(
        self, instantiate_base_regressor_subclass
    ):
        """A link the observation model does not declare carries no sign at all."""
        model = instantiate_base_regressor_subclass.model
        assert model._resolve_hess_property() is MatrixProperty.SYMMETRIC

    @pytest.mark.parametrize(
        "link, convexity_preserving", [(exp, True), (identity, False)]
    )
    @pytest.mark.parametrize("freeze, regularizer_name, signed_property", _CASES)
    def test_property_under_freezing(
        self,
        freeze,
        regularizer_name,
        signed_property,
        link,
        convexity_preserving,
        poissonGLM_model_instantiation,
    ):
        """The tag is definite when the loss and the penalty claim every active leaf.

        The loss claims the intercept, the penalty the coefficients, and a pinned leaf takes
        its claim with it. A link the observation model does not list leaves the loss
        unsigned, which discards the penalty's claims too, so those cells claim nothing.
        """
        X, y, model, true_params, _ = poissonGLM_model_instantiation
        self._configure(model, true_params, freeze, regularizer_name, link)

        model.initialize_optimizer_and_state(model.initialize_params(X, y), X, y)

        expected = signed_property if convexity_preserving else MatrixProperty.SYMMETRIC
        assert model._solver.direction.hessian_tag.property is expected

    @pytest.mark.parametrize(
        "link, convexity_preserving", [(exp, True), (identity, False)]
    )
    @pytest.mark.parametrize(
        "regularizer_name, signed_property",
        [
            ("UnRegularized", MatrixProperty.POSITIVE_SEMI_DEFINITE),
            ("Ridge", MatrixProperty.POSITIVE_DEFINITE),
        ],
    )
    def test_property_with_one_coef_leaf_pinned(
        self,
        regularizer_name,
        signed_property,
        link,
        convexity_preserving,
        poissonGLM_model_instantiation_pytree,
    ):
        """Pinning one ``coef`` leaf drops that leaf's claim and no other.

        The leaves still being fitted need a claimant of their own, so the property is the
        one of the nothing-pinned case rather than of the whole-``coef`` one: only a
        ``coef`` with every leaf pinned leaves the intercept alone to cover the tree.
        """
        X, y, model, true_params, _ = poissonGLM_model_instantiation_pytree
        self._configure(model, true_params, "coef_leaf", regularizer_name, link)

        model.initialize_optimizer_and_state(model.initialize_params(X, y), X, y)

        expected = signed_property if convexity_preserving else MatrixProperty.SYMMETRIC
        assert model._solver.direction.hessian_tag.property is expected

    def test_tag_follows_a_regularizer_change(self, poissonGLM_model_instantiation):
        """Changing the regularizer drops the solver, so the next tag is the new one's."""
        X, y, model, true_params, _ = poissonGLM_model_instantiation
        self._configure(model, true_params, "none", "Ridge", exp)
        params = model.initialize_params(X, y)

        model.initialize_optimizer_and_state(params, X, y)
        assert (
            model._solver.direction.hessian_tag.property
            is MatrixProperty.POSITIVE_DEFINITE
        )

        model.regularizer = "UnRegularized"
        model.regularizer_strength = None
        model.initialize_optimizer_and_state(params, X, y)
        assert (
            model._solver.direction.hessian_tag.property
            is MatrixProperty.POSITIVE_SEMI_DEFINITE
        )

    def test_zero_strength_claims_nothing(self, poissonGLM_model_instantiation):
        """A Ridge strength of zero curves no leaf, leaving the same tag as no penalty."""
        X, y, model, true_params, _ = poissonGLM_model_instantiation
        self._configure(model, true_params, "none", "Ridge", exp, strength=0.0)

        model.initialize_optimizer_and_state(model.initialize_params(X, y), X, y)

        assert (
            model._solver.direction.hessian_tag.property
            is MatrixProperty.POSITIVE_SEMI_DEFINITE
        )

    @pytest.mark.parametrize("regularizer_name", ["UnRegularized", "Ridge"])
    def test_no_tag_when_every_parameter_is_pinned(
        self, regularizer_name, poissonGLM_model_instantiation
    ):
        """With nothing left to optimize the model installs ``NoOpSolver``, which has no tag."""
        X, y, model, true_params, _ = poissonGLM_model_instantiation
        self._configure(model, true_params, "both", regularizer_name, exp)

        with pytest.warns(UserWarning, match="Every parameter is fixed"):
            model.initialize_optimizer_and_state(model.initialize_params(X, y), X, y)

        assert isinstance(model._solver, NoOpSolver)
        assert not hasattr(model._solver, "direction")


@pytest.mark.parametrize(
    "model_fixture",
    ["poissonGLM_model_instantiation", "population_poissonGLM_model_instantiation"],
)
class TestFitInterceptIterative:
    """``initialize_optimizer_and_state`` + ``update`` with a frozen intercept."""

    @pytest.mark.parametrize("n_updates", [1, 5])
    def test_update_keeps_intercept_zero(self, model_fixture, request, n_updates):
        """With ``fit_intercept=False`` the intercept stays exactly zero across one
        or more update steps, while the coefficients are updated."""
        X, y, model, true_params, _ = request.getfixturevalue(model_fixture)
        model.fit_intercept = False
        coef0 = model.initialize_params(X, y)["coef"]
        # omit the frozen intercept on setup (the sanctioned input); no warning
        state = model.initialize_optimizer_and_state(
            {"coef": coef0, "intercept": None}, X, y
        )

        params = {"coef": coef0, "intercept": None}
        for _ in range(n_updates):
            params, state = model.update(params, state, X, y)

        np.testing.assert_array_equal(
            model.intercept_, jnp.zeros_like(true_params.intercept)
        )
        assert not np.allclose(model.coef_, coef0)

    def test_flip_after_initialize_then_update_raises(self, model_fixture, request):
        """Flipping ``fit_intercept`` after initializing the optimizer invalidates the
        solver, so a subsequent update raises instead of using the stale solver."""
        X, y, model, true_params, _ = request.getfixturevalue(model_fixture)
        model.fit_intercept = False
        coef0 = model.initialize_params(X, y)["coef"]
        state = model.initialize_optimizer_and_state(
            {"coef": coef0, "intercept": None}, X, y
        )

        model.fit_intercept = True  # flip -> invalidates the solver

        with pytest.raises(RuntimeError, match="invalid state"):
            model.update({"coef": coef0, "intercept": None}, state, X, y)


@pytest.mark.parametrize("glm_type", ["", "population_"])
@pytest.mark.parametrize(
    "model_instantiation",
    [
        "gaussianGLM_model_instantiation",
        "poissonGLM_model_instantiation",
        "gammaGLM_model_instantiation",
        "bernoulliGLM_model_instantiation",
        "negativeBinomialGLM_model_instantiation",
        "classifierGLM_model_instantiation",
    ],
)
class TestGLMObservationModel:
    """
    Shared unit tests of the GLM class that do depend on observation model.
    i.e. tests that directly depend on observation model methods (e.g. model.fit, model.score, model.update),
    and tests that inspect the output when observation model methods are called.

    For new observation models, add it in the class parameterization above, and add cases for the fixtures below.
    """

    ########################################################
    # Observation model specific fixtures for shared tests #
    ########################################################
    @pytest.fixture
    def ll_scipy_stats(self, model_instantiation):
        """
        Fixture for test_loglikelihood_against_scipy_stats
        """
        if "poisson" in model_instantiation:

            def ll(y, mean_firing):
                return jax.scipy.stats.poisson.logpmf(y, mean_firing).mean()

        elif "gamma" in model_instantiation:

            def ll(y, mean_firing, scale):
                if y.ndim == 1:
                    norm = y.shape[0]
                elif y.ndim == 2:
                    norm = y.shape[0] * y.shape[1]
                return sm.families.Gamma().loglike(y, mean_firing, scale=scale) / norm

        elif "bernoulli" in model_instantiation:

            def ll(y, mean_firing):
                return jax.scipy.stats.bernoulli.logpmf(y, mean_firing).mean()

        elif "negativeBinomial" in model_instantiation:

            def ll(y, mean_firing):
                if y.ndim == 1:
                    norm = y.shape[0]
                elif y.ndim == 2:
                    norm = y.shape[0] * y.shape[1]
                return (
                    sm.families.NegativeBinomial(alpha=2.0).loglike(y, mean_firing)
                    / norm
                )

        elif "gaussian" in model_instantiation:

            def ll(y, mean_firing, scale):
                if y.ndim == 1:
                    norm = y.shape[0]
                elif y.ndim == 2:
                    norm = y.shape[0] * y.shape[1]
                return (
                    sm.families.Gaussian().loglike(y, mean_firing, scale=scale) / norm
                )

        elif "classifier" in model_instantiation:

            def ll(y, log_proba):
                proba = jnp.exp(log_proba)
                proba = proba.reshape(-1, proba.shape[-1])
                y = y.reshape(-1)
                res = np.array(
                    [
                        sts.multinomial(1, pi).logpmf(
                            jax.nn.one_hot(yi, proba.shape[-1])
                        )
                        for pi, yi in zip(proba, y)
                    ]
                ).sum()
                res /= y.shape[0]
                return res

        else:
            raise ValueError("Unknown model instantiation")
        return ll

    @staticmethod
    def _make_sklearn_model(model_instantiation, fit_intercept):
        """Build the matching unregularized sklearn estimator.

        ``fit_intercept`` toggles whether sklearn estimates the bias, mirroring
        nemos ``GLM(fit_intercept=...)``. Returns ``None`` when no sklearn
        counterpart exists (negative-binomial).
        """
        if "poisson" in model_instantiation:
            return PoissonRegressor(fit_intercept=fit_intercept, tol=10**-12, alpha=0.0)

        elif "gamma" in model_instantiation:
            return GammaRegressor(fit_intercept=fit_intercept, tol=10**-12, alpha=0.0)

        elif "bernoulli" in model_instantiation:
            return LogisticRegression(
                fit_intercept=fit_intercept,
                tol=10**-12,
                C=np.inf,
            )

        elif "negativeBinomial" in model_instantiation:
            return None

        elif "gaussian" in model_instantiation:
            return LinearRegression(fit_intercept=fit_intercept)

        elif "classifier" in model_instantiation:
            # In sklearn 1.5+, multinomial is the default with lbfgs solver
            # Use C=1.0 (Ridge with strength=1.0) for identifiable parameters
            return LogisticRegression(
                fit_intercept=fit_intercept,
                tol=10**-12,
                C=1.0,
                solver="lbfgs",
                max_iter=1000,
            )

        else:
            raise ValueError("Unknown model instantiation")

    @pytest.fixture
    def sklearn_model(self, model_instantiation):
        """
        Fixture for test_glm_fit_matches_sklearn
        """
        return self._make_sklearn_model(model_instantiation, fit_intercept=True)

    @pytest.fixture
    def sklearn_model_no_intercept(self, model_instantiation):
        """
        Fixture for test_fit_intercept_false_matches_sklearn
        """
        return self._make_sklearn_model(model_instantiation, fit_intercept=False)

    @pytest.fixture
    def obs_has_defaults(self, model_instantiation):
        """
        Fixture for test_optimize_solver_params
        """
        if "poisson" in model_instantiation:
            return True

        elif "gamma" in model_instantiation:
            return False

        elif "bernoulli" in model_instantiation:
            return False

        elif "negativeBinomial" in model_instantiation:
            return False

        elif "gaussian" in model_instantiation:
            return False

        elif "classifier" in model_instantiation:
            return False

        else:
            raise ValueError("Unknown model instantiation")

    @pytest.fixture
    def model_repr(self, glm_type, model_instantiation):
        """
        Fixture for test_repr_out
        """
        # These repr models are all UnRegularized, whose default solver is LBFGS
        # (GLMs only override the default to Newton for Ridge).
        default_solver_name = nmo.solvers.get_solver(
            nmo.regularizer.UnRegularized().default_solver
        ).algo_name
        lbfgs_solver_name = nmo.solvers.get_solver("LBFGS").algo_name
        if "poisson" in model_instantiation:
            observation_model = "PoissonObservations()"
            inverse_link_function = "exp"
            solver_name = default_solver_name
        elif "gamma" in model_instantiation:
            observation_model = "GammaObservations()"
            inverse_link_function = "one_over_x"
            solver_name = default_solver_name
        elif "bernoulli" in model_instantiation:
            observation_model = "BernoulliObservations()"
            inverse_link_function = "logistic"
            solver_name = default_solver_name
        elif "negativeBinomial" in model_instantiation:
            observation_model = "NegativeBinomialObservations()"
            inverse_link_function = "exp"
            solver_name = lbfgs_solver_name
        elif "gaussian" in model_instantiation:
            observation_model = "GaussianObservations()"
            inverse_link_function = "identity"
            solver_name = lbfgs_solver_name
        elif "classifier" in model_instantiation:
            observation_model = None
            inverse_link_function = "log_softmax"
            n_classes = 3
            solver_name = default_solver_name
        else:
            raise ValueError("Unknown model instantiation")

        class_name = "PopulationGLM" if is_population_glm_type(glm_type) else "GLM"
        if "classifier" in model_instantiation:
            class_name = "Classifier" + class_name
            # the fixture declares the labels, so the repr shows them
            second_line = f"    classes={list(range(n_classes))},\n"
        else:
            second_line = f"    observation_model={observation_model},\n"

        return (
            f"{class_name}(\n"
            f"{second_line}"
            f"    inverse_link_function={inverse_link_function},\n"
            "    regularizer=UnRegularized(),\n"
            "    fit_intercept=True,\n"
            f"    solver_name='{solver_name}'\n"
            ")"
        )

    #######################
    # Test initialization #
    #######################
    @pytest.mark.parametrize(
        "X, y",
        [
            (jnp.ones((2, 4)), jnp.ones((2,))),
            (jnp.zeros((2, 4)), jnp.ones((2,))),
        ],
    )
    def test_parameter_initialization(
        self, X, y, request, glm_type, model_instantiation
    ):
        _, _, model, _, _ = request.getfixturevalue(glm_type + model_instantiation)

        # right now default initialization is specific to poissonGLMs and will fail for the others
        # TODO: this test will need to be updated once we move parameter initialization to be observation model specific
        if is_population_glm_type(glm_type):
            y = np.tile(y[:, None], (1, 3))

        if "poisson" in model_instantiation:
            params = model._model_specific_initialization(X, y)

            if is_population_glm_type(glm_type):
                assert params.coef.shape == (X.shape[1], y.shape[1])
                assert params.intercept.shape == (y.shape[1],)
            else:
                assert params.coef.shape == (X.shape[1],)
                assert params.intercept.shape == (1,)
        else:
            return

    @pytest.mark.requires_x64
    @pytest.mark.solver_related
    @pytest.mark.filterwarnings("ignore:The fit did not converge:RuntimeWarning")
    def test_fit_pytree_equivalence(self, request, glm_type, model_instantiation):
        """Check that the glm fit with pytree learns the same parameters."""
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        X_tree, _, model_tree, true_params_tree, _ = request.getfixturevalue(
            glm_type + model_instantiation + "_pytree"
        )
        # fit both models
        model.solver_kwargs.update(dict(tol=1e-12, maxiter=10**5))
        model_tree.solver_kwargs.update(dict(tol=1e-12, maxiter=10**5))
        extra = (
            {"dispersion": jnp.ones_like(true_params.intercept)}
            if "dispersion" in model.observation_model.extra_params
            else {}
        )
        model.fix_params = extra
        model_tree.fix_params = extra
        model.fit(
            X,
            y,
            init_params={
                "coef": true_params.coef,
                "intercept": true_params.intercept,
                **extra,
            },
        )
        model_tree.fit(
            X_tree,
            y,
            init_params={
                "coef": true_params_tree.coef,
                "intercept": true_params_tree.intercept,
                **extra,
            },
        )

        # get the flat parameters
        flat_coef = np.concatenate(jax.tree_util.tree_leaves(model_tree.coef_), axis=0)

        # assert equivalence of solutions
        assert np.allclose(model.coef_, flat_coef)
        assert np.allclose(model.intercept_, model_tree.intercept_)
        assert np.allclose(model.score(X, y), model_tree.score(X_tree, y))
        assert np.allclose(model.predict(X), model_tree.predict(X_tree))
        for k in model.observation_model.extra_params:
            assert np.allclose(getattr(model, k + "_"), getattr(model_tree, k + "_"))

    ####################
    # Test model.score #
    ####################
    @pytest.mark.parametrize(
        "score_type, expectation",
        [
            ("pseudo-r2-McFadden", does_not_raise()),
            ("pseudo-r2-Cohen", does_not_raise()),
            ("log-likelihood", does_not_raise()),
            (
                "not-implemented",
                pytest.raises(
                    NotImplementedError,
                    match="Scoring method not-implemented not implemented",
                ),
            ),
        ],
    )
    def test_score_type_r2(
        self, score_type, expectation, request, glm_type, model_instantiation
    ):
        """
        Test the `score` method for unsupported scoring types.
        Ensure only valid score types are used.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        model.dispersion_ = jnp.ones_like(true_params.intercept)
        with expectation:
            model.score(X, y, score_type=score_type)

    @pytest.mark.requires_x64
    def test_loglikelihood_against_scipy_stats(
        self, request, glm_type, model_instantiation, ll_scipy_stats
    ):
        """
        Compare the model's log-likelihood computation against `jax.scipy`.
        Ensure consistent and correct calculations.
        """

        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        # set model coeff
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        model.dispersion_ = 2.0 * jnp.ones_like(true_params.intercept)
        if is_population_model(model):
            model._feature_mask = initialize_feature_mask_for_population_glm(
                X, y.shape[1], coef=true_params.coef
            )
        # get the rate
        mean_firing = getattr(model, "predict_proba", model.predict)(X)
        # compute the log-likelihood using jax.scipy
        if "gamma" in model_instantiation or "gaussian" in model_instantiation:
            mean_ll_jax = ll_scipy_stats(y, mean_firing, model.scale_)
        else:
            mean_ll_jax = ll_scipy_stats(y, mean_firing)

        model_ll = model.score(X, y, score_type="log-likelihood")
        if not np.allclose(mean_ll_jax, model_ll):
            raise ValueError(
                f"Log-likelihood of {glm_type + model_instantiation} does not match "
                "that of jax.scipy!"
            )

    # methods_with_extras: conftest.py fixture listing all obs model public methods with
    # extra parameters
    def test_obs_model_is_called_with_explicit_extra_parameters(
        self, monkeypatch, request, glm_type, model_instantiation, methods_with_extras
    ):
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        if len(model.observation_model.extra_params) == 0:
            pytest.skip(f"No extra parameters for {model.observation_model}")

        # patch methods
        def wrapper(orig, sign, *args, **kwargs):
            bound = sign.bind(*args, **kwargs)
            bound.apply_defaults()
            if any(
                bound.arguments[k] is None for k in model.observation_model.extra_params
            ):
                invalid = [
                    k
                    for k in model.observation_model.extra_params
                    if bound.arguments[k] is None
                ]
                raise ValueError(
                    f"Parameter(s) {invalid} was left at its default (None) for method "
                    f"``{orig.__name__}`` of {model.observation_model}"
                )

            return orig(*args, **kwargs)

        for method_name in methods_with_extras:
            if (
                method_name == "estimate_scale"
                and "scale" in model.observation_model.extra_params
            ):
                continue
            original = getattr(model.observation_model, method_name)
            sig = inspect.signature(original)
            wrap = functools.partial(wrapper, original, sig)
            monkeypatch.setattr(model.observation_model, method_name, wrap)

        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        model.dispersion_ = 2.0 * jnp.ones_like(true_params.intercept)
        model.scale_ = 0.9 * jnp.ones_like(true_params.intercept)

        # set up in stochastic fits
        model.solver_name = "GradientDescent[optimistix]"
        model.solver_kwargs = {"stepsize": 0.001, "acceleration": False, "maxiter": 1}
        pars = model.initialize_params(X, y)
        state = model.initialize_optimizer_and_state(pars, X, y)
        non_default_kwargs = {
            "data": ArrayDataLoader(X, y, batch_size=100),
            "X": X,
            "y": y,
            "random_key": jax.random.PRNGKey(0),
            "feedforward_input": X,
            "params": pars,
            "init_params": pars,
            "opt_state": state,
        }
        methods = public_callers_of(
            model.__class__,
            attr_name="_observation_model",
            target_methods=methods_with_extras,
        )
        for k, v in public_callers_of(
            model.__class__,
            attr_name="observation_model",
            target_methods=methods_with_extras,
        ).items():
            methods[k].union(v)

        for meth in methods:
            method = getattr(model, meth)
            # fit_stochastic drop scales (cannot estimate), reset
            model.scale_ = 3 * jnp.ones_like(true_params.intercept)
            sig = inspect.signature(method, eval_str=True)
            literal_params = {}
            non_defaults = []
            for key, val in sig.parameters.items():
                ann = val.annotation
                if typing.get_origin(ann) is typing.Literal:
                    literal_params[key] = [a for a in typing.get_args(ann)]
                elif val.default is inspect.Parameter.empty:
                    non_defaults.append(key)

            filter_kwargs = {
                k: v for k, v in non_default_kwargs.items() if k in non_defaults
            }
            literal_names = [k for k in literal_params.keys()]
            for literal_vals in itertools.product(*literal_params.values()):
                kwargs = {
                    **filter_kwargs,
                    **{n: v for n, v in zip(literal_names, literal_vals)},
                }
                method(**kwargs)

    def test_fit_intercept_false_work_with_partial_params(
        self, request, glm_type, model_instantiation
    ):
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        if isinstance(
            model.observation_model, nmo.observation_models.GammaObservations
        ):
            model.inverse_link_function = jnp.exp
        methods = [
            "initialize_optimizer_and_state",
            "fit",
            "stochastic_fit",
            "compute_loss",
        ]
        params = model.initialize_params(X, y)
        params.pop("intercept")
        model.fit_intercept = False
        kwargs = {
            "X": X,
            "y": y,
            "data": ArrayDataLoader(X, y, batch_size=100),
            "params": params,
            "init_params": params,
        }
        # set up in stochastic fits
        model.solver_name = "GradientDescent[optimistix]"
        model.solver_kwargs = {"stepsize": 0.001, "acceleration": False, "maxiter": 1}
        for meth in methods:
            method = getattr(model, meth)
            keys = inspect.signature(method).parameters.keys()
            filter_kwargs = {k: v for k, v in kwargs.items() if k in keys}
            try:
                method(**filter_kwargs)
            except Exception as e:
                raise ValueError(f"``{meth}`` raised exception. Model:\n{model}") from e

    #####################
    # Test model.update #
    #####################
    @pytest.mark.parametrize("batch_size", [1, 10])
    @pytest.mark.solver_related
    def test_update_params_stored(
        self, batch_size, request, glm_type, model_instantiation
    ):
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        if "dispersion" not in model.observation_model.extra_params:
            return
        params = model.initialize_params(X, y)
        state = model.initialize_optimizer_and_state(params, X, y)
        assert model.coef_ is None
        assert model.intercept_ is None
        assert model.dispersion_ is None
        _, _ = model.update(params, state, X[:batch_size], y[:batch_size])
        assert model.coef_ is not None
        assert model.intercept_ is not None
        assert model.dispersion_ is not None

    #######################
    # Test model.simulate #
    #######################
    @pytest.mark.parametrize(
        "input_type, expected_out_type",
        [
            (TsdFrame, Tsd),
            (np.ndarray, jnp.ndarray),
            (jnp.ndarray, jnp.ndarray),
        ],
    )
    def test_simulate_pynapple(
        self, input_type, expected_out_type, request, glm_type, model_instantiation
    ):
        """
        Test that the `simulate` method retturns the expected data type for different allowed inputs.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        model.dispersion_ = jnp.ones_like(true_params.intercept)
        if is_population_model(model):
            model._feature_mask = initialize_feature_mask_for_population_glm(
                X, y.shape[1], coef=true_params.coef
            )
        if input_type == TsdFrame:
            X = TsdFrame(t=np.arange(X.shape[0]), d=X)
        count, rate = model.simulate(
            random_key=jax.random.key(123),
            feedforward_input=X,
        )
        if is_population_model(model) and (expected_out_type == Tsd):
            assert isinstance(count, TsdFrame)
            # For classifier population models, rate has shape (n_samples, n_neurons, n_classes)
            if is_classifier_model(model):
                from pynapple.core.time_series import TsdTensor

                assert isinstance(rate, TsdTensor)
            else:
                assert isinstance(rate, TsdFrame)
        elif is_classifier_model(model) and (expected_out_type == Tsd):
            # For classifier single neuron, count is Tsd but rate is TsdFrame (n_samples, n_classes)
            assert isinstance(count, expected_out_type)
            assert isinstance(rate, TsdFrame)
        else:
            assert isinstance(count, expected_out_type)
            assert isinstance(rate, expected_out_type)

    def test_simulate_feedforward_glm(self, request, glm_type, model_instantiation):
        """Test that simulate goes through"""
        X, y, model, params, rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model.coef_ = params.coef
        model.intercept_ = params.intercept
        model.scale_ = jnp.ones_like(params.intercept)
        model.dispersion_ = jnp.ones_like(params.intercept)
        if is_population_model(model):
            model._feature_mask = initialize_feature_mask_for_population_glm(
                X, y.shape[1], coef=params.coef
            )
        ysim, ratesim = model.simulate(jax.random.key(123), X)
        # check that the expected dimensionality is returned
        # Classifier models have an extra dimension for categories in ratesim (log-probabilities)
        expected_base_ndim = 1 + (1 if is_population_model(model) else 0)
        assert ysim.ndim == expected_base_ndim
        # ratesim has +1 dimension for classifier models (probabilities per category)
        assert ratesim.ndim == expected_base_ndim + (
            1 if is_classifier_model(model) else 0
        )
        # check that the rates and spikes has the same shape for the first dims
        assert ratesim.shape[0] == ysim.shape[0]
        # check the time point number is that expected (same as the input)
        assert ysim.shape[0] == X.shape[0]

    ########################################
    # Compare with standard implementation #
    ########################################
    @staticmethod
    def _format_sklearn_params(sklearn_model, nemos_model):
        """Format sklearn params for comparison with nemos.

        sklearn LogisticRegression uses shape (n_classes, n_features).
        nemos uses shape (n_features, n_classes).

        Returns coef and intercept in nemos format.
        """
        if is_classifier_model(nemos_model):
            # sklearn: (n_classes, n_features) -> nemos: (n_features, n_classes)
            coef = sklearn_model.coef_.T
            intercept = sklearn_model.intercept_
        else:
            coef, intercept = sklearn_model.coef_, sklearn_model.intercept_

        if isinstance(
            nemos_model.observation_model, nmo.observation_models.BernoulliObservations
        ):
            # Logistic regression of sklearn always returns a 2d array
            coef = np.squeeze(coef)
        return coef, intercept

    @staticmethod
    def _assert_params_match(
        sklearn_coef,
        sklearn_intercept,
        nemos_coef,
        nemos_intercept,
        is_classifier=False,
        atol=1e-6,
    ):
        """Assert that sklearn and nemos parameters match within tolerance."""
        if is_classifier:
            # Softmax parameters are invariant to a common shift across classes.
            sklearn_intercept = sklearn_intercept - np.mean(
                sklearn_intercept, axis=-1, keepdims=True
            )
            nemos_intercept = nemos_intercept - np.mean(
                nemos_intercept, axis=-1, keepdims=True
            )
        np.testing.assert_allclose(sklearn_coef, nemos_coef, atol=atol, rtol=0.0)
        np.testing.assert_allclose(
            sklearn_intercept, nemos_intercept, atol=atol, rtol=0.0
        )

    @staticmethod
    def _assert_loss_match(
        model,
        nemos_coef,
        nemos_intercept,
        X,
        y,
        sklearn_coef,
        sklearn_intercept,
        is_classifier,
        atol=1e-6,
    ):
        """Compare NeMoS' penalized loss at the NeMoS and sklearn solutions."""
        nemos_params = GLMParams(
            coef=nemos_coef,
            intercept=nemos_intercept,
        )
        sklearn_params = GLMParams(
            coef=jnp.asarray(sklearn_coef),
            intercept=jnp.asarray(sklearn_intercept),
        )
        if is_classifier:
            y = model._label_encoder.encode(y, safe=False)
            y = jax.nn.one_hot(y, model.n_classes)
        penalized_loss = model.regularizer.penalized_loss(
            model._compute_loss,
            params=nemos_params,
            strength=model.regularizer_strength,
        )
        nemos_loss = penalized_loss(nemos_params, X, y)
        sklearn_loss = penalized_loss(sklearn_params, X, y)
        np.testing.assert_allclose(
            nemos_loss,
            sklearn_loss,
            atol=atol,
            rtol=0.0,
        )
        ridge = model.regularizer.penalized_loss(
            lambda *args, **kw: 0,
            nemos_params,
            model.regularizer_strength,
        )
        np.testing.assert_allclose(
            ridge(nmo.tree_utils.tree_sub(nemos_params, sklearn_params)),
            0,
            atol=atol,
            rtol=0,
        )

    def _fit_and_compare_to_sklearn(self, model, sklearn_model, X, y, atol=1e-6):
        """Fit ``model`` and ``sklearn_model`` on the same data and assert their
        coefficients and intercepts match within ``atol``.

        Population models are compared neuron-by-neuron, since sklearn fits each
        output independently. When the nemos model has ``fit_intercept=False`` the
        sklearn counterpart is built with ``fit_intercept=False`` too, so both
        intercepts are zero and the comparison still holds.
        """
        model.fit(X, y)
        is_classifier = is_classifier_model(model)
        if is_population_model(model):
            for n in range(y.shape[1]):
                sklearn_model.fit(X, y[:, n])
                sk_coef, sk_intercept = self._format_sklearn_params(
                    sklearn_model, model
                )
                self._assert_loss_match(
                    model,
                    model.coef_[:, n],
                    model.intercept_[n],
                    X,
                    y[:, n],
                    sk_coef,
                    sk_intercept,
                    is_classifier,
                    atol,
                )
                self._assert_params_match(
                    sk_coef,
                    sk_intercept,
                    model.coef_[:, n],
                    model.intercept_[n],
                    is_classifier,
                    atol,
                )
        else:
            sklearn_model.fit(X, y)
            sk_coef, sk_intercept = self._format_sklearn_params(sklearn_model, model)
            self._assert_loss_match(
                model,
                model.coef_,
                model.intercept_,
                X,
                y,
                sk_coef,
                sk_intercept,
                is_classifier,
                atol,
            )
            self._assert_params_match(
                sk_coef,
                sk_intercept,
                model.coef_,
                model.intercept_,
                is_classifier,
                atol,
            )

    @staticmethod
    def _build_matched_model(
        model_obs, model_instantiation, X, solver_name, fit_intercept=True
    ):
        """Reconstruct a nemos model configured to match its sklearn counterpart.

        Uses the ``_get_param_names`` filter so the same call works for GLM,
        PopulationGLM and their classifier variants (which take ``n_classes``
        rather than ``observation_model``). Classifier models get the Ridge
        strength that matches sklearn's ``C=1.0``; other models are unregularized.
        ``fit_intercept`` is forwarded to toggle intercept estimation.
        """
        n_samples = (
            X.shape[0] if not isinstance(X, dict) else list(X.values())[0].shape[0]
        )

        # Classifier models need Ridge regularization for identifiable parameters
        # (over-parameterized model). sklearn uses sum(NLL) + (1/2C)*||w||^2,
        # nemos uses mean(NLL) + strength/2*||w||^2, so strength = 1/(C*n_samples).
        if "classifier" in model_instantiation.lower():
            regularizer = nmo.regularizer.Ridge()
            regularizer_strength = 1.0 / n_samples  # Match sklearn C=1.0
        else:
            regularizer = nmo.regularizer.UnRegularized()
            regularizer_strength = None

        kwargs = dict(
            # an int leaves the labels undeclared, so fit infers them from y
            classes=getattr(model_obs, "n_classes", None),
            regularizer=regularizer,
            regularizer_strength=regularizer_strength,
            observation_model=model_obs.observation_model,
            fit_intercept=fit_intercept,
            solver_name=solver_name,
            solver_kwargs={"tol": 10**-12},
        )
        clean_kwargs = dict(
            (k, p) for k, p in kwargs.items() if k in model_obs._get_param_names()
        )

        model = type(model_obs)(**clean_kwargs)

        # set gamma inverse link function to match sklearn
        if "gamma" in model_instantiation:
            model.inverse_link_function = jnp.exp

        return model

    @pytest.mark.parametrize("solver_name", ["BFGS", "Newton", "ProximalNewton"])
    @pytest.mark.solver_related
    @pytest.mark.requires_x64
    @pytest.mark.filterwarnings("ignore:Setting penalty=None will ignore:UserWarning")
    def test_glm_fit_matches_sklearn(
        self, solver_name, request, glm_type, model_instantiation, sklearn_model
    ):
        """Test that nemos GLM produces the same estimates as sklearn."""
        if sklearn_model is None:
            pytest.skip(f"sklearn model is not available for {model_instantiation}")

        X, y, model_obs, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )

        model = self._build_matched_model(
            model_obs, model_instantiation, X, solver_name
        )
        self._fit_and_compare_to_sklearn(model, sklearn_model, X, y, atol=1e-6)

    @pytest.mark.parametrize("solver_name", ["LBFGS", "Newton", "ProximalNewton"])
    @pytest.mark.solver_related
    @pytest.mark.requires_x64
    @pytest.mark.filterwarnings("ignore:Setting penalty=None will ignore:UserWarning")
    def test_fit_intercept_false_matches_sklearn(
        self,
        solver_name,
        request,
        glm_type,
        model_instantiation,
        sklearn_model_no_intercept,
    ):
        """With ``fit_intercept=False`` the estimated coefficients match an
        sklearn fit that also drops the intercept, and the frozen nemos intercept
        stays exactly zero."""
        if sklearn_model_no_intercept is None:
            pytest.skip(f"sklearn model is not available for {model_instantiation}")

        X, y, model_obs, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )

        model = self._build_matched_model(
            model_obs, model_instantiation, X, solver_name, fit_intercept=False
        )
        self._fit_and_compare_to_sklearn(
            model, sklearn_model_no_intercept, X, y, atol=1e-6
        )
        assert jnp.all(model.intercept_ == 0.0)

    @pytest.mark.parametrize(
        "solver_name", ["GradientDescent", "LBFGS", "Newton", "ProximalNewton"]
    )
    @pytest.mark.solver_related
    @pytest.mark.filterwarnings("ignore:The fit did not converge:RuntimeWarning")
    def test_fit_intercept_false_leaves_intercept_zero(
        self, solver_name, request, glm_type, model_instantiation
    ):
        """Fitting with ``fit_intercept=False`` holds the intercept exactly at
        zero while the coefficients are still estimated (finite and moved off the
        zero-valued leaves)."""
        X, y, model_obs, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )

        model = self._build_matched_model(
            model_obs, model_instantiation, X, solver_name, fit_intercept=False
        )
        model.fit(X, y)

        coef_leaves = jax.tree_util.tree_leaves(model.coef_)
        assert jnp.all(model.intercept_ == 0.0)
        assert all(jnp.all(jnp.isfinite(leaf)) for leaf in coef_leaves)
        assert any(jnp.any(leaf != 0.0) for leaf in coef_leaves)

    @staticmethod
    def _get_expected_par_shape(X, y, model):
        X_flat = jax.tree_util.tree_leaves(X)
        n_features = [x.shape[1] for x in X_flat]
        is_population = is_population_model(model)
        if is_population:
            n_neurons = y.shape[1]
        if is_classifier_model(model):
            n_classes = model.n_classes
            if is_population:
                coef_shape = [(nf, n_neurons, n_classes) for nf in n_features]
                intercept_shape = (n_neurons, n_classes)
            else:
                coef_shape = [(nf, n_classes) for nf in n_features]
                intercept_shape = (n_classes,)
        else:
            if is_population:
                coef_shape = [(nf, n_neurons) for nf in n_features]
                intercept_shape = (n_neurons,)
            else:
                coef_shape = [(nf,) for nf in n_features]
                intercept_shape = (1,)
        return coef_shape, intercept_shape

    @pytest.mark.parametrize(
        "X_shape, y_shape",
        [
            ((10, 2), (10,)),
            ((11, 3), (11,)),
            # pytree X
            ([(10, 3), (10, 2)], (10,)),
        ],
    )
    def test_initialize_params(
        self, request, glm_type, model_instantiation, X_shape, y_shape
    ):
        _, y, model, _, _ = request.getfixturevalue(glm_type + model_instantiation)
        if isinstance(X_shape, tuple):
            X = np.ones(X_shape)
        else:
            X = {f"{k}": np.ones(s) for k, s in enumerate(X_shape)}
        y = y[: y_shape[0]]
        prs = model.initialize_params(X, y)
        coef_shape, intercept_shape = self._get_expected_par_shape(X, y, model)

        if any(
            c.shape != s
            for c, s in zip(jax.tree_util.tree_leaves(prs["coef"]), coef_shape)
        ):
            raise ValueError("Shape mismatch coefficients")
        if prs["intercept"].shape != intercept_shape:
            raise ValueError("Shape mismatch intercepts")

    @pytest.mark.parametrize("pytree_x_factory", _PYTREE_X_FACTORIES)
    def test_coef_tree_structure_after_initialize_params_pytree_x(
        self, pytree_x_factory, request, glm_type, model_instantiation
    ):
        """Coef tree structure matches X structure after initialize_params with pytree X."""
        _, y, model, _, _ = request.getfixturevalue(glm_type + model_instantiation)
        X = pytree_x_factory(y.shape[0])
        params = model.initialize_params(X, y)
        assert jax.tree_util.tree_structure(
            params["coef"]
        ) == jax.tree_util.tree_structure(X)

    @pytest.mark.parametrize("pytree_x_factory", _PYTREE_X_FACTORIES)
    @pytest.mark.solver_related
    def test_coef_tree_structure_after_fit_pytree_x(
        self,
        pytree_x_factory,
        request,
        glm_type,
        model_instantiation,
        mock_glm_optimizer_run,
    ):
        """model.coef_ tree structure matches X structure after fit with pytree X."""
        _, y, model, _, _ = request.getfixturevalue(glm_type + model_instantiation)
        X = pytree_x_factory(y.shape[0])
        model.fit(X, y)
        assert jax.tree_util.tree_structure(
            model.coef_
        ) == jax.tree_util.tree_structure(X)

    @pytest.mark.solver_related
    def test_get_model_params_round_trip(
        self, request, glm_type, model_instantiation, mock_glm_optimizer_run
    ):
        """get_model_params returns the fitted coef_ and intercept_."""
        X, y, model, _, _ = request.getfixturevalue(glm_type + model_instantiation)
        model.fit(X, y)
        assert pytree_map_and_reduce(
            jnp.array_equal,
            all,
            model.get_model_params(),
            {k: getattr(model, k + "_") for k in model._validator.model_param_names},
        )

    @pytest.mark.parametrize("pytree_x_factory", _PYTREE_X_FACTORIES)
    @pytest.mark.solver_related
    def test_get_model_params_round_trip_pytree_x(
        self,
        pytree_x_factory,
        request,
        glm_type,
        model_instantiation,
        mock_glm_optimizer_run,
    ):
        """get_model_params returns the fitted params for pytree-valued coef."""
        _, y, model, _, _ = request.getfixturevalue(glm_type + model_instantiation)
        X = pytree_x_factory(y.shape[0])
        model.fit(X, y)
        assert pytree_map_and_reduce(
            jnp.array_equal,
            all,
            model.get_model_params(),
            {k: getattr(model, k + "_") for k in model._validator.model_param_names},
        )

    @pytest.mark.parametrize(
        "pytree_x_factory, mutate_coef",
        [
            pytest.param(
                lambda n: {"a": jnp.ones((n, 1)), "b": jnp.ones((n, 1))},
                lambda coef: coef.clear(),
                id="dict",
            ),
            pytest.param(
                lambda n: {"a": [jnp.ones((n, 1))], "b": jnp.ones((n, 1))},
                lambda coef: coef["a"].clear(),
                id="dict_list",
            ),
        ],
    )
    @pytest.mark.solver_related
    def test_get_model_params_mutating_returned_containers_does_not_affect_model(
        self,
        pytree_x_factory,
        mutate_coef,
        request,
        glm_type,
        model_instantiation,
        mock_glm_optimizer_run,
    ):
        """Mutating returned mutable containers does not affect model.coef_."""
        _, y, model, _, _ = request.getfixturevalue(glm_type + model_instantiation)
        X = pytree_x_factory(y.shape[0])
        model.fit(X, y)

        prs = model.get_model_params()
        coef = prs["coef"]
        before = deepcopy(model.coef_)

        mutate_coef(coef)

        assert jax.tree_util.tree_structure(
            model.coef_
        ) == jax.tree_util.tree_structure(before)
        assert pytree_map_and_reduce(jnp.array_equal, all, model.coef_, before)

    ######################
    # Optimizer defaults #
    ######################
    @pytest.mark.parametrize("batch_size", [None, 1, 10])
    @pytest.mark.parametrize("stepsize", [None, 0.01])
    @pytest.mark.parametrize(
        "regularizer", ["UnRegularized", "Ridge", "Lasso", "GroupLasso", "ElasticNet"]
    )
    @pytest.mark.parametrize(
        "solver_name, has_defaults",
        [
            ("GradientDescent", False),
            ("LBFGS", False),
            ("ProximalGradient", False),
            ("SVRG", True),
            ("ProxSVRG", True),
        ],
    )
    @pytest.mark.parametrize(
        "inv_link, link_has_defaults",
        [(jax.nn.softplus, True), (jax.numpy.exp, False), (jax.lax.logistic, False)],
    )
    @pytest.mark.solver_related
    def test_optimize_solver_params(
        self,
        batch_size,
        stepsize,
        regularizer,
        solver_name,
        inv_link,
        has_defaults,
        link_has_defaults,
        obs_has_defaults,
        request,
        glm_type,
        model_instantiation,
    ):
        """Test the behavior of `optimize_solver_params` for different solver, regularizer, and observation model configurations."""
        X, y, model, _, _ = request.getfixturevalue(glm_type + model_instantiation)

        obs = model.observation_model
        model.inverse_link_function = inv_link
        solver_kwargs = dict(stepsize=stepsize, batch_size=batch_size)
        # use glm static methods to check if the solver is batchable
        # if not pop the batch_size kwarg
        try:
            slv_class = nmo.solvers.get_solver(solver_name).implementation
            nmo.glm.GLM._check_solver_kwargs(slv_class, solver_kwargs)
        except NameError:
            solver_kwargs.pop("batch_size")

        # if the regularizer is not allowed for the solver type, return
        try:
            kwargs = dict(
                # an int leaves the labels undeclared, so fit infers them from y
                classes=getattr(model, "n_classes", None),
                regularizer=regularizer,
                solver_name=solver_name,
                inverse_link_function=inv_link,
                observation_model=obs,
                solver_kwargs=solver_kwargs,
                regularizer_strength=None if regularizer == "UnRegularized" else 1.0,
            )
            clean_kwargs = dict(
                (k, p) for k, p in kwargs.items() if k in model._get_param_names()
            )
            model = model.__class__(**clean_kwargs)
        except ValueError as e:
            if not str(e).startswith(
                rf"The solver: {solver_name} is not allowed for {regularizer} regularization"
            ):
                raise e
            return

        kwargs = model._optimize_solver_params(X, y)
        if isinstance(batch_size, int) and "batch_size" in solver_kwargs:
            # if batch size was provided, then it should be returned unchanged
            assert batch_size == kwargs["batch_size"]
        elif has_defaults and link_has_defaults and obs_has_defaults:
            # if defaults are available, a batch size is computed
            assert isinstance(kwargs["batch_size"], int) and kwargs["batch_size"] > 0
        elif "batch_size" in solver_kwargs:
            # return None otherwise
            assert isinstance(kwargs["batch_size"], type(None))

        if isinstance(stepsize, float):
            # if stepsize was provided, then it should be returned unchanged
            assert stepsize == kwargs["stepsize"]
        elif has_defaults and link_has_defaults and obs_has_defaults:
            # if defaults are available, compute a value
            assert isinstance(kwargs["stepsize"], float) and kwargs["stepsize"] > 0
        else:
            # return None otherwise
            assert isinstance(kwargs["stepsize"], type(None))

    def test_repr_out(self, request, glm_type, model_instantiation, model_repr):
        model = request.getfixturevalue(glm_type + model_instantiation)[2]
        assert repr(model) == model_repr

    @pytest.mark.solver_related
    @pytest.mark.requires_x64
    def test_fit_mask_grouplasso(
        self, glm_type, model_instantiation, request, mock_glm_optimizer_run
    ):
        """Test that the group lasso fit goes through"""
        X, y, model, _, _ = request.getfixturevalue(glm_type + model_instantiation)

        mask = _create_grouplasso_mask(X, y, model)

        model.set_params(
            regularizer=nmo.regularizer.GroupLasso(mask=mask),
            solver_name="ProximalGradient",
            regularizer_strength=1.0,
        )
        model.fit(X, y)


def test_grouplasso_fit_twice_different_pytree_structure():
    """Fitting GroupLasso twice with different pytree structures must not raise.

    Regression test: the auto-generated mask was cached after the first fit,
    causing a structure mismatch when the second fit used a different pytree type.
    """
    rng = np.random.default_rng(0)
    n_samples, n_features = 100, 2
    X = 0.5 * rng.standard_normal((n_samples, n_features))
    y = rng.poisson(np.exp(X.dot(rng.standard_normal(n_features))))

    model = nmo.glm.GLM(regularizer="GroupLasso")

    X_list = [X[:, :1], X[:, 1:]]
    model.fit(X_list, y)

    X_dict = {i: x for i, x in enumerate(X_list)}
    model.fit(X_dict, y)


def _make_valid_group_mask(n_groups, n_features):
    """Binary group mask: each group owns a contiguous slice of features."""
    mask = np.zeros((n_groups, n_features))
    split = n_features // n_groups
    for i in range(n_groups):
        start = i * split
        end = (i + 1) * split if i < n_groups - 1 else n_features
        mask[i, start:end] = 1.0
    return mask


@pytest.mark.parametrize(
    "make_mask, make_X, check_coef",
    [
        pytest.param(
            lambda arr, _: arr,
            lambda X: X,
            # flat array: coef slot should be a single 2-D array (n_groups, n_features)
            lambda coef, n_groups, n_features: (
                hasattr(coef, "shape") and coef.shape == (n_groups, n_features)
            ),
            id="flat_array_mask-2d_X",
        ),
        pytest.param(
            lambda arr, _: [arr],
            lambda X: [X],
            # list mask with list X: coef slot should be a list of one 2-D array
            lambda coef, n_groups, n_features: (
                isinstance(coef, list)
                and len(coef) == 1
                and coef[0].shape == (n_groups, n_features)
            ),
            id="list_mask-list_X",
        ),
        pytest.param(
            lambda arr, _: nmo.glm.params.GLMParams(
                coef=jnp.asarray(arr), intercept=None
            ),
            lambda X: X,
            # already-structured GLMParams: coef slot is unchanged, same 2-D array
            lambda coef, n_groups, n_features: (
                hasattr(coef, "shape") and coef.shape == (n_groups, n_features)
            ),
            id="already_structured_glmparams_mask",
        ),
    ],
)
def test_grouplasso_mask_wrapping_and_refit(
    make_mask, make_X, check_coef, mock_glm_optimizer_run
):
    """User-provided mask wraps into GLMParams on first fit; re-fit leaves it unchanged.

    Regression test for three mask formats:
    - flat array: mask has same shape as coef_ (mirrors X).
    - list of one array: mask mirrors list-structured X.
    - already-structured GLMParams: isinstance guard prevents double-wrapping.
    """
    rng = np.random.default_rng(0)
    n_samples, n_features, n_groups = 50, 4, 2
    X_arr = rng.standard_normal((n_samples, n_features))
    y = rng.poisson(1, size=n_samples)

    mask_arr = _make_valid_group_mask(n_groups, n_features)
    mask = make_mask(mask_arr, n_features)
    X = make_X(X_arr)

    model = nmo.glm.GLM(
        regularizer=nmo.regularizer.GroupLasso(mask=mask),
        regularizer_strength=1.0,
    )

    model.fit(X, y)

    # After first fit, mask must be wrapped into the internal GLMParams structure.
    assert isinstance(model.regularizer.mask, nmo.glm.params.GLMParams), (
        "mask must be a GLMParams pytree after fit"
    )
    assert model.regularizer.mask.intercept is None
    assert check_coef(model.regularizer.mask.coef, n_groups, n_features)
    mask_coef_after_first = model.regularizer.mask.coef

    # Re-fit: isinstance guard must prevent double-wrapping; coef content unchanged.
    model.fit(X, y)
    assert isinstance(model.regularizer.mask, nmo.glm.params.GLMParams)
    assert model.regularizer.mask.intercept is None
    jax.tree_util.tree_map(
        lambda a, b: np.testing.assert_array_equal(a, b),
        mask_coef_after_first,
        model.regularizer.mask.coef,
    )


@pytest.mark.parametrize(
    "make_X, make_mask, expectation",
    [
        pytest.param(
            lambda arr: arr,
            lambda arr: arr,
            does_not_raise(),
            id="array_X-array_mask-match",
        ),
        pytest.param(
            lambda arr: arr,
            lambda arr: [arr],
            pytest.raises(ValueError, match="Mask pytree structure"),
            id="array_X-list_mask-mismatch",
        ),
        pytest.param(
            lambda arr: [arr],
            lambda arr: [arr],
            does_not_raise(),
            id="list_X-list_mask-match",
        ),
        pytest.param(
            lambda arr: [arr],
            lambda arr: arr,
            pytest.raises(ValueError, match="Mask pytree structure"),
            id="list_X-array_mask-mismatch",
        ),
    ],
)
def test_grouplasso_mask_structure_mismatch(
    make_X, make_mask, expectation, mock_glm_optimizer_run
):
    """Mask pytree structure must mirror X; mismatch raises ValueError before shape checks."""
    rng = np.random.default_rng(0)
    n_samples, n_features, n_groups = 50, 4, 2
    X = make_X(rng.standard_normal((n_samples, n_features)))
    y = rng.poisson(1, size=n_samples)
    mask = make_mask(_make_valid_group_mask(n_groups, n_features))

    model = nmo.glm.GLM(
        regularizer=nmo.regularizer.GroupLasso(mask=mask),
        regularizer_strength=1.0,
    )
    with expectation:
        model.fit(X, y)


@pytest.mark.parametrize(
    "model_instantiation",
    [
        "population_poissonGLM_model_instantiation",
        "population_classifierGLM_model_instantiation",
    ],
)
class TestPopulationGLM:
    """
    Unit tests specific to the PopulationGLM class that are independent of the observation model.
    """

    @pytest.mark.parametrize("positional", [("X",), ()])
    def test_glm_fit_with_kwargs(self, request, model_instantiation, positional):
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation
        )
        model.solver_kwargs = {"maxiter": 5}
        model_reference = deepcopy(model)
        model_test = deepcopy(model)
        kwargs = {"X": X, "y": y}
        args = [kwargs.pop(x) for x in positional]
        model_reference.fit(X, y)
        model_test.fit(*args, **kwargs)
        np.testing.assert_allclose(model_reference.coef_, model_test.coef_)
        np.testing.assert_allclose(model_reference.intercept_, model_test.intercept_)

    def test_fit_fixed_intercept_wrong_n_neurons_raises(self, model_instantiation):
        """A pinned intercept must have one entry per neuron."""
        n_neurons = 3
        rng = np.random.default_rng(0)
        X = rng.normal(size=(10, 2))
        y = rng.poisson(2.0, size=(10, n_neurons))
        # a single pinned intercept for a multi-neuron fit
        model = nmo.glm.PopulationGLM(
            fix_params={"coef": None, "intercept": np.array([1.0])}
        )
        with pytest.raises(ValueError, match="Inconsistent number of neurons"):
            model.fit(X, y)

    def test_fit_fixed_intercept_correct_n_neurons(self, model_instantiation):
        """A pinned intercept with one entry per neuron still fits."""
        n_neurons = 3
        rng = np.random.default_rng(0)
        X = rng.normal(size=(10, 2))
        y = rng.poisson(2.0, size=(10, n_neurons))
        pinned = np.zeros(n_neurons)
        model = nmo.glm.PopulationGLM(fix_params={"coef": None, "intercept": pinned})
        model.fit(X, y)
        np.testing.assert_allclose(model.intercept_, pinned)

    #######################################
    # Compare with standard implementation
    #######################################

    def test_sklearn_clone(self, model_instantiation, request):
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation
        )
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        model._feature_mask = initialize_feature_mask_for_population_glm(X, y.shape[1])
        # hardcode metadata
        model._metadata = {"columns": 1, "metadata": 2}
        cloned = sklearn.clone(model)
        assert cloned.feature_mask is not None, "GLM should have feature mask!"
        assert model._metadata == cloned._metadata

    @pytest.mark.parametrize(
        "mask, expectation",
        [
            (np.array([0, 1, 1] * 5).reshape(5, 3), does_not_raise()),
            (
                {"input_1": [0, 1, 0], "input_2": [1, 0, 1]},
                does_not_raise(),
            ),
            (
                {"input_1": np.array([0, 1, 0]), "input_2": np.array([1, 0, 1])},
                does_not_raise(),
            ),
            (
                {"input_1": np.array([0, 1, 0]), "input_2": np.array([1, 0, 1.1])},
                pytest.raises(
                    ValueError, match="'feature_mask' must contain only 0s and 1s"
                ),
            ),
            (
                np.array([0.1, 1, 1] * 5).reshape(5, 3),
                pytest.raises(
                    ValueError, match="'feature_mask' must contain only 0s and 1s"
                ),
            ),
        ],
    )
    def test_feature_mask_setter(self, mask, expectation, model_instantiation, request):
        _, _, model, _, _ = request.getfixturevalue(model_instantiation)
        with expectation:
            model.feature_mask = mask

    @pytest.fixture
    def feature_mask_compatibility_fit_expectation(self):
        """
        Fixture to return the expected exceptions for test_feature_mask_compatibility_fit.

        Every model expects a feature_mask of shape (n_features, n_neurons): a classifier
        masks a feature for a neuron across all of its classes, so a mask carrying the
        trailing class axis of the coefficients is rejected like any other wrong shape.
        """
        type_error_match = "feature_mask and X must have the same structure"
        # every model now reports a leaf-by-leaf shape mismatch the same way
        shape_mismatch_match = (
            "The ``feature_mask`` must match the shape of the ``coef``, leaf by leaf"
        )

        return {
            "correct_shape_np": does_not_raise(),
            "extra_class_axis_np": pytest.raises(
                ValueError, match=shape_mismatch_match
            ),
            "wrong_n_features_np": pytest.raises(
                ValueError, match=shape_mismatch_match
            ),
            "wrong_n_neurons_np": pytest.raises(ValueError, match=shape_mismatch_match),
            "correct_shape_pytree": does_not_raise(),
            "extra_class_axis_pytree": pytest.raises(
                ValueError, match=shape_mismatch_match
            ),
            "wrong_n_neurons_pytree": pytest.raises(
                ValueError, match=shape_mismatch_match
            ),
            "missing_key_pytree": pytest.raises(TypeError, match=type_error_match),
            "missing_key_wrong_shape_pytree": pytest.raises(
                TypeError, match=type_error_match
            ),
        }

    # Parametrization for test_feature_mask_compatibility_fit masks
    feature_mask_compatibility_fit_masks = (
        "mask, mask_key_np, mask_key_pytree",
        [
            # Correct shape: (n_features, n_neurons) = (5, 3)
            (
                np.array([0, 1, 1] * 5).reshape(5, 3),
                "correct_shape_np",
                "missing_key_pytree",  # pytree expects dict, not array
            ),
            # One class axis too many: (n_features, n_neurons, n_classes) = (5, 3, 3)
            (
                np.ones((5, 3, 3), dtype=int),
                "extra_class_axis_np",
                "missing_key_pytree",  # pytree expects dict, not array
            ),
            (
                np.array([0, 1, 1] * 4).reshape(4, 3),
                "wrong_n_features_np",
                "missing_key_pytree",
            ),
            (
                np.array([0, 1, 1, 1] * 5).reshape(5, 4),
                "wrong_n_neurons_np",
                "missing_key_pytree",
            ),
            # Pytree correct shape: {'input_1': (3, 3), 'input_2': (2, 3)}
            (
                {
                    "input_1": np.array([[0, 1, 0]] * 3),
                    "input_2": np.array([[1, 0, 1]] * 2),
                },
                "missing_key_pytree",  # np expects array, not dict
                "correct_shape_pytree",
            ),
            # Pytree with one class axis too many: {'input_1': (3, 3, 3), 'input_2': (2, 3, 3)}
            (
                {
                    "input_1": np.ones((3, 3, 3), dtype=int),
                    "input_2": np.ones((2, 3, 3), dtype=int),
                },
                "missing_key_pytree",  # np expects array, not dict
                "extra_class_axis_pytree",
            ),
            # one neuron too many in every leaf
            (
                {
                    "input_1": np.ones((3, 4), dtype=int),
                    "input_2": np.ones((2, 4), dtype=int),
                },
                "missing_key_pytree",
                "wrong_n_neurons_pytree",
            ),
            (
                {"input_1": np.array([0, 1, 0])},
                "missing_key_pytree",
                "missing_key_pytree",
            ),
            (
                {"input_1": np.array([0, 1, 0, 1])},
                "missing_key_pytree",
                "missing_key_wrong_shape_pytree",
            ),
        ],
    )

    @pytest.mark.parametrize(*feature_mask_compatibility_fit_masks)
    @pytest.mark.parametrize("attr_name", ["fit", "predict", "score"])
    @pytest.mark.parametrize(
        "model_suffix",
        [
            "",
            "_pytree",
        ],
    )
    def test_feature_mask_compatibility_fit(
        self,
        mask,
        mask_key_np,
        mask_key_pytree,
        attr_name,
        request,
        model_suffix,
        model_instantiation,
        feature_mask_compatibility_fit_expectation,
    ):
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation + model_suffix
        )
        if "pytree" in model_suffix:
            expectation = feature_mask_compatibility_fit_expectation[mask_key_pytree]
        else:
            expectation = feature_mask_compatibility_fit_expectation[mask_key_np]
        model.feature_mask = mask
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        with expectation:
            if attr_name == "predict":
                getattr(model, attr_name)(X)
            else:
                getattr(model, attr_name)(X, y)

    @pytest.mark.parametrize(
        "model_suffix",
        [
            "",
            "_pytree",
        ],
    )
    def test_metadata_pynapple_fit(
        self, model_suffix, request, model_instantiation, mock_glm_optimizer_run
    ):
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation + model_suffix
        )
        y = TsdFrame(
            t=np.arange(y.shape[0]), d=y, metadata={"y": np.arange(y.shape[1])}
        )
        model.fit(X, y)
        assert hasattr(model, "_metadata") and (model._metadata is not None)
        assert np.all(y._metadata == model._metadata["metadata"])
        assert np.all(y.columns == model._metadata["columns"])

    @pytest.mark.parametrize(
        "model_suffix",
        [
            "",
            "_pytree",
        ],
    )
    def test_metadata_pynapple_is_deepcopied(
        self, model_suffix, model_instantiation, request, mock_glm_optimizer_run
    ):
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation + model_suffix
        )
        y = TsdFrame(
            t=np.arange(y.shape[0]), d=y, metadata={"y": np.arange(y.shape[1])}
        )
        model.fit(X, y)
        X = jax.tree_util.tree_map(lambda x: convert_to_nap(x, y.t), X)
        rate = model.predict(X)
        # modify metadata of y
        y["newdata"] = np.arange(1, 1 + y.shape[1])
        if "newdata" in rate._metadata:
            raise RuntimeError("Metadata was shallow copied by pynapple init")

    @pytest.mark.parametrize(
        "model_suffix",
        [
            "",
            "_pytree",
        ],
    )
    def test_metadata_pynapple_predict(
        self, model_suffix, model_instantiation, request, mock_glm_optimizer_run
    ):
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation + model_suffix
        )
        y = TsdFrame(
            t=np.arange(y.shape[0]),
            d=y,
            metadata={"y": np.arange(y.shape[1])},
            columns=range(1, 1 + y.shape[1]),
        )

        X = jax.tree_util.tree_map(lambda x: convert_to_nap(x, y.t), X)
        model.fit(X, y)
        rate = model.predict(X)
        assert hasattr(rate, "metadata") and (rate.metadata is not None)
        assert np.all(y._metadata == rate._metadata)
        assert np.all(y.columns == rate.columns)

    def test_initialize_params_stale_feature_mask_raises(
        self, request, model_instantiation
    ):
        """initialize_params raises when a stale array feature_mask is incompatible with the new X structure."""
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation
        )
        model._feature_mask = jnp.ones_like(true_params.coef)
        X_pytree = {"a": X[:, : X.shape[1] // 2], "b": X[:, X.shape[1] // 2 :]}
        with pytest.raises(TypeError, match="feature_mask"):
            model.initialize_params(X_pytree, y)


# -----------------------------------------------------------------------
# test_estimate_dof_resid
# Moved out of TestGLMObservationModel. _estimate_resid_degrees_of_freedom
# only reads coef_, intercept_, regularizer, and X — it never calls any
# obs-model method.  We therefore set those attributes directly to a fixed
# sparse state and bypass model.fit entirely.
# -----------------------------------------------------------------------
_DOF_N_FEATURES = 5  # features in the test design matrix
_DOF_N_NEURONS = 3  # neurons for population models
_DOF_N_CLASSES = 3  # classes for classifier models


def _set_sparse_state(model, glm_type, model_instantiation):
    """Assign a fixed sparse coef_/intercept_ and return (X, n_nonzero).

    X is the (_DOF_N_FEATURES × _DOF_N_FEATURES) identity matrix (full rank).
    n_nonzero is the count of non-zero coefficients, shaped to match the
    output of _estimate_resid_degrees_of_freedom for Lasso-type regularizers.
    """
    nf = _DOF_N_FEATURES
    X = jnp.eye(nf)
    is_pop = "population_" in glm_type
    is_cls = "classifier" in model_instantiation

    if is_pop and is_cls:
        # coef shape: (nf, n_neurons, n_classes)
        # Set first 3 features, all neurons, first class = 1 → 3 non-zeros/neuron
        coef = jnp.zeros((nf, _DOF_N_NEURONS, _DOF_N_CLASSES)).at[:3, :, 0].set(1.0)
        intercept = jnp.zeros((_DOF_N_NEURONS, _DOF_N_CLASSES))
        n_nonzero = jnp.full((_DOF_N_NEURONS,), 3)
    elif is_pop:
        # coef shape: (nf, n_neurons)
        coef = (
            jnp.zeros((nf, _DOF_N_NEURONS)).at[:3, 0].set(1.0).at[:1, 1].set(1.0)
        )  # neuron 0: 3, neuron 1: 1, neuron 2: 0
        intercept = jnp.zeros((_DOF_N_NEURONS,))
        n_nonzero = jnp.array([3, 1, 0])
    elif is_cls:
        # coef shape: (nf, n_classes)
        coef = jnp.zeros((nf, _DOF_N_CLASSES)).at[:3, 0].set(1.0)  # 3 non-zeros
        intercept = jnp.zeros((_DOF_N_CLASSES,))
        n_nonzero = 3
    else:
        # coef shape: (nf,)
        coef = jnp.zeros((nf,)).at[:3].set(1.0)  # 3 non-zeros
        intercept = jnp.zeros((1,))
        n_nonzero = 3

    model.coef_ = coef
    model.intercept_ = intercept
    return X, n_nonzero


@pytest.mark.parametrize("glm_type", ["", "population_"])
@pytest.mark.parametrize(
    "model_instantiation",
    ["poissonGLM_model_instantiation", "classifierGLM_model_instantiation"],
)
@pytest.mark.parametrize(
    "reg",
    [
        nmo.regularizer.UnRegularized(),
        nmo.regularizer.Lasso(),
        nmo.regularizer.Ridge(),
    ],
)
@pytest.mark.parametrize("n_samples", [1, 20])
@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.requires_x64
def test_estimate_dof_resid(
    n_samples, fit_intercept, reg, request, glm_type, model_instantiation
):
    """_estimate_resid_degrees_of_freedom returns the correct residual DOF.

    Uses a fixed sparse coef_ so no solver run is needed. A frozen intercept
    (``fit_intercept=False``) consumes no degrees of freedom.
    """
    _, _, model, _, _ = request.getfixturevalue(glm_type + model_instantiation)
    model.set_params(regularizer=reg, fit_intercept=fit_intercept)

    X, n_nonzero = _set_sparse_state(model, glm_type, model_instantiation)

    is_cls = "classifier" in model_instantiation
    n_m1_classes = getattr(model, "n_classes", 2) - 1

    if isinstance(reg, (nmo.regularizer.Lasso, nmo.regularizer.ElasticNet)):
        dof = n_nonzero
    elif isinstance(reg, nmo.regularizer.Ridge):
        dof = n_m1_classes * _DOF_N_FEATURES if is_cls else _DOF_N_FEATURES
    else:  # UnRegularized
        rank = int(jnp.linalg.matrix_rank(X))
        dof = rank * n_m1_classes if is_cls else rank

    # the intercept consumes n_m1_classes dof when estimated, none when frozen
    intercept_dof = n_m1_classes if fit_intercept else 0
    expected = n_samples - dof - intercept_dof
    num = model._estimate_resid_degrees_of_freedom(X, n_samples=n_samples)
    assert np.allclose(num, expected)


# A design whose last column duplicates the previous one: a neuron keeping both spends
# two coefficients on one dimension, which is what separates the Ridge count from the
# UnRegularized rank.
_DOF_MASK_DESIGN = (
    jnp.eye(_DOF_N_FEATURES).at[:, -1].set(jnp.eye(_DOF_N_FEATURES)[:, -2])
)
# neuron 0 keeps every feature, neuron 1 the first three, neuron 2 the collinear pair
_DOF_MASK = jnp.array([[1, 1, 0], [1, 1, 0], [1, 1, 0], [1, 0, 1], [1, 0, 1]])
_DOF_MASK_COUNT = jnp.array([5, 3, 2])  # features the mask lets through, per neuron
_DOF_MASK_RANK = jnp.array([4, 3, 1])  # rank of each neuron's own design
_DOF_MASK_NONZERO = jnp.array([3, 1, 1])  # non-zero coefficients set below, per neuron


def _set_masked_state(model, is_cls, as_pytree):
    """Assign a coef_/intercept_ and feature_mask, and return the matching design.

    The non-zero coefficients sit at features the mask lets through, as a fitted model's
    would; for the classifier they all sit in the first class, so the per-neuron counts
    match the non-classifier case.
    """
    nf, nn = _DOF_N_FEATURES, _DOF_N_NEURONS
    if is_cls:
        coef = jnp.zeros((nf, nn, _DOF_N_CLASSES))
        coef = coef.at[:3, 0, 0].set(1.0).at[:1, 1, 0].set(1.0).at[3:4, 2, 0].set(1.0)
        intercept = jnp.zeros((nn, _DOF_N_CLASSES))
    else:
        coef = jnp.zeros((nf, nn))
        coef = coef.at[:3, 0].set(1.0).at[:1, 1].set(1.0).at[3:4, 2].set(1.0)
        intercept = jnp.zeros((nn,))

    X, mask = _DOF_MASK_DESIGN, _DOF_MASK
    if as_pytree:
        # leaves are traversed in sorted-key order, matching the column order of X
        X = {"input_1": X[:, :3], "input_2": X[:, 3:]}
        mask = {"input_1": mask[:3], "input_2": mask[3:]}
        coef = {"input_1": coef[:3], "input_2": coef[3:]}

    # the mask goes in first: its setter refuses a model that already holds parameters
    model.feature_mask = mask
    model.coef_ = coef
    model.intercept_ = intercept
    return X


@pytest.mark.parametrize(
    "model_instantiation",
    [
        "population_poissonGLM_model_instantiation",
        "population_classifierGLM_model_instantiation",
    ],
)
@pytest.mark.parametrize("as_pytree", [False, True])
@pytest.mark.parametrize(
    "reg, dof_per_neuron, scales_with_classes",
    [
        (nmo.regularizer.UnRegularized(), _DOF_MASK_RANK, True),
        (nmo.regularizer.Lasso(), _DOF_MASK_NONZERO, False),
        (nmo.regularizer.Ridge(), _DOF_MASK_COUNT, True),
    ],
)
@pytest.mark.parametrize("n_samples", [20])
@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.requires_x64
def test_estimate_dof_resid_feature_mask(
    n_samples,
    fit_intercept,
    reg,
    dof_per_neuron,
    scales_with_classes,
    as_pytree,
    request,
    model_instantiation,
):
    """A masked-out feature is not charged against a neuron's residual DOF.

    Each neuron sees its own design, so the result is one DOF per neuron. The Lasso
    branch reads the non-zero coefficients and is therefore mask-independent. The mask
    and the frozen intercept are independent subtractions: freezing the intercept shifts
    every neuron's DOF by the same amount, whatever the mask lets through.
    """
    _, _, model, _, _ = request.getfixturevalue(
        model_instantiation + ("_pytree" if as_pytree else "")
    )
    model.set_params(regularizer=reg, fit_intercept=fit_intercept)

    is_cls = "classifier" in model_instantiation
    X = _set_masked_state(model, is_cls, as_pytree)

    n_m1_classes = getattr(model, "n_classes", 2) - 1
    dof = dof_per_neuron * n_m1_classes if scales_with_classes else dof_per_neuron
    intercept_dof = n_m1_classes if fit_intercept else 0
    expected = n_samples - dof - intercept_dof

    num = model._estimate_resid_degrees_of_freedom(X, n_samples=n_samples)
    np.testing.assert_allclose(num, expected)


@pytest.mark.parametrize(
    "reg, dof_per_neuron",
    [
        (nmo.regularizer.UnRegularized(), _DOF_MASK_RANK),
        (nmo.regularizer.Lasso(), _DOF_MASK_NONZERO),
        (nmo.regularizer.Ridge(), _DOF_MASK_COUNT),
    ],
)
@pytest.mark.parametrize(
    "fit_intercept, init_intercept, warn_match",
    [
        (True, "pinned_value", None),
        # a frozen intercept handed the value it is pinned at discards nothing
        (False, "pinned_value", None),
        # handed anything else, the value is dropped and the user is told
        (False, "other_value", "the provided intercept is ignored"),
    ],
)
@pytest.mark.requires_x64
def test_dof_resid_after_fit_feature_mask(
    reg,
    dof_per_neuron,
    fit_intercept,
    init_intercept,
    warn_match,
    request,
    patch_optimizer_run,
    recwarn,
):
    """fit stores the per-neuron DOF of the masked model.

    The solver is a no-op returning ``init_params``, so the fitted coefficients are the
    injected ones and the DOF is fully determined. With ``fit_intercept=False`` the
    intercept is frozen out of the partition and costs no DOF, whatever intercept the
    caller passed in.
    """
    _, _, model, _, _ = request.getfixturevalue(
        "population_poissonGLM_model_instantiation"
    )
    patch_optimizer_run(nmo.glm.PopulationGLM)
    model.set_params(
        regularizer=reg,
        fit_intercept=fit_intercept,
        regularizer_strength=(
            None if isinstance(reg, nmo.regularizer.UnRegularized) else 1.0
        ),
    )

    X = _set_masked_state(model, False, as_pytree=False)
    # hand the sparse state to fit as the starting point, leaving the model unfitted
    offset = 1.0 if init_intercept == "other_value" else 0.0
    intercept = model.intercept_ + offset
    init_params = {"coef": model.coef_, "intercept": intercept}
    model.coef_, model.intercept_ = None, None
    y = np.ones((X.shape[0], _DOF_N_NEURONS))

    if warn_match is None:
        model.fit(X, y, init_params=init_params)
        assert not [w for w in recwarn if issubclass(w.category, UserWarning)]
    else:
        with pytest.warns(UserWarning, match=warn_match):
            model.fit(X, y, init_params=init_params)

    intercept_dof = 1 if fit_intercept else 0
    np.testing.assert_allclose(
        model.dof_resid_, X.shape[0] - dof_per_neuron - intercept_dof
    )


@pytest.mark.parametrize("glm_type", ["", "population_"])
@pytest.mark.requires_x64
def test_estimate_dof_resid_classifier_invalid_n_samples(glm_type, request):
    """ClassifierGLM._estimate_resid_degrees_of_freedom raises TypeError for non-int n_samples."""
    _, _, model, _, _ = request.getfixturevalue(
        glm_type + "classifierGLM_model_instantiation"
    )
    X, _ = _set_sparse_state(model, glm_type, "classifierGLM_model_instantiation")
    with pytest.raises(TypeError, match="`n_samples` must be `None` or of type `int`"):
        model._estimate_resid_degrees_of_freedom(X, n_samples=1.0)


# Tests moved out of TestGLMObservationModel because the behaviour under test
# lives in the base class and does not vary across observation models.
# Using only two representative observation models (Poisson + Gaussian) keeps
# coverage while avoiding redundant JAX recompilation for every obs model.
_UPDATE_GLM_TYPES = ["", "population_"]
_UPDATE_MODEL_INSTANTIATIONS = [
    "poissonGLM_model_instantiation",
    "gaussianGLM_model_instantiation",
]


@pytest.mark.parametrize("glm_type", _UPDATE_GLM_TYPES)
@pytest.mark.parametrize("model_instantiation", _UPDATE_MODEL_INSTANTIATIONS)
@pytest.mark.parametrize(
    "n_samples, expectation",
    [
        (None, does_not_raise()),
        (100, does_not_raise()),
        (
            1.0,
            pytest.raises(
                TypeError, match="`n_samples` must be `None` or of type `int`"
            ),
        ),
        (
            "str",
            pytest.raises(
                TypeError, match="`n_samples` must be `None` or of type `int`"
            ),
        ),
    ],
)
@pytest.mark.parametrize("batch_size", [1, 10])
@pytest.mark.solver_related
def test_update_n_samples(
    n_samples,
    expectation,
    batch_size,
    request,
    glm_type,
    model_instantiation,
    mock_optimizer_update,
):
    X, y, model, true_params, firing_rate = request.getfixturevalue(
        glm_type + model_instantiation
    )
    params = model.initialize_params(X, y)
    state = model.initialize_optimizer_and_state(params, X, y)
    with expectation:
        model.update(
            params,
            state,
            X[:batch_size],
            y[:batch_size],
            n_samples=n_samples,
        )


@pytest.mark.parametrize("glm_type", _UPDATE_GLM_TYPES)
@pytest.mark.parametrize("model_instantiation", _UPDATE_MODEL_INSTANTIATIONS)
@pytest.mark.parametrize("nan_inputs", [True, False])
@pytest.mark.parametrize(
    "solver_name", ["ProximalGradient", "GradientDescent", "LBFGS", "BFGS"]
)
@pytest.mark.solver_related
def test_update_params_are_finite(
    nan_inputs,
    solver_name,
    request,
    glm_type,
    model_instantiation,
):
    """
    Fitting a GLM to data containing NaNs with the jaxopt.LBFGS solver worked when using GLM.fit,
    but not when writing the training loop in Python and calling GLM.update repeatedly.
    The problem was that this solver uses the data to initialize its state, and the state was populated
    with NaNs by GLM.initialize_state.
    The solution was dropping NaNs from the input data in GLM.initialize_state -- as is done in GLM.update and GLM.run.
    """
    X, y, model, true_params, firing_rate = request.getfixturevalue(
        glm_type + model_instantiation
    )
    model.solver_name = solver_name

    if nan_inputs:
        X[: X.shape[0] // 2, :] = np.nan

    params = model.initialize_params(X, y)
    state = model.initialize_optimizer_and_state(params, X, y)
    extra = model.observation_model.extra_params
    assert model.coef_ is None
    assert model.intercept_ is None
    # jointly fitted extra params are set only by update; separable ones may be preset by the fixture
    assert all(
        getattr(model, k + "_") is None for k, p in extra.items() if not p.separable
    )

    # take an update step using the initialized state
    _, _ = model.update(params, state, X, y)

    assert model.coef_ is not None
    assert model.intercept_ is not None
    assert all(getattr(model, k + "_") is not None for k in extra)

    # parameters should not have NaN
    assert jnp.all(jnp.isfinite(model.coef_))
    assert jnp.all(jnp.isfinite(model.intercept_))
    assert all(jnp.all(jnp.isfinite(getattr(model, k + "_"))) for k in extra)


@pytest.mark.parametrize("glm_type", _UPDATE_GLM_TYPES)
@pytest.mark.parametrize("model_instantiation", _UPDATE_MODEL_INSTANTIATIONS)
@pytest.mark.parametrize("batch_size", [10])
@pytest.mark.solver_related
@pytest.mark.requires_x64
def test_update_nan_drop_at_jit_comp(
    batch_size, request, glm_type, model_instantiation
):
    """Test that jit compilation does not affect the update in the presence of nans."""
    X, y, model, true_params, firing_rate = request.getfixturevalue(
        glm_type + model_instantiation
    )
    model.solver_kwargs.update({"stepsize": 0.01})
    params = model.initialize_params(X, y)
    state = model.initialize_optimizer_and_state(params, X, y)
    # extract batch and add nans
    Xnan = X[:batch_size]
    Xnan[: batch_size // 2] = np.nan

    # run 3 iterations
    tot_iter = 1
    jit_update = deepcopy(params)
    jit_state = deepcopy(state)
    for _ in range(tot_iter):
        jit_update, jit_state = model.update(
            jit_update, jit_state, Xnan, y[:batch_size]
        )
    # make sure there is an update
    assert not jnp.allclose(params["coef"], jit_update["coef"]) or not jnp.allclose(
        params["intercept"], jit_update["intercept"]
    )

    # update without jitting
    nojit_update = deepcopy(params)
    nojit_state = deepcopy(state)
    with jax.disable_jit(True):
        for _ in range(tot_iter):
            nojit_update, nojit_state = model.update(
                nojit_update, nojit_state, Xnan, y[:batch_size]
            )
    # check for equivalence update
    assert jnp.allclose(nojit_update["coef"], jit_update["coef"]) and jnp.allclose(
        nojit_update["intercept"], jit_update["intercept"]
    )


@pytest.mark.parametrize("glm_type", _UPDATE_GLM_TYPES)
@pytest.mark.parametrize("model_instantiation", _UPDATE_MODEL_INSTANTIATIONS)
@pytest.mark.solver_related
@pytest.mark.filterwarnings("ignore:The fit did not converge:RuntimeWarning")
def test_compatibility_with_sklearn_cv(
    request, glm_type, model_instantiation, mock_glm_fit
):
    X, y, model, true_params, firing_rate = request.getfixturevalue(
        glm_type + model_instantiation
    )
    param_grid = {"solver_name": ["BFGS", "GradientDescent"]}
    cls = GridSearchCV(model, param_grid).fit(X, y)
    # check that the repr works after cloning
    repr(cls)


@pytest.mark.parametrize(
    "model_instantiation",
    [
        "population_gaussianGLM_model_instantiation",
        "population_poissonGLM_model_instantiation",
        "population_gammaGLM_model_instantiation",
        "population_bernoulliGLM_model_instantiation",
        "population_negativeBinomialGLM_model_instantiation",
    ],
)
class TestPopulationGLMObservationModel:
    """
    Unit tests specific to the PopulationGLM class that are dependent on the observation model.
    """

    #######################
    # Test model.score
    #######################

    @pytest.mark.parametrize(
        "score_type", ["log-likelihood", "pseudo-r2-McFadden", "pseudo-r2-Cohen"]
    )
    def test_score_aggregation_ndim(self, score_type, request, model_instantiation):
        """
        Test that the aggregate samples returns the right dimensional object.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            model_instantiation
        )
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        model.dispersion_ = jnp.zeros_like(true_params.intercept)
        mn = model.score(X, y, score_type=score_type, aggregate_sample_scores=jnp.mean)
        mn_n = model.score(
            X,
            y,
            score_type=score_type,
            aggregate_sample_scores=lambda x: jnp.mean(x, axis=0),
        )
        assert mn.ndim == 0
        assert mn_n.ndim == 1

    @pytest.mark.parametrize(
        "regularizer, regularizer_strength, solver_name, solver_kwargs",
        [
            (
                nmo.regularizer.UnRegularized(),
                None,
                "LBFGS",
                {"stepsize": 0.1, "tol": 10**-9},
            ),
            (
                nmo.regularizer.Ridge(),
                1.0,
                "LBFGS",
                {"tol": 10**-9},
            ),
            (
                nmo.regularizer.Lasso(),
                0.001,
                "ProximalGradient",
                {"tol": 10**-8, "maxiter": 10**3},
            ),
            (
                nmo.regularizer.ElasticNet(),
                (1.0, 0.5),
                "ProximalGradient",
                {"tol": 10**-8},
            ),
        ],
    )
    @pytest.mark.parametrize(
        "mask",
        [
            np.array(
                [
                    [0, 0, 1],
                    [0, 1, 0],
                    [1, 1, 1],
                    [1, 0, 1],
                    [0, 1, 0],
                ]
            ),
        ],
    )
    @pytest.mark.solver_related
    @pytest.mark.requires_x64
    @pytest.mark.filterwarnings("ignore:The fit did not converge:RuntimeWarning")
    def test_masked_fit_vs_loop(
        self,
        regularizer,
        regularizer_strength,
        solver_name,
        solver_kwargs,
        mask,
        request,
        model_instantiation,
    ):
        if isinstance(mask, dict):
            X, y, model_class, true_params, firing_rate = request.getfixturevalue(
                model_instantiation + "_pytree"
            )

            def map_neu(k, coef_):
                key_ind = {"input_1": [0, 1, 2], "input_2": [3, 4]}
                ind_array = np.zeros((0,), dtype=int)
                coef_stack = np.zeros((0,), dtype=int)
                for key, msk in mask.items():
                    if msk[k]:
                        ind_array = np.hstack((ind_array, key_ind[key]))
                        coef_stack = np.hstack((coef_stack, coef_[key]))
                return ind_array, coef_stack

        else:
            X, y, model_class, true_params, firing_rate = request.getfixturevalue(
                model_instantiation
            )

            def map_neu(k, coef_):
                ind_array = np.where(mask[:, k])[0]
                coef_stack = coef_
                return ind_array, coef_stack

        mask_bool = jax.tree_util.tree_map(lambda x: np.asarray(x.T, dtype=bool), mask)
        # fit pop glm
        kwargs = dict(
            observation_model=model_class.observation_model,
            feature_mask=mask,
            regularizer=regularizer,
            regularizer_strength=regularizer_strength,
            solver_name=solver_name,
            solver_kwargs=solver_kwargs,
        )
        has_dispersion = "dispersion" in model_class.observation_model.extra_params
        model = nmo.glm.PopulationGLM(
            **kwargs,
            fix_params=({"dispersion": np.ones(y.shape[1])} if has_dispersion else {}),
        )
        model.fit(X, y)
        coef_vectorized = np.vstack(jax.tree_util.tree_leaves(model.coef_))

        coef_loop = np.zeros((5, 3))
        intercept_loop = np.zeros((3,))
        # loop over neuron
        kwargs.pop("feature_mask")
        for k in range(y.shape[1]):
            model_single_neu = nmo.glm.GLM(
                **kwargs,
                fix_params={"dispersion": np.ones(1)} if has_dispersion else {},
            )
            if isinstance(mask_bool, dict):
                X_neu = {}
                for key, xx in X.items():
                    if mask_bool[key][k]:
                        X_neu[key] = X[key]
            else:
                X_neu = X[:, mask_bool[k]]

            model_single_neu.fit(X_neu, y[:, k])
            idx, coef = map_neu(k, model_single_neu.coef_)
            coef_loop[idx, k] = coef
            intercept_loop[k] = np.array(model_single_neu.intercept_)[0]
        print(model)
        print(f"\nMAX ERR: {np.abs(coef_loop - coef_vectorized).max()}")

        assert np.allclose(coef_loop, coef_vectorized, atol=10**-5, rtol=0)


@pytest.mark.parametrize("glm_class_type", ["glm_class", "population_glm_class"])
class TestPoissonGLM:
    """
    Unit tests specific to Poisson GLM.
    """

    @pytest.mark.parametrize(
        "inv_link", [jnp.exp, lambda x: jnp.exp(x), jax.nn.softplus, jax.nn.relu]
    )
    def test_high_firing_rate_initialization(
        self, inv_link, example_X_y_high_firing_rates, request, glm_class_type
    ):
        glm_class = request.getfixturevalue(glm_class_type)
        model = glm_class(
            observation_model=nmo.observation_models.PoissonObservations(),
            inverse_link_function=inv_link,
        )
        X, y = example_X_y_high_firing_rates
        if is_population_model(model):
            model._model_specific_initialization(
                X.astype(np.float32), y.astype(np.float32)
            )
        else:
            model._model_specific_initialization(
                X.astype(np.float32), y[:, 0].astype(np.float32)
            )

    @pytest.mark.parametrize("reg_setup", ["", "_pytree"])
    @pytest.mark.parametrize(
        "solver_name, reg",
        [
            ("SVRG", "Ridge"),
            ("SVRG", "UnRegularized"),
            ("ProxSVRG", "Ridge"),
            ("ProxSVRG", "UnRegularized"),
            ("ProxSVRG", "Lasso"),
            ("ProxSVRG", "ElasticNet"),
            ("ProxSVRG", "GroupLasso"),
        ],
    )
    @pytest.mark.parametrize(
        "obs",
        [nmo.observation_models.PoissonObservations()],
    )
    @pytest.mark.parametrize("batch_size", [None, 1, 10])
    @pytest.mark.parametrize("stepsize", [None, 0.01])
    @pytest.mark.parametrize("inverse_link_function", [jax.nn.softplus, "softplus"])
    @pytest.mark.solver_related
    def test_glm_optimal_config_set_initial_state(
        self,
        solver_name,
        batch_size,
        stepsize,
        reg,
        obs,
        inverse_link_function,
        request,
        glm_class_type,
        model_instantiation_type,
        reg_setup,
    ):
        """Test special initialization of Poisson GLM + softplus inverse link function for SVRG and ProxSVRG."""
        glm_class = request.getfixturevalue(glm_class_type)
        X, y, _, true_params, _ = request.getfixturevalue(
            model_instantiation_type + reg_setup
        )
        if reg == "GroupLasso":
            if reg_setup == "_pytree":
                # this was not tested for pytree when the test was separate
                return
            else:
                reg = nmo.regularizer.GroupLasso()
        model = glm_class(
            solver_name=solver_name,
            inverse_link_function=inverse_link_function,
            solver_kwargs=dict(batch_size=batch_size, stepsize=stepsize),
            observation_model=obs,
            regularizer=reg,
            regularizer_strength=None if reg == "UnRegularized" else 1.0,
        )
        opt_state = model._initialize_optimizer_and_state(true_params, X, y)
        solver = model._solver

        if stepsize is not None:
            assert opt_state.solver_state.stepsize == stepsize
            assert solver.stepsize == stepsize
        else:
            assert opt_state.solver_state.stepsize > 0
            assert isinstance(opt_state.solver_state.stepsize, float)

        if batch_size is not None:
            assert solver.batch_size == batch_size
        else:
            assert isinstance(solver.batch_size, int)
            assert solver.batch_size > 0

    @pytest.mark.parametrize(
        "solver_name, regularizer",
        [("SVRG", "UnRegularized"), ("ProxSVRG", "Lasso")],
    )
    @pytest.mark.parametrize(
        "inverse_link_function, has_defaults",
        [(jax.nn.softplus, True), ("softplus", True), (jax.numpy.exp, False)],
    )
    @pytest.mark.solver_related
    def test_svrg_defaults_detect_softplus_string_and_callable(
        self,
        solver_name,
        regularizer,
        inverse_link_function,
        has_defaults,
        glm_class_type,
        request,
    ):
        """Test Poisson SVRG defaults handle both softplus specifications."""
        glm_class = request.getfixturevalue(glm_class_type)
        X = jnp.array([[1.0, 2.0], [3.0, 1.0], [2.0, 4.0], [5.0, 3.0]])
        y = jnp.array([1.0, 2.0, 3.0, 4.0])
        if glm_class_type == "population_glm_class":
            y = y[:, None]
        model = glm_class(
            solver_name=solver_name,
            inverse_link_function=inverse_link_function,
            observation_model=nmo.observation_models.PoissonObservations(),
            regularizer=regularizer,
            regularizer_strength=None if regularizer == "UnRegularized" else 1.0,
        )

        solver_kwargs = model._optimize_solver_params(X, y)

        if has_defaults:
            assert isinstance(solver_kwargs["batch_size"], int)
            assert solver_kwargs["batch_size"] > 0
            assert isinstance(solver_kwargs["stepsize"], float)
            assert solver_kwargs["stepsize"] > 0
        else:
            assert "batch_size" not in solver_kwargs
            assert "stepsize" not in solver_kwargs

    @pytest.mark.parametrize(
        "regularizer, expected_type_convexity",
        [
            ("UnRegularized", type(None)),
            ("Lasso", type(None)),
            ("ElasticNet", type(None)),
            ("GroupLasso", type(None)),
            ("Ridge", float),
        ],
    )
    @pytest.mark.parametrize(
        "solver_name, expected_type_solver",
        [
            ("GradientDescent", type(None)),
            ("ProximalGradient", type(None)),
            ("LBFGS", type(None)),
            ("SVRG", Callable),
            ("ProxSVRG", Callable),
        ],
    )
    @pytest.mark.parametrize(
        "inv_link_func, expected_type_link",
        [
            (jax.nn.softplus, Callable),
            ("softplus", Callable),
            (jax.numpy.exp, type(None)),
        ],
    )
    def test_optimal_config_outputs(
        self,
        regularizer,
        solver_name,
        inv_link_func,
        expected_type_convexity,
        expected_type_link,
        expected_type_solver,
        request,
        glm_class_type,
    ):
        """Test that 'required_params' is a dictionary."""
        glm_class = request.getfixturevalue(glm_class_type)
        obs = nmo.observation_models.PoissonObservations()

        # if the regularizer is not allowed for the solver type, return
        try:
            model = glm_class(
                inverse_link_function=inv_link_func,
                regularizer=regularizer,
                solver_name=solver_name,
                observation_model=obs,
                regularizer_strength=None if regularizer == "UnRegularized" else 1.0,
            )
        except ValueError as e:
            if not str(e).startswith(
                rf"The solver: {solver_name} is not allowed for {regularizer} regularization"
            ):
                raise e
            return

        # if there is no callable for the model specs, then convexity should be None
        func1, func2, convexity = (
            nmo.solvers._compute_defaults.glm_compute_optimal_stepsize_configs(model)
        )
        assert isinstance(func1, expected_type_solver)
        assert isinstance(func2, expected_type_link)
        assert isinstance(convexity, expected_type_convexity), (
            f"convexity type: {type(convexity)}, expected type: {expected_type_convexity}"
        )

    @pytest.mark.parametrize("glm_type", ["", "population_"])
    @pytest.mark.parametrize("regr_setup", ["", "_pytree"])
    @pytest.mark.parametrize("key", [jax.random.key(0)])
    @pytest.mark.parametrize(
        "regularizer_class, solver_name",
        [
            (nmo.regularizer.UnRegularized, "SVRG"),
            (nmo.regularizer.Ridge, "SVRG"),
            (nmo.regularizer.Lasso, "ProxSVRG"),
            (nmo.regularizer.ElasticNet, "ProxSVRG"),
            # (nmo.regularizer.GroupLasso, "ProxSVRG"),
        ],
    )
    @pytest.mark.solver_related
    @pytest.mark.filterwarnings("ignore:The fit did not converge:RuntimeWarning")
    @pytest.mark.requires_x64
    def test_glm_update_consistent_with_fit_with_svrg(
        self,
        request,
        glm_type,
        regr_setup,
        key,
        regularizer_class,
        solver_name,
        glm_class_type,
    ):
        """
        Make sure that calling GLM.update with the rest of the algorithm implemented outside in a naive loop
        is consistent with running the compiled GLM.fit on the same data with the same parameters
        """
        X, y, model, true_params, rate = request.getfixturevalue(
            glm_type + "poissonGLM_model_instantiation" + regr_setup
        )

        N = y.shape[0]
        batch_size = 1
        maxiter = 1  # number of epochs
        tol = 1e-12
        stepsize = 1e-3

        # has to match how the number of iterations is calculated in SVRG
        m = int((N + batch_size - 1) // batch_size)

        regularizer_kwargs = {}
        if regularizer_class.__name__ == "GroupLasso":
            n_features = sum(x.shape[1] for x in jax.tree.leaves(X))
            regularizer_kwargs["mask"] = (
                (np.random.randn(n_features) > 0).reshape(1, -1).astype(float)
            )

        reg = regularizer_class(**regularizer_kwargs)
        strength = None if isinstance(reg, nmo.regularizer.UnRegularized) else 1.0
        glm = type(model)(
            observation_model=model.observation_model,
            regularizer=reg,
            regularizer_strength=strength,
            solver_name=solver_name,
            solver_kwargs={
                "batch_size": batch_size,
                "stepsize": stepsize,
                "tol": tol,
                "maxiter": maxiter,
                "key": key,
            },
        )
        glm2 = type(model)(
            observation_model=model.observation_model,
            regularizer=reg,
            solver_name=solver_name,
            solver_kwargs={
                "batch_size": batch_size,
                "stepsize": stepsize,
                "tol": tol,
                "maxiter": maxiter,
                "key": key,
            },
            regularizer_strength=strength,
        )
        glm2.fit(X, y)

        params = glm.initialize_params(X, y)
        state = glm.initialize_optimizer_and_state(params, X, y)
        # glm._instantiate_solver(glm.compute_loss)

        # NOTE these two are not the same because for example Ridge augments the loss
        # loss_grad = jax.jit(jax.grad(glm.compute_loss))
        loss_grad = jax.jit(jax.grad(glm._solver_loss_fun))

        iter_num = 0
        while iter_num < maxiter:
            state = type(state)(
                solver_state=state.solver_state._replace(
                    full_grad_at_reference_point=loss_grad(
                        model._validator.to_model_params(params), X, y
                    )
                ),
                stats=state.stats,
            )

            prev_params = params
            for _ in range(m):
                key, subkey = jax.random.split(key)
                ind = jax.random.randint(subkey, (batch_size,), 0, N)
                xi, yi = tree_slice(X, ind), tree_slice(y, ind)
                params, state = glm.update(params, state, xi, yi)

            state = type(state)(
                solver_state=state.solver_state._replace(
                    reference_point=model._validator.to_model_params(params)
                ),
                stats=state.stats,
            )

            iter_num += 1

            _error = tree_l2_norm(tree_sub(params, prev_params)) / tree_l2_norm(
                prev_params
            )
            if _error < tol:
                break

        assert iter_num == glm2.solver_state_.stats.num_steps

        assert pytree_map_and_reduce(
            lambda a, b: np.allclose(a, b, atol=10**-5, rtol=0.0),
            all,
            (glm.coef_, glm.intercept_),
            (glm2.coef_, glm2.intercept_),
        )


@pytest.mark.parametrize("inv_link", [jnp.exp, lambda x: 1 / x])
@pytest.mark.parametrize("glm_type", ["", "population_"])
@pytest.mark.parametrize("model_instantiation", ["gammaGLM_model_instantiation"])
class TestGammaGLM:
    """
    Unit tests specific to Gamma GLM.
    """

    @pytest.mark.solver_related
    def test_fit_glm(self, inv_link, request, glm_type, model_instantiation):
        """
        Ensure that the model can be fit with different link functions.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model.inverse_link_function = inv_link
        model.fit(X, y)
        if is_population_glm_type(glm_type):
            assert np.all(model.scale_ != 1)
        else:
            assert model.scale_ != 1

    def test_score_glm(self, inv_link, request, glm_type, model_instantiation):
        """
        Ensure that the model can be scored with different link functions.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model.inverse_link_function = inv_link
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        model.scale_ = np.ones_like(true_params.intercept)
        model.score(X, y)

    def test_simulate_glm(self, inv_link, request, glm_type, model_instantiation):
        """
        Ensure that data can be simulated with different link functions.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model.inverse_link_function = inv_link
        if is_population_glm_type(glm_type):
            model.feature_mask = jnp.ones((X.shape[1], y.shape[1]))
            model.scale_ = jnp.ones((y.shape[1]))
        else:
            model.scale_ = 1.0
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        ysim, ratesim = model.simulate(jax.random.PRNGKey(123), X)
        assert ysim.shape == y.shape
        assert ratesim.shape == y.shape


@pytest.mark.parametrize(
    "inv_link", [identity, jnp.exp]
)  # identity from inverse_link_function_utils
@pytest.mark.parametrize("glm_type", ["", "population_"])
@pytest.mark.parametrize("model_instantiation", ["gaussianGLM_model_instantiation"])
class TestGaussianGLM:
    """
    Unit tests specific to Gaussian GLM.
    """

    @pytest.mark.solver_related
    def test_fit_glm(self, inv_link, request, glm_type, model_instantiation):
        """
        Ensure that the model can be fit with different link functions.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model.inverse_link_function = inv_link
        model.fit(X, y**2)
        if is_population_glm_type(glm_type):
            assert np.all(model.scale_ != 1)
        else:
            assert model.scale_ != 1

    def test_score_glm(self, inv_link, request, glm_type, model_instantiation):
        """
        Ensure that the model can be scored with different link functions.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model.inverse_link_function = inv_link
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        model.scale_ = np.ones_like(true_params.intercept)
        model.score(X, y)

    def test_simulate_glm(self, inv_link, request, glm_type, model_instantiation):
        """
        Ensure that data can be simulated with different link functions.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model.inverse_link_function = inv_link
        if is_population_glm_type(glm_type):
            model.feature_mask = jnp.ones((X.shape[1], y.shape[1]))
            model.scale_ = jnp.ones((y.shape[1]))
        else:
            model.scale_ = 1.0
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        ysim, ratesim = model.simulate(jax.random.PRNGKey(123), X)
        assert ysim.shape == y.shape
        assert ratesim.shape == y.shape


@pytest.mark.parametrize("inv_link", [jax.lax.logistic, jax.scipy.stats.norm.cdf])
@pytest.mark.parametrize("glm_type", ["", "population_"])
@pytest.mark.parametrize("model_instantiation", ["bernoulliGLM_model_instantiation"])
class TestBernoulliGLM:
    """
    Unit tests specific to Bernoulli GLM.
    """

    @pytest.mark.solver_related
    def test_fit_glm(self, inv_link, request, glm_type, model_instantiation):
        """
        Ensure that the model can be fit with different link functions.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model.inverse_link_function = inv_link
        model.fit(X, y)

    def test_score_glm(self, inv_link, request, glm_type, model_instantiation):
        """
        Ensure that the model can be scored with different link functions.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model.inverse_link_function = inv_link
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        if is_population_glm_type(glm_type):
            model.scale_ = np.ones((y.shape[1]))
        else:
            model.scale_ = 1.0
        model.score(X, y)

    def test_simulate_glm(self, inv_link, request, glm_type, model_instantiation):
        """
        Ensure that data can be simulated with different link functions.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model.inverse_link_function = inv_link
        if is_population_glm_type(glm_type):
            model.feature_mask = jnp.ones((X.shape[1], y.shape[1]))
            model.scale_ = jnp.ones((y.shape[1]))
        else:
            model.scale_ = 1.0
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        ysim, ratesim = model.simulate(jax.random.PRNGKey(123), X)
        assert ysim.shape == y.shape
        assert ratesim.shape == y.shape


@pytest.mark.parametrize("inv_link", [jax.nn.softplus, jax.numpy.exp])
@pytest.mark.parametrize("glm_type", ["", "population_"])
@pytest.mark.parametrize(
    "model_instantiation", ["negativeBinomialGLM_model_instantiation"]
)
class TestNegativeBinomialGLM:
    """
    Unit tests specific to Negative Binomial GLM.
    """

    @pytest.mark.solver_related
    def test_fit_glm(self, inv_link, request, glm_type, model_instantiation):
        """
        Ensure that the model can be fit with different link functions.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        # intialize to true params
        model.inverse_link_function = inv_link
        model.fit(
            X,
            y,
            init_params={
                "coef": true_params.coef,
                "intercept": true_params.intercept,
                "dispersion": jnp.ones_like(true_params.intercept),
            },
        )

    def test_score_glm(self, inv_link, request, glm_type, model_instantiation):
        """
        Ensure that the model can be scored with different link functions.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model.inverse_link_function = inv_link
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        if is_population_glm_type(glm_type):
            model.dispersion_ = np.ones((y.shape[1]))
        else:
            model.dispersion_ = 1.0
        model.score(X, y)

    def test_simulate_glm(self, inv_link, request, glm_type, model_instantiation):
        """
        Ensure that data can be simulated with different link functions.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model.inverse_link_function = inv_link
        if is_population_glm_type(glm_type):
            model.feature_mask = jnp.ones((X.shape[1], y.shape[1]))
            model.dispersion_ = jnp.ones((y.shape[1]))
        else:
            model.dispersion_ = 1.0
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        ysim, ratesim = model.simulate(jax.random.PRNGKey(123), X)
        assert ysim.shape == y.shape
        assert ratesim.shape == y.shape


@pytest.mark.parametrize("inv_link", [log_softmax])
@pytest.mark.parametrize("glm_type", ["", "population_"])
@pytest.mark.parametrize("model_instantiation", ["classifierGLM_model_instantiation"])
class TestClassifierGLM:
    """
    Unit tests specific to classifier GLM.
    """

    @pytest.mark.solver_related
    def test_fit_glm(self, inv_link, request, glm_type, model_instantiation):
        """
        Ensure that the model can be fit with different link functions.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model.inverse_link_function = inv_link
        model.fit(X, y)

    @pytest.mark.solver_related
    def test_fit_glm_too_few_classes_ok(
        self,
        inv_link,
        request,
        glm_type,
        model_instantiation,
        mock_classifier_glm_optimizer_run,
        mock_classifier_population_glm_optimizer_run,
    ):
        """
        A model whose y holds fewer classes than declared still fits.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model.inverse_link_function = inv_link
        y = jnp.where(y == 2, 1, y)  # reduce to only 2 classes
        # class 2 is now unobserved, so its mean activity sits on the boundary of
        # rate_range and initialization shifts it; the population model reports one
        # (neuron, class) pair per neuron.
        if y.ndim == 1:
            affected = [2]
        else:
            affected = [(neuron, 2) for neuron in range(y.shape[1])]
        with pytest.warns(
            UserWarning,
            match=re.escape(f"Output(s) {affected} have boundary mean activity"),
        ):
            model.fit(X, y)

    @pytest.mark.solver_related
    def test_fit_glm_too_many_classes(
        self, inv_link, request, glm_type, model_instantiation
    ):
        """
        Ensure that the model can be fit with different link functions.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model.inverse_link_function = inv_link
        y = y.at[:10].set(3)  # add another class
        with pytest.raises(ValueError, match=r"Unrecognized label\(s\)"):
            model.fit(X, y)

    def test_score_glm(self, inv_link, request, glm_type, model_instantiation):
        """
        Ensure that the model can be scored with different link functions.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model.inverse_link_function = inv_link
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        if is_population_glm_type(glm_type):
            model.scale_ = np.ones((y.shape[1]))
        else:
            model.scale_ = 1.0
        model.score(X, y)

    def test_simulate_glm(self, inv_link, request, glm_type, model_instantiation):
        """
        Ensure that data can be simulated with different link functions.
        """
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model.inverse_link_function = inv_link
        if is_population_glm_type(glm_type):
            model.feature_mask = jnp.ones((X.shape[1], y.shape[1]))
            model.scale_ = jnp.ones((y.shape[1]))
            shape_log_proba = (X.shape[0], y.shape[1], model.n_classes)
        else:
            model.scale_ = 1.0
            shape_log_proba = (X.shape[0], model.n_classes)
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        ysim, log_proba = model.simulate(jax.random.PRNGKey(123), X)
        assert ysim.shape == y.shape
        assert log_proba.shape == shape_log_proba
        assert jnp.all(ysim == ysim.astype(int))

    @pytest.mark.parametrize(
        "n_classes, expectation",
        [
            (
                0,
                pytest.raises(
                    ValueError, match="The number of classes must be an integer"
                ),
            ),
            (
                1,
                pytest.raises(
                    ValueError, match="The number of classes must be an integer"
                ),
            ),
            (2, does_not_raise()),
            (3, does_not_raise()),
            (
                "2",
                pytest.raises(
                    ValueError, match="The number of classes must be an integer"
                ),
            ),
            (
                -2,
                pytest.raises(
                    ValueError, match="The number of classes must be an integer"
                ),
            ),
            (np.array(2), does_not_raise()),
        ],
    )
    def test_n_classes_kind(
        self,
        inv_link,
        n_classes,
        expectation,
        glm_type,
        model_instantiation,
        request,
    ):
        _, _, model, _, _ = request.getfixturevalue(glm_type + model_instantiation)
        # the constructor accepts labels as well as a count, so it reports malformed
        # input differently; ``test_init_classes`` covers it
        with expectation:
            model.n_classes = n_classes

    @pytest.mark.parametrize(
        "extra_x_dim, expectation",
        [
            (0, does_not_raise()),
            (-1, pytest.raises(ValueError, match="X must be 2-dimensional")),
            (1, pytest.raises(ValueError, match="X must be 2-dimensional")),
        ],
    )
    @pytest.mark.parametrize("xtype", ["", "_pytree"])
    def test_predict_proba_xshape(
        self,
        extra_x_dim,
        expectation,
        inv_link,
        glm_type,
        model_instantiation,
        request,
        xtype,
    ):
        X, _, model, true_params, _ = request.getfixturevalue(
            glm_type + model_instantiation + xtype
        )
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        if extra_x_dim == 1:
            X = jax.tree_util.tree_map(lambda x: np.expand_dims(x, axis=-1), X)
        if extra_x_dim == -1:
            X = jax.tree_util.tree_map(lambda x: x[..., 0], X)
        with expectation:
            model.predict_proba(X)

    @pytest.mark.parametrize(
        "return_type, expectation",
        [
            ("proba", does_not_raise()),
            ("log-proba", does_not_raise()),
            ("invalid", pytest.raises(ValueError, match="Unrecognized return type")),
        ],
    )
    def test_predict_proba_return_type(
        self,
        return_type,
        expectation,
        inv_link,
        glm_type,
        model_instantiation,
        request,
    ):
        X, _, model, true_params, _ = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        with expectation:
            model.predict_proba(X, return_type=return_type)

    @pytest.mark.parametrize(
        "return_type",
        [
            "proba",
            "log-proba",
        ],
    )
    def test_predict_proba_pynapple(
        self,
        return_type,
        inv_link,
        glm_type,
        model_instantiation,
        request,
    ):
        X, _, model, true_params, _ = request.getfixturevalue(
            glm_type + model_instantiation
        )
        X_nap = TsdFrame(t=np.arange(X.shape[0]), d=X)
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        proba_array = model.predict_proba(X, return_type=return_type)
        proba_nap = model.predict_proba(X_nap, return_type=return_type)
        np.testing.assert_array_equal(proba_array, proba_nap.d)

    @pytest.mark.parametrize(
        "X, expectation",
        [
            (np.ones((3, 5)), does_not_raise()),
            (
                {"input_1": np.ones((3, 3)), "input_2": np.ones((3, 2))},
                does_not_raise(),
            ),
            # string type
            (
                "invalid",
                pytest.raises(
                    AttributeError, match="'str' object has no attribute 'shape'"
                ),
            ),
            # wrong number of features
            (
                np.ones((3, 4)),
                pytest.raises(ValueError, match="Inconsistent number of features"),
            ),
            (
                {"input_1": np.ones((3, 1)), "input_2": np.ones((3, 2))},
                pytest.raises(ValueError, match="Inconsistent number of features"),
            ),
        ],
    )
    def test_predict_proba_x_structure(
        self,
        X,
        expectation,
        inv_link,
        glm_type,
        model_instantiation,
        request,
    ):
        if isinstance(X, dict):
            xtype = "_pytree"
        else:
            xtype = ""
        _, _, model, true_params, _ = request.getfixturevalue(
            glm_type + model_instantiation + xtype
        )
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        with expectation:
            model.predict_proba(X)

    @pytest.mark.parametrize(
        "method_name",
        [
            "predict_proba",
            "predict",
            "update",
            "compute_loss",
            "simulate",
            "initialize_params",
            "initialize_optimizer_and_state",
        ],
    )
    def test_must_set_classes_before_calling(
        self,
        method_name,
        inv_link,
        glm_type,
        model_instantiation,
        request,
    ):
        _, _, model, true_params, _ = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model = deepcopy(model)
        model.classes = None

        # superset of all possible required inputs
        input_dict = {
            "X": None,
            "y": None,
            "params": None,
            "random_key": None,
            "feedforward_input": None,
            "opt_state": None,
            "init_params": None,
        }
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        method = getattr(model, method_name)
        required = [
            name
            for name, param in inspect.signature(method).parameters.items()
            if param.default is inspect.Parameter.empty
            and param.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        ]
        expectation = pytest.raises(
            RuntimeError, match=rf"Classes are not set\..*{method_name}"
        )
        with expectation:
            method(**{k: input_dict[k] for k in required})

    def test_predict_to_label(self, inv_link, glm_type, model_instantiation, request):
        X, _, model, true_params, _ = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        model.set_classes(np.arange(model.n_classes))
        y = model.predict(X)
        label = np.array([chr(i) for i in range(ord("a"), ord("a") + model.n_classes)])
        model.set_classes(label)
        y_label = model.predict(X)
        assert set(y_label.flatten()).intersection(label) == set(y_label.flatten())
        for i, l in enumerate(label):
            assert np.array_equal(y_label == l, y == i)

    def test_score_from_label(self, inv_link, glm_type, model_instantiation, request):
        X, y, model, true_params, _ = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        model.set_classes(np.arange(model.n_classes))
        score_regular = model.score(X, y)
        label = np.array([chr(i) for i in range(ord("a"), ord("a") + model.n_classes)])
        model.set_classes(label)
        y_label = model._label_encoder.decode(y)
        score = model.score(X, y_label)
        assert isinstance(score, jnp.ndarray)
        assert jnp.issubdtype(score.dtype, np.floating)
        assert score == score_regular

    def test_fit_from_label(self, inv_link, glm_type, model_instantiation, request):
        X, y, model, true_params, _ = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model_label = deepcopy(model)

        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        model.set_classes(np.arange(model.n_classes))
        model.fit(X, y)

        label = np.array([chr(i) for i in range(ord("a"), ord("a") + model.n_classes)])
        model_label.set_classes(label)
        y_label = model_label._label_encoder.decode(y)
        model_label.fit(X, y_label)
        assert jnp.array_equal(model.coef_, model_label.coef_)
        assert jnp.array_equal(model.intercept_, model_label.intercept_)

    def test_simulate_from_label(
        self, inv_link, glm_type, model_instantiation, request
    ):
        X, _, model, true_params, _ = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept
        model.set_classes(np.arange(model.n_classes))
        y, log_prob = model.simulate(jax.random.PRNGKey(1), X)

        label = np.array([chr(i) for i in range(ord("a"), ord("a") + model.n_classes)])
        model.set_classes(label)
        y_label, log_prob_label = model.simulate(jax.random.PRNGKey(1), X)
        assert jnp.array_equal(model._label_encoder.encode(y_label), y)
        assert jnp.array_equal(log_prob_label, log_prob)

    def test_set_classes_too_many_classes(
        self, inv_link, glm_type, model_instantiation, request
    ):
        """Test that set_classes raises when y has more classes than n_classes."""
        _, _, model, _, _ = request.getfixturevalue(glm_type + model_instantiation)
        model = deepcopy(model)
        # Create labels with more classes than model.n_classes
        too_many = np.arange(model.n_classes + 2)
        with pytest.raises(ValueError, match="Found .* unique class labels"):
            model.set_classes(too_many)

    def test_set_classes_too_few_classes(
        self, inv_link, glm_type, model_instantiation, request
    ):
        """Test that set_classes raises when y has fewer classes than n_classes."""
        _, _, model, _, _ = request.getfixturevalue(glm_type + model_instantiation)
        model = deepcopy(model)
        # Create labels with fewer classes than model.n_classes
        too_few = np.arange(model.n_classes - 1)
        with pytest.raises(ValueError, match="Found only .* unique class labels"):
            model.set_classes(too_few)

    @pytest.mark.parametrize("input_type", [None, "array"])
    def test_set_classes_input_type(
        self, inv_link, glm_type, model_instantiation, request, input_type
    ):
        _, y, model, _, _ = request.getfixturevalue(glm_type + model_instantiation)
        n_classes = deepcopy(model.n_classes)
        if input_type is None:
            inp = input_type
        else:
            inp = y
        assert isinstance(model.set_classes(inp), model.__class__)
        if inp is None:
            assert model.classes is n_classes and not model._label_encoder.declared
        else:
            assert model._label_encoder.declared
            np.testing.assert_array_equal(model.classes, np.unique(np.asarray(inp)))

    def test_derived_classes_refit(
        self,
        inv_link,
        glm_type,
        model_instantiation,
        request,
        mock_classifier_glm_optimizer_run,
        mock_classifier_population_glm_optimizer_run,
    ):
        X, y, model, _, _ = request.getfixturevalue(glm_type + model_instantiation)
        n_classes = model.n_classes
        # fit without setting
        model._label_encoder.declared = False
        model.fit(X, y)
        # fit infers the labels without declaring them, so classes stays the count
        assert model.classes == n_classes
        # change classes re-fit ok
        model.fit(X, y + 1)

        # setting the class then re-fit fails
        model.set_classes(y)
        with pytest.raises(ValueError, match=r"Unrecognized label\(s\)"):
            model.fit(X, y + 1)

        # reset + refit works
        model.classes = None
        model.fit(X, y + 1)

        # reset in from a different path
        model.set_classes(y)
        model.set_classes(None)
        model.fit(X, y + 1)

    def test_encode_invalid_label_raises(
        self, inv_link, glm_type, model_instantiation, request
    ):
        """Test that encoding an unknown label raises ValueError."""
        X, y, model, true_params, _ = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model = deepcopy(model)
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept

        # Set up string labels
        label = np.array([chr(i) for i in range(ord("a"), ord("a") + model.n_classes)])
        model.set_classes(label)

        # Create y with an invalid label
        if is_population_glm_type(glm_type):
            y_invalid = np.full(y.shape, "z")  # 'z' is not in labels
        else:
            y_invalid = np.array(["z"] * len(y))

        with pytest.raises(ValueError, match="Unrecognized label"):
            model.score(X, y_invalid)

    def test_non_contiguous_integer_labels(
        self, inv_link, glm_type, model_instantiation, request
    ):
        """Test that non-contiguous integer labels work correctly."""
        X, y, model, true_params, _ = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model_nc = deepcopy(model)

        # Fit with default labels first
        model.fit(X, y)

        # Use non-contiguous integers like [5, 10, 15] instead of [0, 1, 2]
        nc_labels = np.array([5 + i * 5 for i in range(model.n_classes)])
        y_nc = nc_labels[y]  # Map 0->5, 1->10, 2->15, etc.
        model_nc.set_classes(y_nc)
        model_nc.fit(X, y_nc)

        # Coefficients should be the same
        assert jnp.allclose(model.coef_, model_nc.coef_, atol=1e-5)
        assert jnp.allclose(model.intercept_, model_nc.intercept_, atol=1e-5)

        # Predictions should use the non-contiguous labels
        pred_nc = model_nc.predict(X)
        pred = model.predict(X)
        assert jnp.array_equal(pred_nc, nc_labels[pred])

    def test_compute_loss_with_labels(
        self, inv_link, glm_type, model_instantiation, request
    ):
        """Test that compute_loss works with custom labels."""
        X, y, model, true_params, _ = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model = deepcopy(model)
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept

        # Compute loss with default labels
        model.set_classes(np.arange(model.n_classes))
        loss_default = model.compute_loss(
            {"coef": model.coef_, "intercept": model.intercept_}, X, y
        )

        # Compute loss with string labels
        label = np.array([chr(i) for i in range(ord("a"), ord("a") + model.n_classes)])
        model.set_classes(label)
        y_label = model._label_encoder.decode(y)
        loss_label = model.compute_loss(
            {"coef": model.coef_, "intercept": model.intercept_}, X, y_label
        )

        assert jnp.allclose(loss_default, loss_label)

    @pytest.mark.parametrize("return_type", ["proba", "log-proba"])
    def test_predict_proba_with_labels(
        self, inv_link, glm_type, model_instantiation, request, return_type
    ):
        """Test that predict_proba works correctly with custom labels."""
        X, y, model, true_params, _ = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model = deepcopy(model)
        model.coef_ = true_params.coef
        model.intercept_ = true_params.intercept

        # Get probabilities with default labels
        model.set_classes(np.arange(model.n_classes))
        proba_default = model.predict_proba(X, return_type=return_type)

        # Get probabilities with string labels
        label = np.array([chr(i) for i in range(ord("a"), ord("a") + model.n_classes)])
        model.set_classes(label)
        proba_label = model.predict_proba(X, return_type=return_type)

        # Probabilities should be identical (only label interpretation changes)
        assert jnp.allclose(proba_default, proba_label)

    @pytest.mark.parametrize(
        "classes, expectation",
        [
            (3, does_not_raise()),
            (np.int64(3), does_not_raise()),
            (np.array(2), does_not_raise()),
            (np.array(["a", "b", "c", "d"]), does_not_raise()),
            (["a", "b", "c", "d"], does_not_raise()),
            (("a", "b", "c", "d"), does_not_raise()),
            (
                [["a", "b", "c", "d"]],
                pytest.raises(ValueError, match="``classes`` must be a"),
            ),
            ({"a": 1}, pytest.raises(ValueError, match="``classes`` must be a")),
            ("abc", pytest.raises(ValueError, match="``classes`` must be a")),
            ("2", pytest.raises(ValueError, match="``classes`` must be a")),
        ],
    )
    def test_init_classes(
        self, expectation, classes, inv_link, glm_type, model_instantiation, request
    ):
        _, _, model, _, _ = request.getfixturevalue(glm_type + model_instantiation)
        with expectation:
            model.__class__(classes=classes)

    @pytest.mark.parametrize(
        "classes",
        [
            3,
            np.array(["a", "b", "c", "d"]),
            ["a", "b", "c", "d"],
            ("a", "b", "c", "d"),
        ],
    )
    def test_sklearn_clone(
        self, classes, inv_link, glm_type, model_instantiation, request
    ):
        _, _, model, _, _ = request.getfixturevalue(glm_type + model_instantiation)
        model = model.__class__(classes=classes)
        cloned = sklearn.clone(model)
        np.testing.assert_array_equal(cloned.classes, model.classes)
        # a count leaves the labels to be inferred by fit, an array declares them;
        # the clone must agree, or it accepts a y the original rejects
        assert cloned._label_encoder.declared == model._label_encoder.declared

    def test_initialize_params_stale_feature_mask_raises(
        self, inv_link, glm_type, model_instantiation, request
    ):
        """initialize_params raises when a stale array feature_mask is incompatible with the new X structure."""
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation
        )
        model._feature_mask = jnp.ones_like(true_params.coef)
        X_pytree = {"a": X[:, : X.shape[1] // 2], "b": X[:, X.shape[1] // 2 :]}
        with pytest.raises(TypeError, match="feature_mask"):
            model.initialize_params(X_pytree, y)


def test_glm_public_api_matches_subclasses():
    import nemos as nmo
    from nemos.base_regressor import BaseRegressor

    # Public contract of the module
    public = set(nmo.glm.__all__)

    # All GLM subclasses exposed through the namespace
    glm_subclasses = {
        name
        for name, obj in inspect.getmembers(nmo.glm, inspect.isclass)
        if issubclass(obj, BaseRegressor)
    }

    # Known public names that are not direct subclasses (if any)
    exceptions = set()  # Add names here if needed

    expected_public = glm_subclasses.union(exceptions)

    assert public == expected_public, (
        f"\nPublic API mismatch in nemos.glm\n"
        f"Missing from __all__: {expected_public - public}\n"
        f"Unexpected in __all__: {public - expected_public}"
    )


@pytest.mark.parametrize(
    "model_instantiation",
    [
        "poissonGLM",
        "classifierGLM",
        "population_poissonGLM",
        "population_classifierGLM",
    ],
)
@pytest.mark.parametrize("solver_name", [None, "LBFGS", "Newton"])
def test_glm_set_solver_name_invalidates(solver_name, model_instantiation, request):
    X, y, model, params, state = request.getfixturevalue(
        model_instantiation + "_model_instantiation"
    )

    # Update solver
    model.solver_name = solver_name

    # Verify invalidated solver
    assert model._solver is None
    assert model._solver_loss_fun is None
    assert model._optimizer_init_state is None
    assert model._optimizer_update is None
    assert model._optimizer_run is None
    with pytest.raises(
        RuntimeError, match="Attempt at update when solver was in invalid state."
    ):
        model.update(params, state, X, y)


@pytest.mark.parametrize(
    "model_instantiation",
    [
        "poissonGLM",
        "classifierGLM",
        "population_poissonGLM",
        "population_classifierGLM",
    ],
)
@pytest.mark.parametrize("solver_name", [None, "LBFGS", "Newton"])
def test_glm_set_solver_name_recovers(solver_name, model_instantiation, request):
    X, y, model, params, _ = request.getfixturevalue(
        model_instantiation + "_model_instantiation"
    )

    # Update solver
    model.solver_name = solver_name

    # Verify reinitialisation fixes it
    init_state = model.initialize_optimizer_and_state(
        {
            "coef": params.coef,
            "intercept": params.intercept,
        },
        X,
        y,
    )
    with does_not_raise():
        model.update(
            {
                "coef": params.coef,
                "intercept": params.intercept,
            },
            init_state,
            X,
            y,
        )


@pytest.mark.parametrize(
    "model_instantiation",
    [
        "poissonGLM",
        "classifierGLM",
        "population_poissonGLM",
        "population_classifierGLM",
    ],
)
def test_glm_set_solver_kwargs_invalidates(model_instantiation, request):
    X, y, model, params, state = request.getfixturevalue(
        model_instantiation + "_model_instantiation"
    )

    # Update solver kwargs
    model.solver_kwargs = {"maxiter": 2000}

    # Verify invalidated solver
    assert model._solver is None
    assert model._solver_loss_fun is None
    assert model._optimizer_init_state is None
    assert model._optimizer_update is None
    assert model._optimizer_run is None
    with pytest.raises(
        RuntimeError, match="Attempt at update when solver was in invalid state."
    ):
        model.update(params, state, X, y)


@pytest.mark.parametrize(
    "model_instantiation",
    [
        "poissonGLM",
        "classifierGLM",
        "population_poissonGLM",
        "population_classifierGLM",
    ],
)
def test_glm_set_solver_kwargs_recovers(model_instantiation, request):
    X, y, model, params, _ = request.getfixturevalue(
        model_instantiation + "_model_instantiation"
    )

    # Update solver kwargs
    model.solver_kwargs = {"maxiter": 2000}

    # Verify reinitialisation fixes it
    init_state = model.initialize_optimizer_and_state(
        {
            "coef": params.coef,
            "intercept": params.intercept,
        },
        X,
        y,
    )
    with does_not_raise():
        model.update(
            {
                "coef": params.coef,
                "intercept": params.intercept,
            },
            init_state,
            X,
            y,
        )


@pytest.mark.parametrize(
    "model_instantiation",
    [
        "poissonGLM",
        "classifierGLM",
        "population_poissonGLM",
        "population_classifierGLM",
    ],
)
def test_glm_set_regularizer_invalidates(model_instantiation, request):
    X, y, model, params, state = request.getfixturevalue(
        model_instantiation + "_model_instantiation"
    )

    # Update regularizer
    model.regularizer = "Ridge"

    # Verify invalidated solver
    assert model._solver is None
    assert model._solver_loss_fun is None
    assert model._optimizer_init_state is None
    assert model._optimizer_update is None
    assert model._optimizer_run is None
    with pytest.raises(
        RuntimeError, match="Attempt at update when solver was in invalid state."
    ):
        model.update(params, state, X, y)


@pytest.mark.parametrize(
    "model_instantiation",
    [
        "poissonGLM",
        "classifierGLM",
        "population_poissonGLM",
        "population_classifierGLM",
    ],
)
def test_glm_set_regularizer_recovers(model_instantiation, request):
    X, y, model, params, _ = request.getfixturevalue(
        model_instantiation + "_model_instantiation"
    )

    # Update regularizer
    model.regularizer = "Ridge"

    # Verify reinitialisation fixes it
    init_state = model.initialize_optimizer_and_state(
        {
            "coef": params.coef,
            "intercept": params.intercept,
        },
        X,
        y,
    )
    with does_not_raise():
        model.update(
            {
                "coef": params.coef,
                "intercept": params.intercept,
            },
            init_state,
            X,
            y,
        )


@pytest.mark.parametrize(
    "model_instantiation",
    [
        "poissonGLM",
        "classifierGLM",
        "population_poissonGLM",
        "population_classifierGLM",
    ],
)
def test_glm_set_regularizer_strength_invalidates(model_instantiation, request):
    X, y, model, params, state = request.getfixturevalue(
        model_instantiation + "_model_instantiation"
    )

    # Update regularizer strength
    model.regularizer_strength = 0.2

    # Verify invalidated solver
    assert model._solver is None
    assert model._solver_loss_fun is None
    assert model._optimizer_init_state is None
    assert model._optimizer_update is None
    assert model._optimizer_run is None
    with pytest.raises(
        RuntimeError, match="Attempt at update when solver was in invalid state."
    ):
        model.update(params, state, X, y)


@pytest.mark.parametrize(
    "model_instantiation",
    [
        "poissonGLM",
        "classifierGLM",
        "population_poissonGLM",
        "population_classifierGLM",
    ],
)
def test_glm_set_regularizer_strength_recovers(model_instantiation, request):
    X, y, model, params, _ = request.getfixturevalue(
        model_instantiation + "_model_instantiation"
    )

    # Update regularizer strength
    model.regularizer_strength = 0.2

    # Verify reinitialisation fixes it
    init_state = model.initialize_optimizer_and_state(
        {
            "coef": params.coef,
            "intercept": params.intercept,
        },
        X,
        y,
    )
    with does_not_raise():
        model.update(
            {
                "coef": params.coef,
                "intercept": params.intercept,
            },
            init_state,
            X,
            y,
        )


@pytest.mark.parametrize(
    "model_instantiation",
    [
        "poissonGLM",
        "classifierGLM",
        "population_poissonGLM",
        "population_classifierGLM",
    ],
)
def test_glm_set_observation_model_invalidates(model_instantiation, request):
    X, y, model, params, state = request.getfixturevalue(
        model_instantiation + "_model_instantiation"
    )

    # Update observation model
    model.observation_model = "GammaObservations"

    # Verify invalidated solver
    assert model._solver is None
    assert model._solver_loss_fun is None
    assert model._optimizer_init_state is None
    assert model._optimizer_update is None
    assert model._optimizer_run is None
    with pytest.raises(
        RuntimeError, match="Attempt at update when solver was in invalid state."
    ):
        model.update(params, state, X, y)


@pytest.mark.parametrize(
    "model_instantiation",
    [
        "poissonGLM",
        "classifierGLM",
        "population_poissonGLM",
        "population_classifierGLM",
    ],
)
def test_glm_set_observation_model_recovers(model_instantiation, request):
    X, y, model, params, _ = request.getfixturevalue(
        model_instantiation + "_model_instantiation"
    )

    # Update observation model
    model.observation_model = "GammaObservations"

    # Verify reinitialisation fixes it
    init_state = model.initialize_optimizer_and_state(
        {
            "coef": params.coef,
            "intercept": params.intercept,
        },
        X,
        y,
    )
    with does_not_raise():
        model.update(
            {
                "coef": params.coef,
                "intercept": params.intercept,
            },
            init_state,
            X,
            y,
        )


@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("glm_type", ["", "population_"])
@pytest.mark.parametrize(
    "model_instantiation",
    [
        "gaussianGLM_model_instantiation",
        "poissonGLM_model_instantiation",
        "gammaGLM_model_instantiation",
        "bernoulliGLM_model_instantiation",
        "negativeBinomialGLM_model_instantiation",
        "classifierGLM_model_instantiation",
    ],
)
class TestFixParams:
    def fix_param_names(self, obs):
        """A corner-case design matrix (n, p), selected by indirect parametrization."""
        all_pars = ["coef", "intercept"] + [
            k for k, v in obs.extra_params.items() if not v.separable
        ]
        combs = [v for v in itertools.combinations(all_pars, 1)] + [
            v for v in itertools.combinations(all_pars, 2)
        ]
        for k in range(3, len(all_pars) + 1):
            combs += [v for v in itertools.combinations(all_pars, 3)]
        return combs

    @pytest.mark.parametrize("input_type", ["_pytree", ""])
    def test_fit(
        self, fit_intercept, glm_type, model_instantiation, request, input_type
    ):
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation + input_type
        )
        model.fit_intercept = fit_intercept
        model.solver_kwargs = {"maxiter": 1}
        params = model.initialize_params(X, y)
        fix_combs = self.fix_param_names(model.observation_model)
        for par_names in fix_combs:
            print(par_names)
            copy_model = deepcopy(model)
            fix = params.copy()
            fix = {k: v for k, v in fix.items() if k not in par_names}
            if "coef" in fix and isinstance(fix["coef"], dict):
                fix["coef"][next(k for k in fix["coef"].keys())] = None
            copy_model.fix_params = fix
            copy_model.fit(X, y)
            fit_dict = copy_model._get_param_dict()
            fit_dict_compare = {
                k: eqx.filter(
                    fit_dict[k],
                    jax.tree_util.tree_map(
                        lambda x: x is not None, v, is_leaf=lambda x: x is None
                    ),
                )
                for k, v in fix.items()
            }
            jax.tree_util.tree_map(np.testing.assert_array_equal, fit_dict_compare, fix)

    @pytest.mark.parametrize("input_type", ["_pytree", ""])
    def test_update(
        self, fit_intercept, glm_type, model_instantiation, request, input_type
    ):
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation + input_type
        )
        model.fit_intercept = fit_intercept
        model.solver_kwargs = {"maxiter": 1}
        params = model.initialize_params(X, y)
        fix_combs = self.fix_param_names(model.observation_model)
        for par_names in fix_combs:
            print(par_names)
            copy_model = deepcopy(model)
            fix = deepcopy(params)
            fix = {k: v for k, v in fix.items() if k not in par_names}
            if "coef" in fix and isinstance(fix["coef"], dict):
                fix["coef"][next(k for k in fix["coef"].keys())] = None
            copy_model.fix_params = fix
            state = copy_model.initialize_optimizer_and_state(params, X, y)
            copy_model.update(params, state, X, y)
            fit_dict = copy_model._get_param_dict()
            fit_dict_compare = {
                k: eqx.filter(
                    fit_dict[k],
                    jax.tree_util.tree_map(
                        lambda x: x is not None, v, is_leaf=lambda x: x is None
                    ),
                )
                for k, v in fix.items()
            }
            jax.tree_util.tree_map(np.testing.assert_array_equal, fit_dict_compare, fix)

    @pytest.mark.parametrize("input_type", ["_pytree", ""])
    @pytest.mark.requires_x64
    def test_compute_loss(
        self, fit_intercept, glm_type, model_instantiation, request, input_type
    ):
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation + input_type
        )
        model.fit_intercept = fit_intercept
        model.solver_kwargs = {"maxiter": 1}
        params = model.initialize_params(X, y)
        fix_combs = self.fix_param_names(model.observation_model)
        for par_names in fix_combs:
            print(par_names)
            copy_model = deepcopy(model)
            fix = deepcopy(params)
            fix = {k: v for k, v in fix.items() if k not in par_names}
            if "coef" in fix and isinstance(fix["coef"], dict):
                fix["coef"][next(k for k in fix["coef"].keys())] = None
            copy_model.fix_params = fix
            expand_fix = {
                k: (
                    fix[k]
                    if k in fix
                    else jax.tree_util.tree_map(lambda _: None, params[k])
                )
                for k in params.keys()
            }
            fixed, active = eqx.partition(
                params,
                jax.tree_util.tree_map(
                    lambda x: x is not None, expand_fix, is_leaf=lambda x: x is None
                ),
            )
            fixed = jax.tree_util.tree_map(lambda x: x + 1, fixed)
            param_modified = eqx.combine(active, fixed)
            val = copy_model.compute_loss(param_modified, X, y)
            val_orig = model.compute_loss(params, X, y)
            np.testing.assert_array_equal(val, val_orig)

    @pytest.mark.parametrize("input_type", ["_pytree", ""])
    def test_stochastic_fit(
        self, fit_intercept, glm_type, model_instantiation, request, input_type
    ):
        X, y, model, true_params, firing_rate = request.getfixturevalue(
            glm_type + model_instantiation + input_type
        )
        model.fit_intercept = fit_intercept
        # set up in stochastic fits
        model.solver_name = "GradientDescent[optimistix]"
        model.solver_kwargs = {"stepsize": 0.001, "acceleration": False, "maxiter": 1}
        params = model.initialize_params(X, y)
        fix_combs = self.fix_param_names(model.observation_model)
        loader = ArrayDataLoader(X, y, batch_size=100)
        for par_names in fix_combs:
            print(par_names)
            copy_model = deepcopy(model)
            fix = params.copy()
            fix = {k: v for k, v in fix.items() if k not in par_names}
            if "coef" in fix and isinstance(fix["coef"], dict):
                fix["coef"][next(k for k in fix["coef"].keys())] = None
            copy_model.fix_params = fix
            copy_model.stochastic_fit(loader)
            fit_dict = copy_model._get_param_dict()
            fit_dict_compare = {
                k: eqx.filter(
                    fit_dict[k],
                    jax.tree_util.tree_map(
                        lambda x: x is not None, v, is_leaf=lambda x: x is None
                    ),
                )
                for k, v in fix.items()
            }
            jax.tree_util.tree_map(np.testing.assert_array_equal, fit_dict_compare, fix)
