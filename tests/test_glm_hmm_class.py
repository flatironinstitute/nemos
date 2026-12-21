"""Tests for GLMHMM.fit and related fit-path validation."""

import inspect
import itertools
import math
import warnings
from contextlib import nullcontext as does_not_raise
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pynapple as nap
import pytest
from tests.conftest import instantiate_glm_hmm_func

import nemos as nmo
from nemos._observation_model_builder import (
    AVAILABLE_OBSERVATION_MODELS,
    instantiate_observation_model,
)
from nemos.glm.params import GLMParams
from nemos.glm_hmm.glm_hmm import GLMHMM
from nemos.glm_hmm.params import GLMHMMParams
from nemos.glm_hmm.validation import GLMHMMValidator
from nemos.hmm.expectation_maximization import EMState
from nemos.hmm.hmm import FORWARD_BACKWARD, BaseHMM
from nemos.hmm.params import HMMParams
from nemos.regularizer import Ridge, UnRegularized
from nemos.utils import _get_name

# ---------------------------------------------------------------------------
# Parametrize lists: GLMHMM only, single obs_model (Bernoulli).
# Extend obs_model list here when more observation models are implemented.
# ---------------------------------------------------------------------------

INSTANTIATE_MODEL_ONLY = [
    {"model": "GLMHMM", "obs_model": "Bernoulli", "simulate": False}
]
INSTANTIATE_MODEL_AND_SIMULATE = [
    {"model": "GLMHMM", "obs_model": "Bernoulli", "simulate": True}
]

DEFAULT_GLM_COEF_SHAPE = {
    "GLMHMM": (2, 3),  # (n_features, n_states)
}

N_STATES = 3
N_FEATURES = 2


# ---------------------------------------------------------------------------
# Shared helper: build a valid dict of init params from the fixture
# ---------------------------------------------------------------------------


def _init_params_from_fixture(fixture):
    params = {
        "coef": fixture.params.model_params.coef,
        "intercept": fixture.params.model_params.intercept,
        "initial_prob": jnp.exp(fixture.params.hmm_params.log_initial_prob),
        "transition_prob": jnp.exp(fixture.params.hmm_params.log_transition_prob),
    }
    for key in fixture.model.observation_model.extra_params.keys():
        value = fixture.params.model_params.obs_params[key]
        params[key] = fixture.model.observation_model.extra_params[key].map_from(value)
    return params


# ---------------------------------------------------------------------------
# test_get_fit_attrs
# ---------------------------------------------------------------------------


def fit_attrs_extras():
    expected_attr_extras = []
    for obs_name in AVAILABLE_OBSERVATION_MODELS:
        obs = instantiate_observation_model(obs_name)
        expected_attr_extras.append(
            (obs_name, [k + "_" for k in obs.extra_params.keys()])
        )
    return expected_attr_extras


def to_pynapple(*args):
    new_args = []
    flat, struct = jax.tree_util.tree_flatten(args)
    for a in flat:
        if a.ndim == 1:
            cls = nap.Tsd
        elif a.ndim == 2:
            cls = nap.TsdFrame
        else:
            cls = nap.TsdTensor
        new_args.append(cls(np.arange(len(a)), a))
    return jax.tree_util.tree_unflatten(struct, new_args)


@pytest.mark.parametrize(
    "instantiate_base_regressor_subclass", INSTANTIATE_MODEL_ONLY, indirect=True
)
@pytest.mark.parametrize("obs_model, extras", fit_attrs_extras())
def test_get_fit_attrs(
    instantiate_base_regressor_subclass, mock_glm_hmm_optimizer_run, obs_model, extras
):
    """_get_fit_state returns all-None before fit, all non-None after fit."""
    fixture = instantiate_base_regressor_subclass
    expected_state = {
        "coef_": None,
        "dof_resid_": None,
        "initial_prob_": None,
        "intercept_": None,
        "solver_state_": None,
        "transition_prob_": None,
    }
    expected_state.update({k: None for k in extras})
    model = fixture.model
    model.observation_model = obs_model
    assert fixture.model._get_fit_state() == expected_state
    model.fit(fixture.X, fixture.y)
    state = model._get_fit_state()
    assert state.keys() == expected_state.keys()
    n_features = fixture.X.shape[1]
    assert state["coef_"].shape == (n_features, N_STATES)
    assert state["intercept_"].shape == (N_STATES,)
    assert state["initial_prob_"].shape == (N_STATES,)
    assert jnp.allclose(state["initial_prob_"].sum(), 1.0)
    assert state["transition_prob_"].shape == (N_STATES, N_STATES)
    assert jnp.allclose(state["transition_prob_"].sum(axis=-1), jnp.ones(N_STATES))
    assert float(jnp.squeeze(state["dof_resid_"])) > 0
    # mock returns SimpleNamespace(iterations=1, converged=True)
    assert state["solver_state_"].iterations == 1
    assert state["solver_state_"].converged is True
    # extras (assume open for now, the range border is not specified in the extra_params
    # metadata, but scale and dispersion has to be 0 < val < inf)
    for k in extras:
        val = state[k]
        assert val.shape == (N_STATES,)
        range_val = model.observation_model.extra_params[k[:-1]].range
        assert jnp.all(val > range_val[0])
        assert jnp.all(val < range_val[1])


@pytest.mark.parametrize(
    "obs_before, obs_after",
    list(itertools.combinations(AVAILABLE_OBSERVATION_MODELS, 2)),
)
def test_obs_model_setter_reconfig_param_names_by_string(obs_before, obs_after):
    model = nmo.glm_hmm.GLMHMM(3, obs_before)
    expected = set(
        ["coef", "intercept", "initial_prob", "transition_prob"]
        + [k for k in model.observation_model.extra_params]
    )
    assert set(model.param_names) == expected
    model.observation_model = obs_after
    expected = set(
        ["coef", "intercept", "initial_prob", "transition_prob"]
        + [k for k in model.observation_model.extra_params]
    )
    assert set(model.param_names) == expected

    # via set params
    model = nmo.glm_hmm.GLMHMM(3, obs_before)
    model.set_params(observation_model=obs_after)
    expected = set(
        ["coef", "intercept", "initial_prob", "transition_prob"]
        + [k for k in model.observation_model.extra_params]
    )
    assert set(model.param_names) == expected


@pytest.mark.parametrize(
    "obs_before, obs_after",
    list(itertools.combinations(AVAILABLE_OBSERVATION_MODELS, 2)),
)
def test_obs_model_setter_reconfig_param_names_by_object(obs_before, obs_after):
    model = nmo.glm_hmm.GLMHMM(3, obs_before)
    expected = set(
        ["coef", "intercept", "initial_prob", "transition_prob"]
        + [k for k in model.observation_model.extra_params]
    )
    assert set(model.param_names) == expected
    model.observation_model = instantiate_observation_model(obs_after)
    expected = set(
        ["coef", "intercept", "initial_prob", "transition_prob"]
        + [k for k in model.observation_model.extra_params]
    )
    assert set(model.param_names) == expected

    # via set params
    model = nmo.glm_hmm.GLMHMM(3, obs_before)
    model.set_params(observation_model=instantiate_observation_model(obs_after))
    expected = set(
        ["coef", "intercept", "initial_prob", "transition_prob"]
        + [k for k in model.observation_model.extra_params]
    )
    assert set(model.param_names) == expected


# ---------------------------------------------------------------------------
# TestGLMHMM — fit-method tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "instantiate_base_regressor_subclass", INSTANTIATE_MODEL_AND_SIMULATE, indirect=True
)
class TestGLMHMM:
    """Unit tests for GLMHMM.fit that are observation-model-agnostic."""

    @pytest.mark.requires_x64
    def test_fit_accepts_bool_y(self, instantiate_base_regressor_subclass):
        """Test that bool array are valid inputs.

        Notes
        -----
        The test requires x64 to generate a corner case. The initialization function
        for the intercept calls a``jnp.nanmean``, which for bool arrays returns x32
        regardless of the jax configuration.
        If we do not cast y to float (inheriting the dtype from the configurations)
        the dtype change will raise at compilation time. This bug emerges only if the
        jax configuration is enabling x64, otherwise everything would remain x32 and
        the compilation would not raise.
        """
        fixture = instantiate_base_regressor_subclass
        n = 10
        X = fixture.X[:n]
        y = fixture.y[:n]
        y = y.astype(bool)
        fixture.model.fit(X, y)

    def test_fit_pynapple_tsd(self, instantiate_base_regressor_subclass):
        """Pynapple TSD/TsdFrame accepted; session boundaries affect the fit."""
        fixture = instantiate_base_regressor_subclass

        n = 50
        X_np = fixture.X[:n]
        y_np = fixture.y[:n]
        X_nap = nap.TsdFrame(t=np.arange(n, dtype=float), d=X_np)
        y_nap = nap.Tsd(t=np.arange(n, dtype=float), d=y_np)

        init_params = _init_params_from_fixture(fixture)

        # Pynapple TSD/TsdFrame input accepted; all fit attributes set afterwards
        model_pynap = fixture.model
        model_pynap.fit(X_nap, y_nap, init_params=init_params)
        state = model_pynap._get_fit_state()
        n_features = X_np.shape[1]
        assert state["coef_"].shape == (n_features, N_STATES)
        assert state["intercept_"].shape == (N_STATES,)
        assert state["initial_prob_"].shape == (N_STATES,)
        assert jnp.allclose(state["initial_prob_"].sum(), 1.0)
        assert state["transition_prob_"].shape == (N_STATES, N_STATES)
        assert jnp.allclose(state["transition_prob_"].sum(axis=-1), jnp.ones(N_STATES))
        assert float(jnp.squeeze(state["dof_resid_"])) > 0
        assert isinstance(state["solver_state_"], EMState)
        # extras (assume open for now, the range border is not specified in the extra_params
        # metadata, but scale and dispersion has to be 0 < val < inf)
        for k in model_pynap.observation_model.extra_params:
            val = state[k]
            assert val.shape == (N_STATES,)
            range_val = model_pynap.observation_model.extra_params[k[:-1]].range
            assert jnp.all(val > range_val[0])
            assert jnp.all(val < range_val[1])

        # Providing an extra session boundary changes the M-step for initial_prob.
        model_single = deepcopy(fixture.model)
        model_multi = deepcopy(fixture.model)
        is_ns_single = np.zeros(n, dtype=bool)
        is_ns_single[0] = True
        is_ns_multi = np.zeros(n, dtype=bool)
        is_ns_multi[0] = True
        is_ns_multi[n // 2] = True
        model_single.fit(
            X_np, y_np, session_starts=is_ns_single, init_params=init_params
        )
        model_multi.fit(X_np, y_np, session_starts=is_ns_multi, init_params=init_params)
        assert not jnp.array_equal(
            model_single.initial_prob_, model_multi.initial_prob_
        )

    # TODO: remove this test once the k-means is dropped or moved.
    def test_kmeans_initialized_once(
        self, mock_glm_hmm_optimizer_run, instantiate_base_regressor_subclass
    ):
        fixture = instantiate_base_regressor_subclass
        fixture.model.setup(
            scale_init="kmeans",
            glm_params_init="kmeans",
            initial_proba_init="kmeans",
            transition_proba_init="kmeans",
        )
        with patch.object(GLMHMM, "_kmeans_init_class") as MockClass:
            inst = MockClass.return_value
            inst.glm_params.return_value = (
                fixture.params.model_params.coef,
                fixture.params.model_params.intercept,
            )
            inst.scale.return_value = jnp.ones_like(
                fixture.params.model_params.intercept
            )
            inst.initial_probability.return_value = jnp.exp(
                fixture.params.hmm_params.log_initial_prob
            )
            inst.transition_probability.return_value = jnp.exp(
                fixture.params.hmm_params.log_transition_prob
            )
            fixture.model.fit(fixture.X, fixture.y)
            assert MockClass.call_count == 1

    def test_fit_calls_validate_consistency(
        self,
        instantiate_base_regressor_subclass,
        mock_glm_hmm_optimizer_run,
        monkeypatch,
    ):
        """fit() delegates X-vs-params consistency checking to validate_consistency.

        The exhaustive cases (feature count mismatch, shape mismatches) are
        tested directly against the validator in test_glm_hmm_validator.py.
        Here we only verify the delegation contract so that fit() cannot silently
        bypass the consistency check.
        """
        fixture = instantiate_base_regressor_subclass
        calls = _spy_calls(monkeypatch, GLMHMMValidator, "validate_consistency")
        fixture.model.fit(
            fixture.X,
            fixture.y,
            init_params=_init_params_from_fixture(fixture),
        )
        assert len(calls) == 1


@pytest.fixture
def glm_hmm_data():
    """Minimal X, y and valid init_params for GLMHMM with n_states=3, n_features=2."""
    rng = np.random.default_rng(0)
    n, k, s = 100, 2, 3
    X = np.ones((n, k))
    y = np.zeros(n)
    session_starts = jnp.zeros(n, dtype=bool).at[0].set(True)
    y[rng.choice(n, n // 3, replace=False)] = 1.0
    coef = jnp.zeros((k, s))
    intercept = jnp.zeros((s,))
    scale = jnp.ones((s,))
    init_prob = jnp.ones(s) / s
    trans_prob = jnp.ones((s, s)) / s
    return dict(
        X=X,
        y=y,
        session_starts=session_starts,
        init_params=dict(
            coef=coef,
            intercept=intercept,
            scale=scale,
            initial_prob=init_prob,
            transition_prob=trans_prob,
            dispersion=scale,
        ),
        n_states=s,
    )


@pytest.fixture
def glm_hmm_data_pytree():
    """Minimal X, y and valid init_params for GLMHMM with n_states=3, n_features=2."""
    rng = np.random.default_rng(0)
    n, k0, k1, s = 100, 1, 2, 2
    X = {"a": np.ones((n, k0)), "b": np.ones((n, k1))}
    y = np.zeros(n)
    session_starts = jnp.zeros(n, dtype=bool).at[0].set(True)
    y[rng.choice(n, n // 3, replace=False)] = 1.0
    coef = {"a": np.ones((k0, s)), "b": np.ones((k1, s))}
    intercept = jnp.zeros((s,))
    scale = jnp.ones((s,))
    init_prob = jnp.ones(s) / s
    trans_prob = jnp.ones((s, s)) / s
    return dict(
        X=X,
        y=y,
        session_starts=session_starts,
        init_params=dict(
            coef=coef,
            intercept=intercept,
            scale=scale,
            initial_prob=init_prob,
            transition_prob=trans_prob,
            dispersion=scale,
        ),
        n_states=s,
    )


def filter_params(params: dict, model):
    defaults = ["coef", "intercept", "initial_prob", "transition_prob"]
    extras = list(model.observation_model.extra_params.keys())
    return {k: v for k, v in params.items() if k in defaults + extras}


class TestFitInterceptDeferred:
    """Parameter freezing (``fit_intercept``) is not extended to GLM-HMM; the base
    signature change (``frozen_params``) must stay compatible and inert."""

    def test_fit_intercept_not_exposed(self, glm_hmm_data):
        """GLM-HMM does not expose ``fit_intercept`` (freezing is deferred)."""
        model = GLMHMM(n_states=glm_hmm_data["n_states"], observation_model="Bernoulli")
        assert "fit_intercept" not in model.get_params()
        assert not hasattr(model, "fit_intercept")

    def test_initialize_optimizer_accepts_frozen_params(self):
        """``_initialize_optimizer_and_state`` accepts ``frozen_params`` for signature
        compatibility with the base entry points."""
        sig = inspect.signature(GLMHMM._initialize_optimizer_and_state)
        assert "frozen_params" in sig.parameters

    def test_frozen_params_is_ignored(self, glm_hmm_data):
        """Passing a non-None ``frozen_params`` yields the same optimizer state as
        passing None: the GLM-HMM ignores it."""
        model = GLMHMM(n_states=glm_hmm_data["n_states"], observation_model="Bernoulli")
        X, y = glm_hmm_data["X"], glm_hmm_data["y"]
        params = filter_params(glm_hmm_data["init_params"], model)
        casted = model._validator.validate_and_cast_params(params)

        state_none = model._initialize_optimizer_and_state(
            casted, X, y, frozen_params=None
        )
        state_frozen = model._initialize_optimizer_and_state(
            casted, X, y, frozen_params="ignored-sentinel"
        )

        assert isinstance(state_none, EMState) and isinstance(state_frozen, EMState)
        assert state_none.iterations == state_frozen.iterations == 0
        assert bool(state_none.converged) is bool(state_frozen.converged) is False


def _spy_instantiate_solver(monkeypatch):
    """Wrap GLMHMM._instantiate_solver to capture each call's resolved args.

    Returns a list; each entry has resolved ``solver_name``, ``regularizer``,
    and the ``init_params`` passed to the call.
    """
    calls = []
    real = GLMHMM._instantiate_solver

    def spy(self, loss, init_params, solver_name=None, regularizer=None, **kw):
        calls.append(
            {
                "solver_name": (
                    solver_name
                    if solver_name is not None
                    else self.solver_spec.full_name
                ),
                "regularizer": (
                    regularizer if regularizer is not None else self.regularizer
                ),
                "init_params": init_params,
            }
        )
        return real(
            self,
            loss,
            init_params,
            solver_name=solver_name,
            regularizer=regularizer,
            **kw,
        )

    monkeypatch.setattr(GLMHMM, "_instantiate_solver", spy)
    return calls


def _spy_calls(monkeypatch, container, attr_name):
    """Wrap ``container.attr_name`` with a spy that forwards to the real callable.

    Returns a list of ``(args, kwargs)`` tuples per call. Use for any module-level
    function or class method we want to assert was called with given arguments
    without disturbing the real flow.
    """
    calls = []
    real = getattr(container, attr_name)

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(container, attr_name, spy)
    return calls


def _spy_call_order(monkeypatch, container, *attr_names):
    """Wrap several attributes of ``container`` with spies sharing one call log.

    Returns a list holding the name of each attribute in the order it was called,
    forwarding to the real callables. Complements ``_spy_calls``, which logs the
    arguments of a single attribute and so cannot capture the relative order of two.
    """
    order = []

    def make_spy(attr_name, real):
        def spy(*args, **kwargs):
            order.append(attr_name)
            return real(*args, **kwargs)

        return spy

    for attr_name in attr_names:
        monkeypatch.setattr(
            container, attr_name, make_spy(attr_name, getattr(container, attr_name))
        )
    return order


def _make_model_params(n_features, n_states, n_neurons=None, model=None):
    """Build minimal GLM-HMM model params, a GLMParams of zeros. ``n_neurons=None`` for single-neuron."""
    if model is not None and len(model.observation_model.extra_params) != 0:
        extras = {}
        if n_neurons is not None:
            shape = (n_states, n_neurons)
        else:
            shape = (n_states,)
        for k, val in model.observation_model.extra_params.items():
            default = val.map_to(val.default)
            extras[k] = jnp.full(shape, default)
    else:
        extras = None
    if n_neurons is None:
        return GLMParams(
            coef=jnp.zeros((n_features, n_states)),
            intercept=jnp.zeros((n_states,)),
            obs_params=extras,
        )
    return GLMParams(
        coef=jnp.zeros((n_features, n_neurons, n_states)),
        intercept=jnp.zeros((n_neurons, n_states)),
        obs_params=extras,
    )


# Custom init callables exercising every slot's *_custom path. Each returns a
# shape-correct, valid output so fit() can continue without extra mocking.


def _custom_glm_params_init(
    n_states,
    X,
    y,
    inverse_link_function,
    observation_model,
    session_starts,
    random_key,
):
    return jnp.zeros((X.shape[1], n_states)), jnp.zeros((n_states,))


def _custom_scale_init(
    n_states,
    X,
    y,
    inverse_link_function,
    observation_model,
    session_starts,
    random_key,
):
    return jnp.ones((n_states,))


def _custom_initial_proba_init(n_states, X, y, session_starts, random_key):
    return jnp.ones((n_states,)) / n_states


def _custom_transition_proba_init(n_states, X, y, session_starts, random_key):
    return jnp.full((n_states, n_states), 1.0 / n_states)


class TestSolverConfiguration:
    """Verify that _initialize_optimizer_and_state wires EM correctly."""

    @pytest.mark.parametrize(
        "regularizer, solver_name, expected_regularizer_type",
        [
            ("UnRegularized", "LBFGS", UnRegularized),
            ("Ridge", "LBFGS", Ridge),
        ],
    )
    def test_valid_solver_regularizer_combo_smoke(
        self,
        regularizer,
        solver_name,
        expected_regularizer_type,
        glm_hmm_data,
        mock_glm_hmm_optimizer_run,
        monkeypatch,
    ):
        """Valid regularizer+solver pairs wire _instantiate_solver with the right type and name."""
        model = GLMHMM(
            n_states=glm_hmm_data["n_states"],
            regularizer=regularizer,
            solver_name=solver_name,
        )
        calls = _spy_instantiate_solver(monkeypatch)
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )
        assert len(calls) == 1
        primary = calls[0]
        assert isinstance(primary["regularizer"], expected_regularizer_type)
        assert solver_name in primary["solver_name"]

    def test_bernoulli_single_solver_smoke(
        self, glm_hmm_data, mock_glm_hmm_optimizer_run, monkeypatch
    ):
        """Bernoulli (fixed scale) routes through the joint path: one solver call with full params."""
        model = GLMHMM(n_states=glm_hmm_data["n_states"], observation_model="Bernoulli")
        calls = _spy_instantiate_solver(monkeypatch)
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )
        # Fixed scale → else branch in prepare_mstep_update_fn → exactly one solver call.
        assert len(calls) == 1
        # Joint path passes the full GLMParams (coef, intercept, obs_params) to the solver.
        assert isinstance(calls[0]["init_params"], GLMParams)

    def test_gaussian_separable_scale_smoke(
        self, glm_hmm_data, mock_glm_hmm_optimizer_run, monkeypatch
    ):
        """Gaussian (separable scale + analytical update) routes through the separable path."""
        rng = np.random.default_rng(1)
        n, k, s = 100, 2, 3
        X = np.ones((n, k))
        y = rng.standard_normal(n)

        model = GLMHMM(n_states=s, observation_model="Gaussian")
        init_params = filter_params(glm_hmm_data["init_params"], model)
        calls = _spy_instantiate_solver(monkeypatch)
        model.fit(X, y, init_params=init_params)
        # Separable path with analytical scale update → one solver call (params only, no scale).
        assert len(calls) == 1
        # Separable path strips scale from init_params → GLMParams(coef, intercept).
        assert isinstance(calls[0]["init_params"], GLMParams)

    @pytest.mark.parametrize(
        "instantiate_base_regressor_subclass",
        INSTANTIATE_MODEL_AND_SIMULATE,
        indirect=True,
    )
    def test_session_starts_forwarded_to_initialization(
        self,
        instantiate_base_regressor_subclass,
        mock_glm_hmm_optimizer_run,
        monkeypatch,
    ):
        """session_starts passed to fit() reaches _model_specific_initialization."""
        fixture = instantiate_base_regressor_subclass
        n = 50
        X = fixture.X[:n]
        y = fixture.y[:n]
        is_ns = np.zeros(n, dtype=bool)
        is_ns[0] = True
        is_ns[n // 2] = True

        calls = _spy_calls(monkeypatch, GLMHMM, "_model_specific_initialization")
        fixture.model.fit(X, y, session_starts=is_ns)

        assert len(calls) == 1
        args, _ = calls[0]
        # signature: (self, X, y, session_starts)
        forwarded_session_starts = args[3]
        assert forwarded_session_starts is not None
        assert bool(forwarded_session_starts[n // 2])

    @pytest.mark.parametrize(
        "instantiate_base_regressor_subclass",
        INSTANTIATE_MODEL_AND_SIMULATE,
        indirect=True,
    )
    def test_convergence_warning_emitted_when_maxiter_reached(
        self, instantiate_base_regressor_subclass, monkeypatch
    ):
        """RuntimeWarning emitted when solver_state_.iterations == maxiter."""
        fixture = instantiate_base_regressor_subclass
        maxiter = 3
        fixture.model.maxiter = maxiter

        real_init = GLMHMM._initialize_optimizer_and_state

        def patched(self, init_params, data, y):
            result = real_init(self, init_params, data, y)
            self._optimizer_run = lambda p, *_, **__: (
                p,
                SimpleNamespace(iterations=maxiter, converged=False),
            )
            return result

        monkeypatch.setattr(GLMHMM, "_initialize_optimizer_and_state", patched)

        with pytest.warns(RuntimeWarning, match="did not converge"):
            fixture.model.fit(
                fixture.X,
                fixture.y,
                init_params=_init_params_from_fixture(fixture),
            )
        assert fixture.model.solver_state_.iterations == maxiter
        assert fixture.model.solver_state_.converged is False

    @pytest.mark.parametrize(
        "instantiate_base_regressor_subclass",
        INSTANTIATE_MODEL_AND_SIMULATE,
        indirect=True,
    )
    def test_no_convergence_warning_when_converged(
        self, instantiate_base_regressor_subclass, monkeypatch
    ):
        """No RuntimeWarning when solver_state_.iterations < maxiter."""
        fixture = instantiate_base_regressor_subclass
        maxiter = 3
        fixture.model.maxiter = maxiter

        real_init = GLMHMM._initialize_optimizer_and_state

        def patched(self, init_params, data, y):
            result = real_init(self, init_params, data, y)
            self._optimizer_run = lambda p, *_, **__: (
                p,
                SimpleNamespace(iterations=maxiter - 1, converged=True),
            )
            return result

        monkeypatch.setattr(GLMHMM, "_initialize_optimizer_and_state", patched)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fixture.model.fit(
                fixture.X,
                fixture.y,
                init_params=_init_params_from_fixture(fixture),
            )

        convergence_warns = [
            w
            for w in caught
            if issubclass(w.category, RuntimeWarning)
            and "did not converge" in str(w.message)
        ]
        assert len(convergence_warns) == 0
        assert fixture.model.solver_state_.iterations == maxiter - 1
        assert fixture.model.solver_state_.converged is True

    @pytest.mark.parametrize(
        "obs_model, y_factory",
        [
            (
                "Bernoulli",
                lambda n: np.random.default_rng(0).integers(0, 2, n).astype(float),
            ),
            ("Gaussian", lambda n: np.random.default_rng(0).standard_normal(n)),
        ],
        ids=["non-separable-scale", "separable-scale"],
    )
    @pytest.mark.parametrize("array_type", ["numpy", "pynapple"])
    def test_group_lasso_pytree_x_runs_pytree(
        self, obs_model, y_factory, monkeypatch, array_type
    ):
        """GroupLasso with a dict pytree X auto-initializes a pytree mask from coef leaves.

        No explicit mask is provided. GroupLasso.initialize_mask receives the
        solver params with dict-structured coef (because X is a dict) and must
        return a mask whose .coef has the same keys and each leaf has shape
        (n_groups, *coef_leaf_shape) where n_groups == len(coef_leaves).
        """
        n, s = 100, 2
        rng = np.random.default_rng(0)
        X = {"p1": rng.standard_normal((n, 2)), "p2": rng.standard_normal((n, 3))}
        y = y_factory(n)
        if array_type == "pynapple":
            X, y = to_pynapple(X, y)

        captured = {}
        real_initialize_mask = nmo.regularizer.GroupLasso.initialize_mask

        def capturing_initialize_mask(self, params):
            result = real_initialize_mask(self, params)
            captured["mask"] = result
            return result

        monkeypatch.setattr(
            nmo.regularizer.GroupLasso, "initialize_mask", capturing_initialize_mask
        )

        model = GLMHMM(
            n_states=s,
            observation_model=obs_model,
            regularizer="GroupLasso",
            solver_name="ProximalGradient",
            regularizer_strength=0.1,
            maxiter=3,
        )
        model.fit(X, y)

        assert model.coef_ is not None
        assert "mask" in captured
        coef_leaves = jax.tree_util.tree_leaves(model.coef_)
        mask_coef_leaves = jax.tree_util.tree_leaves(captured["mask"].coef)
        # _initialize_subtree_mask groups by trailing dims of each coef leaf:
        # n_groups = sum(math.prod(leaf.shape[1:]) for each leaf).
        # For GLMHMM coef shape (n_states, n_features), shape[1:] = (n_features,),
        # so each feature gets its own group across all states.
        # If the grouping assumption changes (e.g. one group per leaf), update here.
        n_groups = sum(math.prod(c_leaf.shape[1:]) for c_leaf in coef_leaves)
        assert len(mask_coef_leaves) == len(coef_leaves)
        for m_leaf, c_leaf in zip(mask_coef_leaves, coef_leaves):
            assert m_leaf.shape == (n_groups, *c_leaf.shape)

    @pytest.mark.parametrize(
        "obs_model, y_factory",
        [
            (
                "Bernoulli",
                lambda n: np.random.default_rng(0).integers(0, 2, n).astype(float),
            ),
            ("Gaussian", lambda n: np.random.default_rng(0).standard_normal(n)),
        ],
        ids=["non-separable-scale", "separable-scale"],
    )
    @pytest.mark.parametrize("array_type", ["numpy", "pynapple"])
    def test_group_lasso_pytree_x_update_runs_pytree(
        self, obs_model, y_factory, monkeypatch, array_type
    ):
        """GroupLasso with a dict pytree X auto-initializes a pytree mask via update()."""
        n, s = 100, 2
        rng = np.random.default_rng(0)
        X = {"p1": rng.standard_normal((n, 2)), "p2": rng.standard_normal((n, 3))}
        y = y_factory(n)
        if array_type == "pynapple":
            X, y = to_pynapple(X, y)

        session_starts = jnp.zeros(y.shape[0], dtype=bool).at[0].set(True)

        captured = {}
        real_initialize_mask = nmo.regularizer.GroupLasso.initialize_mask

        def capturing_initialize_mask(self, params):
            result = real_initialize_mask(self, params)
            captured["mask"] = result
            return result

        monkeypatch.setattr(
            nmo.regularizer.GroupLasso, "initialize_mask", capturing_initialize_mask
        )

        model = GLMHMM(
            n_states=s,
            observation_model=obs_model,
            regularizer="GroupLasso",
            solver_name="ProximalGradient",
            regularizer_strength=0.1,
        )
        init_params = model.initialize_params(X, y)
        opt_state = model.initialize_optimizer_and_state(init_params, X, y)
        params = init_params
        for _ in range(3):
            params, opt_state = model.update(params, opt_state, X, y, session_starts)

        assert model.coef_ is not None
        assert "mask" in captured
        coef_leaves = jax.tree_util.tree_leaves(model.coef_)
        mask_coef_leaves = jax.tree_util.tree_leaves(captured["mask"].coef)
        n_groups = sum(math.prod(c_leaf.shape[1:]) for c_leaf in coef_leaves)
        assert len(mask_coef_leaves) == len(coef_leaves)
        for m_leaf, c_leaf in zip(mask_coef_leaves, coef_leaves):
            assert m_leaf.shape == (n_groups, *c_leaf.shape)


# ---------------------------------------------------------------------------
# Shared stub: replace GLMHMM._simulate with a no-op returning dummy arrays.
# Used by delegation tests that need simulate() to complete without running EM.
# ---------------------------------------------------------------------------


@pytest.fixture
def stub_glmhmm_simulate(monkeypatch):
    """Return a factory that patches GLMHMM._simulate to return dummy arrays of size n."""

    def _stub(n):
        dummy = jnp.zeros(n)
        monkeypatch.setattr(GLMHMM, "_simulate", lambda *_, **__: (dummy, dummy, dummy))

    return _stub


# ---------------------------------------------------------------------------
# TestFitDelegation — fit() calls validate_and_cast_session_starts
# ---------------------------------------------------------------------------


class TestFitDelegation:
    """fit() and simulate() must delegate session-boundary handling to validate_and_cast_session_starts."""

    def test_fit_calls_validate_and_cast_session_starts(
        self, glm_hmm_data, mock_glm_hmm_optimizer_run, monkeypatch
    ):
        n = glm_hmm_data["X"].shape[0]
        default_session_starts = jnp.zeros(n, dtype=bool).at[0].set(True)
        mock = MagicMock(return_value=default_session_starts)
        monkeypatch.setattr(GLMHMMValidator, "validate_and_cast_session_starts", mock)

        model = GLMHMM(n_states=glm_hmm_data["n_states"])
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )

        mock.assert_called_once()

    @pytest.mark.parametrize("array_type", ["numpy", "pynapple"])
    def test_fit_calls_validate_and_cast_session_starts_pytree(
        self, glm_hmm_data_pytree, mock_glm_hmm_optimizer_run, monkeypatch, array_type
    ):
        n = jax.tree_util.tree_leaves(glm_hmm_data_pytree["X"])[0].shape[0]
        X = glm_hmm_data_pytree["X"]
        y = glm_hmm_data_pytree["y"]
        if array_type == "pynapple":
            X, y = to_pynapple(X, y)
        default_session_starts = jnp.zeros(n, dtype=bool).at[0].set(True)
        mock = MagicMock(return_value=default_session_starts)
        monkeypatch.setattr(GLMHMMValidator, "validate_and_cast_session_starts", mock)

        model = GLMHMM(n_states=glm_hmm_data_pytree["n_states"])
        model.fit(
            X,
            y,
            init_params=filter_params(glm_hmm_data_pytree["init_params"], model),
        )

        mock.assert_called_once()

    def test_simulate_calls_validate_and_cast_session_starts(
        self,
        glm_hmm_data,
        mock_glm_hmm_optimizer_run,
        stub_glmhmm_simulate,
        monkeypatch,
    ):
        n = glm_hmm_data["X"].shape[0]
        X = glm_hmm_data["X"]

        model = GLMHMM(n_states=glm_hmm_data["n_states"])
        model.fit(
            X,
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )

        default_session_starts = jnp.zeros(n, dtype=bool).at[0].set(True)
        mock = MagicMock(return_value=default_session_starts)
        monkeypatch.setattr(GLMHMMValidator, "validate_and_cast_session_starts", mock)
        stub_glmhmm_simulate(n)

        model.simulate(jax.random.key(0), X)

        mock.assert_called_once()

    def test_fit_calls_check_is_continuous(
        self, glm_hmm_data, mock_glm_hmm_optimizer_run, monkeypatch
    ):
        """fit() forwards X, y and the cast boundaries to check_is_continuous."""
        calls = _spy_calls(monkeypatch, GLMHMMValidator, "check_is_continuous")

        model = GLMHMM(n_states=glm_hmm_data["n_states"])
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )

        assert len(calls) == 1
        _, kwargs = calls[0]
        assert kwargs["X"] is glm_hmm_data["X"]
        assert kwargs["y"] is glm_hmm_data["y"]
        assert kwargs["session_starts"].shape == (glm_hmm_data["X"].shape[0],)

    def test_simulate_calls_check_is_continuous(
        self,
        glm_hmm_data,
        mock_glm_hmm_optimizer_run,
        stub_glmhmm_simulate,
        monkeypatch,
    ):
        """simulate() checks the feedforward input, with no observations to pair it to."""
        n = glm_hmm_data["X"].shape[0]
        X = glm_hmm_data["X"]

        model = GLMHMM(n_states=glm_hmm_data["n_states"])
        model.fit(
            X,
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )

        calls = _spy_calls(monkeypatch, GLMHMMValidator, "check_is_continuous")
        stub_glmhmm_simulate(n)

        model.simulate(jax.random.key(0), X)

        assert len(calls) == 1
        _, kwargs = calls[0]
        assert kwargs["X"] is X
        assert kwargs["y"] is None

    def test_fit_calls_validate_inputs(
        self, glm_hmm_data, mock_glm_hmm_optimizer_run, monkeypatch
    ):
        """fit() forwards X and y to GLMHMMValidator.validate_inputs."""
        calls = _spy_calls(monkeypatch, GLMHMMValidator, "validate_inputs")
        model = GLMHMM(n_states=glm_hmm_data["n_states"])
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )
        assert len(calls) == 1
        _, kwargs = calls[0]
        assert kwargs["X"] is glm_hmm_data["X"]
        assert kwargs["y"] is glm_hmm_data["y"]

    def test_fit_with_init_params_calls_validate_and_cast_params(
        self, glm_hmm_data, mock_glm_hmm_optimizer_run, monkeypatch
    ):
        """fit(init_params=...) validates the user-provided params via the validator."""
        calls = _spy_calls(monkeypatch, GLMHMMValidator, "validate_and_cast_params")
        model = GLMHMM(n_states=glm_hmm_data["n_states"])
        p0 = filter_params(glm_hmm_data["init_params"], model)
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=p0,
        )
        assert len(calls) == 1
        # args = (validator_self, init_params) when patched on the class
        args, _ = calls[0]
        assert args[1] is p0

    def test_fit_default_init_skips_validate_and_cast_params(
        self, glm_hmm_data, mock_glm_hmm_optimizer_run, monkeypatch
    ):
        """fit(init_params=None) with default initializers bypasses validate_and_cast_params."""
        calls = _spy_calls(monkeypatch, GLMHMMValidator, "validate_and_cast_params")
        model = GLMHMM(n_states=glm_hmm_data["n_states"])
        model.fit(glm_hmm_data["X"], glm_hmm_data["y"])
        assert calls == []

    def test_fit_default_init_calls_generate_glm_hmm_initial_model_params(
        self, glm_hmm_data, mock_glm_hmm_optimizer_run, monkeypatch
    ):
        """fit(init_params=None) routes init through generate_glm_hmm_initial_model_params
        with all positional and keyword arguments propagated from the model."""
        from nemos.glm_hmm import glm_hmm as glm_hmm_module

        calls = _spy_calls(
            monkeypatch, glm_hmm_module, "generate_glm_hmm_initial_model_params"
        )
        model = GLMHMM(n_states=glm_hmm_data["n_states"])
        model.fit(glm_hmm_data["X"], glm_hmm_data["y"])

        assert len(calls) == 1
        args, kwargs = calls[0]
        # positional args: (n_states, X, y)
        assert args[0] == glm_hmm_data["n_states"]
        np.testing.assert_array_equal(args[1], glm_hmm_data["X"])
        np.testing.assert_array_equal(args[2], glm_hmm_data["y"])
        # keyword args: every entry the call site supplies
        assert set(kwargs) == {
            "inverse_link_function",
            "observation_model",
            "session_starts",
            "random_key",
            "init_funcs",
        }
        assert kwargs["inverse_link_function"] is model._inverse_link_function
        assert kwargs["init_funcs"] is model._model_initialization_funcs
        # session_starts: default is a length-n boolean array with first entry True
        n = glm_hmm_data["X"].shape[0]
        expected_session_starts = jnp.zeros(n, dtype=bool).at[0].set(True)
        np.testing.assert_array_equal(kwargs["session_starts"], expected_session_starts)
        # random_key: a jax PRNG key
        assert isinstance(kwargs["random_key"], jax.Array)
        assert kwargs["random_key"].dtype == jax.random.PRNGKey(0).dtype

    @pytest.mark.parametrize(
        "setup_kwargs",
        [
            pytest.param(
                {"glm_params_init": _custom_glm_params_init}, id="glm_params_init"
            ),
            pytest.param({"scale_init": _custom_scale_init}, id="scale_init"),
            pytest.param(
                {"initial_proba_init": _custom_initial_proba_init},
                id="initial_proba_init",
            ),
            pytest.param(
                {"transition_proba_init": _custom_transition_proba_init},
                id="transition_proba_init",
            ),
        ],
    )
    def test_fit_custom_init_func_triggers_validate_and_cast_params(
        self, glm_hmm_data, mock_glm_hmm_optimizer_run, monkeypatch, setup_kwargs
    ):
        """Any custom init function on any of the four slots makes ``validate_params``
        True, so fit(init_params=None) routes through validate_and_cast_params."""
        model = GLMHMM(n_states=glm_hmm_data["n_states"])
        model.setup(**setup_kwargs)
        calls = _spy_calls(monkeypatch, GLMHMMValidator, "validate_and_cast_params")
        model.fit(glm_hmm_data["X"], glm_hmm_data["y"])
        assert len(calls) == 1


# ---------------------------------------------------------------------------
# TestValidationSequence — order of the input validation steps
# ---------------------------------------------------------------------------


VALIDATION_SEQUENCE = [
    method_name for method_name, _ in GLMHMMValidator.inputs_validation_sequence
]


class TestValidationSequence:
    """Every entry point runs the declared inputs_validation_sequence, in order. The
    order is load bearing: check_is_continuous reads the boundaries that
    validate_and_cast_session_starts produces, NaN shifts included, so running it
    earlier would check a session partition other than the one inference uses."""

    def test_declared_sequence(self):
        """The sequence the entry points are expected to run, spelled out."""
        assert VALIDATION_SEQUENCE == [
            "validate_inputs",
            "validate_and_cast_session_starts",
            "check_is_continuous",
        ]

    @pytest.fixture
    def fitted_model(self, glm_hmm_data, mock_glm_hmm_optimizer_run):
        model = GLMHMM(n_states=glm_hmm_data["n_states"])
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )
        return model

    @pytest.fixture
    def fitted_model_pytree(self, glm_hmm_data_pytree, mock_glm_hmm_optimizer_run):
        model = GLMHMM(n_states=glm_hmm_data_pytree["n_states"])
        model.fit(
            glm_hmm_data_pytree["X"],
            glm_hmm_data_pytree["y"],
            init_params=filter_params(glm_hmm_data_pytree["init_params"], model),
        )
        return model

    def test_fit(self, glm_hmm_data, mock_glm_hmm_optimizer_run, monkeypatch):
        order = _spy_call_order(monkeypatch, GLMHMMValidator, *VALIDATION_SEQUENCE)

        model = GLMHMM(n_states=glm_hmm_data["n_states"])
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )

        assert order == VALIDATION_SEQUENCE

    def test_update(self, glm_hmm_data, patch_optimizer_update, monkeypatch):
        patch_optimizer_update(GLMHMM)

        model = GLMHMM(n_states=glm_hmm_data["n_states"])
        X, y, session_starts, init_params = (
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            glm_hmm_data["session_starts"],
            filter_params(glm_hmm_data["init_params"], model),
        )

        # spy before initialize_optimizer_and_state, where validate_inputs is called
        order = _spy_call_order(monkeypatch, GLMHMMValidator, *VALIDATION_SEQUENCE)
        opt_state = model.initialize_optimizer_and_state(init_params, X, y)
        assert order == ["validate_inputs"]

        # spy again after the setup calls, where no validation is expected
        order = _spy_call_order(monkeypatch, GLMHMMValidator, *VALIDATION_SEQUENCE)
        model.update(init_params, opt_state, X, y, session_starts)
        assert order == VALIDATION_SEQUENCE

    @pytest.mark.parametrize(
        "method_name", ["score", "smooth_proba", "filter_proba", "decode_state"]
    )
    def test_inference_methods(
        self, method_name, fitted_model, glm_hmm_data, monkeypatch
    ):
        order = _spy_call_order(monkeypatch, GLMHMMValidator, *VALIDATION_SEQUENCE)

        getattr(fitted_model, method_name)(glm_hmm_data["X"], glm_hmm_data["y"])

        assert order == VALIDATION_SEQUENCE

    @pytest.mark.parametrize(
        "method_name", ["score", "smooth_proba", "filter_proba", "decode_state"]
    )
    @pytest.mark.parametrize("array_type", ["numpy", "pynapple"])
    def test_inference_methods_pytree(
        self,
        method_name,
        fitted_model_pytree,
        glm_hmm_data_pytree,
        monkeypatch,
        array_type,
    ):
        order = _spy_call_order(monkeypatch, GLMHMMValidator, *VALIDATION_SEQUENCE)
        X, y = glm_hmm_data_pytree["X"], glm_hmm_data_pytree["y"]
        if array_type == "pynapple":
            X, y = to_pynapple(X, y)
        getattr(fitted_model_pytree, method_name)(X, y)

        assert order == VALIDATION_SEQUENCE

    def test_simulate(
        self, fitted_model, glm_hmm_data, stub_glmhmm_simulate, monkeypatch
    ):
        stub_glmhmm_simulate(glm_hmm_data["X"].shape[0])
        order = _spy_call_order(monkeypatch, GLMHMMValidator, *VALIDATION_SEQUENCE)

        fitted_model.simulate(jax.random.key(0), glm_hmm_data["X"])

        assert order == VALIDATION_SEQUENCE


# ---------------------------------------------------------------------------
# TestEstimateResidDegreesOfFreedom — exceptions and Lasso branch
# ---------------------------------------------------------------------------


class TestEstimateResidDegreesOfFreedom:
    """Cover the exception path and Lasso dof branch of _estimate_resid_degrees_of_freedom."""

    def test_non_int_n_samples_raises(self, glm_hmm_data, mock_glm_hmm_optimizer_run):
        model = GLMHMM(n_states=glm_hmm_data["n_states"])
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )
        with pytest.raises(
            TypeError, match="`n_samples` must either `None` or of type `int`"
        ):
            model._estimate_resid_degrees_of_freedom(glm_hmm_data["X"], n_samples="bad")

    @pytest.mark.parametrize("array_type", ["numpy", "pynapple"])
    def test_non_int_n_samples_raises_pytree(
        self, glm_hmm_data_pytree, array_type, mock_glm_hmm_optimizer_run
    ):
        model = GLMHMM(n_states=glm_hmm_data_pytree["n_states"])
        X = glm_hmm_data_pytree["X"]
        y = glm_hmm_data_pytree["y"]
        if array_type == "pynapple":
            X, y = to_pynapple(X, y)
        model.fit(
            X,
            y,
            init_params=filter_params(glm_hmm_data_pytree["init_params"], model),
        )
        with pytest.raises(
            TypeError, match="`n_samples` must either `None` or of type `int`"
        ):
            model._estimate_resid_degrees_of_freedom(X, n_samples="bad")

    def test_lasso_dof_uses_nonzero_coef(
        self, glm_hmm_data, mock_glm_hmm_optimizer_run
    ):
        """Lasso branch estimates dof from non-zero coef entries."""
        model = GLMHMM(
            n_states=glm_hmm_data["n_states"],
            regularizer="Lasso",
            solver_name="ProximalGradient",
            regularizer_strength=1.0,
        )
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )
        # Noop optimizer leaves coef at zeros → resid_dof=0.
        # dof_intercept_and_hmm = n_states*1 + (n_states-1) + (n_states-1)*n_states = 3+2+6 = 11
        n_states = glm_hmm_data["n_states"]
        n_samples = glm_hmm_data["X"].shape[0]
        dof_intercept_and_hmm = n_states + (n_states - 1) + (n_states - 1) * n_states
        expected = n_samples - 0 - dof_intercept_and_hmm
        assert model.dof_resid_ == expected


# ---------------------------------------------------------------------------
# TestSimulate — GLMHMM.simulate() method tests
# ---------------------------------------------------------------------------


class TestSimulate:
    """Tests for GLMHMM.simulate()."""

    def test_simulate_calls_validate_and_prepare_inputs_with_y_none(
        self,
        glm_hmm_data,
        mock_glm_hmm_optimizer_run,
        stub_glmhmm_simulate,
        monkeypatch,
    ):
        """simulate() delegates to _validate_and_prepare_inputs with y=None."""
        X = glm_hmm_data["X"]
        n = X.shape[0]
        model = GLMHMM(n_states=glm_hmm_data["n_states"])
        model.fit(
            X,
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )

        mock_vapi = MagicMock(
            return_value=(
                model._get_model_params(),
                jnp.asarray(X),
                None,
                glm_hmm_data["session_starts"],
            )
        )
        monkeypatch.setattr(GLMHMM, "_validate_and_prepare_inputs", mock_vapi)
        stub_glmhmm_simulate(n)

        model.simulate(jax.random.key(0), X)

        mock_vapi.assert_called_once()
        assert (
            mock_vapi.call_args.args[1] is None
        )  # y must be None, not a fake zeros array

    @pytest.mark.parametrize(
        "state_format, expectation",
        [
            ("index", does_not_raise()),
            ("one-hot", does_not_raise()),
            ("invalid", pytest.raises(ValueError, match="Invalid state_format")),
        ],
    )
    def test_simulate_state_format(
        self, state_format, expectation, glm_hmm_data, mock_glm_hmm_optimizer_run
    ):
        """Valid state formats run cleanly; invalid raises ValueError before any computation."""
        model = GLMHMM(n_states=glm_hmm_data["n_states"])
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )
        with expectation:
            model.simulate(
                jax.random.key(0), glm_hmm_data["X"], state_format=state_format
            )

    def test_simulate_output_shapes(self, glm_hmm_data, mock_glm_hmm_optimizer_run):
        """simulate() returns arrays with correct shapes for both state formats."""
        model = GLMHMM(n_states=glm_hmm_data["n_states"])
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )
        X = glm_hmm_data["X"]
        n, n_states = X.shape[0], glm_hmm_data["n_states"]

        activity, rates, states = model.simulate(
            jax.random.key(0), X, state_format="index"
        )
        assert activity.shape[0] == n
        assert rates.shape[0] == n
        assert states.shape == (n,)

        _, _, states_oh = model.simulate(jax.random.key(0), X, state_format="one-hot")
        assert states_oh.shape == (n, n_states)
        assert jnp.all(states_oh.sum(axis=1) == 1)

    def test_simulate_is_deterministic(self, glm_hmm_data, mock_glm_hmm_optimizer_run):
        """Same random key produces identical outputs."""
        model = GLMHMM(n_states=glm_hmm_data["n_states"])
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )
        X = glm_hmm_data["X"]
        key = jax.random.key(42)
        act1, rate1, state1 = model.simulate(key, X)
        act2, rate2, state2 = model.simulate(key, X)
        assert jnp.array_equal(state1, state2)
        assert jnp.array_equal(rate1, rate2)
        assert jnp.array_equal(act1, act2)

    @pytest.mark.parametrize("array_type", ["numpy", "pynapple"])
    def test_simulate_pytree(self, glm_hmm_data_pytree, array_type):
        model = GLMHMM(n_states=glm_hmm_data_pytree["n_states"])
        X = glm_hmm_data_pytree["X"]
        y = glm_hmm_data_pytree["y"]
        if array_type == "pynapple":
            X, y = to_pynapple(X, y)
        model.fit(
            X,
            y,
            init_params=filter_params(glm_hmm_data_pytree["init_params"], model),
        )

        key = jax.random.key(42)
        act1, rate1, state1 = model.simulate(key, X)
        act2, rate2, state2 = model.simulate(key, X)
        assert jnp.array_equal(state1, state2)
        assert jnp.array_equal(rate1, rate2)
        assert jnp.array_equal(act1, act2)

    def test_simulate_forces_first_bin_new_session(
        self, glm_hmm_data, mock_glm_hmm_optimizer_run, monkeypatch
    ):
        """session_starts[0] is always True regardless of what the user passes."""
        model = GLMHMM(n_states=glm_hmm_data["n_states"])
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )
        X = glm_hmm_data["X"]
        n = X.shape[0]
        captured = {}

        def capturing_simulate(self_inner, key, params, data, session_starts):
            captured["session_starts"] = session_starts
            return jnp.zeros(n), jnp.zeros(n), jnp.zeros(n, dtype=int)

        monkeypatch.setattr(GLMHMM, "_simulate", capturing_simulate)
        model.simulate(jax.random.key(0), X, session_starts=jnp.zeros(n, dtype=bool))

        assert bool(captured["session_starts"][0]) is True

    @pytest.mark.parametrize("obs_model", AVAILABLE_OBSERVATION_MODELS)
    def test_simulate_sample_generator_receives_key_rate_scale(
        self, glm_hmm_data, mock_glm_hmm_optimizer_run, monkeypatch, obs_model
    ):
        """_simulate calls obs model sample_generator with scalar key, rate, and scale per step.

        all_rates has shape (n_time_bins, n_states) before the scan; inside simulate_step
        the selected-state slice reduces each to a scalar.  Disable JIT so the scan
        body runs as a Python loop and the spy sees concrete values.
        """
        if obs_model == "Categorical":
            pytest.skip(
                "Categorical observation model not allowed for the GLMHMM class."
            )

        model = GLMHMM(n_states=glm_hmm_data["n_states"], observation_model=obs_model)
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )
        X_short = jnp.ones((2, glm_hmm_data["X"].shape[1]))

        obs_model = model.observation_model
        original = obs_model.sample_generator
        calls = []

        def spy(key, predicted_rate, **extras):
            calls.append(dict(key=key, predicted_rate=predicted_rate, extras=extras))
            return original(key=key, predicted_rate=predicted_rate, **extras)

        monkeypatch.setattr(obs_model, "sample_generator", spy)

        with jax.disable_jit():
            model.simulate(jax.random.key(0), X_short)

        assert len(calls) == 2
        for call in calls:
            # after state selection inside simulate_step, each is a scalar
            assert call["key"].ndim == 0
            assert call["predicted_rate"].ndim == 0
            assert all(x.ndim == 0 for x in jax.tree_util.tree_leaves(call["extras"]))

    @pytest.mark.parametrize("obs_model", AVAILABLE_OBSERVATION_MODELS)
    def test_simulate_maps_extra_parameters(self, glm_hmm_data, monkeypatch, obs_model):
        model = GLMHMM(n_states=glm_hmm_data["n_states"], observation_model=obs_model)
        if not model.observation_model.extra_params:
            pytest.skip(f"Observations {obs_model} have no extra parameters.")
        init_params = filter_params(glm_hmm_data["init_params"], model)

        # replace with a non default val in non-transformed space
        extra_val = 1.5
        for k in model.observation_model.extra_params:
            init_params[k] = jnp.full_like(init_params["intercept"], extra_val)

        for k in init_params:
            setattr(model, k + "_", init_params[k])

        obs_model = model.observation_model
        original = obs_model.sample_generator
        calls = []

        def spy(key, predicted_rate, **extras):
            calls.append(extras)
            return original(key=key, predicted_rate=predicted_rate, **extras)

        monkeypatch.setattr(obs_model, "sample_generator", spy)
        monkeypatch.setattr(jax.lax, "scan", jax.disable_jit()(jax.lax.scan))
        X_short = jnp.ones((2, glm_hmm_data["X"].shape[1]))
        with jax.disable_jit():
            model.simulate(jax.random.key(0), X_short)

        # check that scale is matched.
        assert all(
            jnp.all(c[k] == extra_val)
            for c in calls
            for k in model.observation_model.extra_params
        ), (
            f"The extra parameters used in simulations differ from the provided for observation model {obs_model}."
        )

    @pytest.fixture
    def fitted_model(self, glm_hmm_data, mock_glm_hmm_optimizer_run):
        model = GLMHMM(n_states=glm_hmm_data["n_states"])
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )
        return model

    @pytest.mark.parametrize("state_format", ["index", "one-hot"])
    @pytest.mark.parametrize("n_start, n_end", [(0, 0), (3, 0), (0, 2), (3, 2)])
    def test_simulate_nan_rows_at_session_edges(
        self, state_format, n_start, n_end, fitted_model, glm_hmm_data
    ):
        """Samples with a NaN get NaN rows in every output; the other rows match a simulation without them."""
        X = np.array(glm_hmm_data["X"], dtype=float)
        n = X.shape[0]
        is_nan = np.zeros(n, dtype=bool)
        is_nan[:n_start] = True
        is_nan[n - n_end :] = True
        X[is_nan] = np.nan

        key = jax.random.key(0)
        outputs = fitted_model.simulate(key, X, state_format=state_format)
        outputs_valid = fitted_model.simulate(
            key, X[~is_nan], state_format=state_format
        )

        for out, out_valid in zip(outputs, outputs_valid):
            out = np.asarray(out).reshape(n, -1)
            assert np.all(np.isnan(out[is_nan]))
            np.testing.assert_array_equal(
                out[~is_nan], np.asarray(out_valid).reshape(n - is_nan.sum(), -1)
            )

    def test_simulate_one_hot_matches_index(self, fitted_model, glm_hmm_data):
        """The one-hot states have a single 1 per row, at the index of the state."""
        key = jax.random.key(0)
        _, _, index = fitted_model.simulate(
            key, glm_hmm_data["X"], state_format="index"
        )
        _, _, one_hot = fitted_model.simulate(
            key, glm_hmm_data["X"], state_format="one-hot"
        )
        one_hot = np.asarray(one_hot)
        np.testing.assert_array_equal(one_hot.sum(axis=1), 1)
        np.testing.assert_array_equal(one_hot.argmax(axis=1), np.asarray(index))

    @pytest.mark.parametrize(
        "state_format, states_type",
        [("index", nap.Tsd), ("one-hot", nap.TsdFrame)],
    )
    @pytest.mark.parametrize("n_nan", [0, 3])
    def test_simulate_pynapple_input_returns_pynapple(
        self, state_format, states_type, n_nan, fitted_model, glm_hmm_data
    ):
        """A pynapple input gives pynapple outputs on the time axis of the input."""
        X = np.array(glm_hmm_data["X"], dtype=float)
        X[:n_nan] = np.nan
        (X_tsd,) = to_pynapple(X)

        activity, rates, states = fitted_model.simulate(
            jax.random.key(0), X_tsd, state_format=state_format
        )

        assert isinstance(activity, nap.Tsd)
        assert isinstance(rates, nap.Tsd)
        assert isinstance(states, states_type)
        for out in (activity, rates, states):
            np.testing.assert_array_equal(out.t, X_tsd.t)


# ---------------------------------------------------------------------------
# TestLogLikelihood — _log_likelihood input shapes and cache behavior
# ---------------------------------------------------------------------------


class TestLogLikelihood:
    """GLMHMM._log_likelihood input shapes and cache behavior."""

    @pytest.mark.parametrize(
        "n_samples, n_features, n_neurons",
        [
            pytest.param(1, 1, None, id="1-sample-1-feature"),
            pytest.param(1, 4, None, id="1-sample-multi-feature"),
            pytest.param(50, 1, None, id="multi-sample-1-feature"),
            pytest.param(50, 4, None, id="multi-sample-multi-feature"),
            pytest.param(30, 3, 2, id="population-2-neurons"),
        ],
    )
    def test_output_shape_finite(self, n_samples, n_features, n_neurons):
        """Output is per-(sample, state), finite, across single-neuron and population y."""
        rng = np.random.default_rng(0)
        X = jnp.asarray(rng.standard_normal((n_samples, n_features)))
        if n_neurons is None:
            y = jnp.asarray(rng.integers(0, 2, size=n_samples))
        else:
            y = jnp.asarray(rng.integers(0, 2, size=(n_samples, n_neurons)))
        model = GLMHMM(n_states=2)
        ll = model._log_likelihood(
            _make_model_params(n_features, 2, n_neurons, model=model), X, y
        )
        assert ll.shape == (n_samples, 2)
        assert jnp.all(jnp.isfinite(ll))

    def test_cache_reuses_func_for_repeated_call(self, monkeypatch):
        """Second call with matching (y.ndim, obs_model, inv_link) reuses cached ll_func."""
        from nemos.glm_hmm import glm_hmm as glm_hmm_module

        calls = _spy_calls(monkeypatch, glm_hmm_module, "prepare_estep_log_likelihood")
        model = GLMHMM(n_states=2)
        params = _make_model_params(2, 2, model=model)
        X = jnp.zeros((10, 2))
        y = jnp.zeros(10)

        model._log_likelihood(params, X, y)
        model._log_likelihood(params, X, y)

        assert len(calls) == 1, (
            "prepare_estep_log_likelihood should be called once and reused from cache "
            "on the second call with matching key."
        )

    def test_cache_invalidates_when_y_ndim_changes(self, monkeypatch):
        """Switching between 1-d and 2-d y yields a different cache key."""
        from nemos.glm_hmm import glm_hmm as glm_hmm_module

        calls = _spy_calls(monkeypatch, glm_hmm_module, "prepare_estep_log_likelihood")
        model = GLMHMM(n_states=2)
        model._log_likelihood(
            _make_model_params(2, 2, model=model), jnp.zeros((10, 2)), jnp.zeros(10)
        )
        model._log_likelihood(
            _make_model_params(2, 2, n_neurons=3, model=model),
            jnp.zeros((10, 2)),
            jnp.zeros((10, 3)),
        )

        # is_population_glm (first positional arg) toggles False -> True
        assert [args[0][0] for args in calls] == [False, True]

    @pytest.mark.parametrize(
        "attr, new_value",
        [
            pytest.param("observation_model", "Gaussian", id="observation_model"),
            pytest.param(
                "inverse_link_function",
                lambda x: jnp.exp(x),
                id="inverse_link_function",
            ),
        ],
    )
    def test_cache_invalidates_when_model_attr_changes(
        self, monkeypatch, attr, new_value
    ):
        """Mutating observation_model or inverse_link_function between calls invalidates the cache."""
        from nemos.glm_hmm import glm_hmm as glm_hmm_module

        calls = _spy_calls(monkeypatch, glm_hmm_module, "prepare_estep_log_likelihood")
        model = GLMHMM(n_states=2)
        params = _make_model_params(2, 2, model=model)
        X = jnp.zeros((10, 2))
        y = jnp.zeros(10)

        model._log_likelihood(params, X, y)
        setattr(model, attr, new_value)
        model._log_likelihood(params, X, y)

        assert len(calls) == 2


# ---------------------------------------------------------------------------
# TestEMConfiguration — verify _initialize_optimizer_and_state wires EM correctly
# ---------------------------------------------------------------------------


class TestEMConfiguration:
    """Verify that _initialize_optimizer_and_state passes the right objects to each EM component.

    The solver-configuration tests (TestSolverConfiguration) already check that
    _instantiate_solver receives the right regularizer/solver name and init_params type.
    These tests cover the complementary side: observation_model, inverse_link_function,
    is_population_glm, maxiter, and tol all reach the correct callables.
    """

    def test_mstep_receives_params(
        self, glm_hmm_data, mock_glm_hmm_optimizer_run, monkeypatch
    ):
        """prepare_mstep_update_fn is called with the model's _observation_model."""
        from nemos.glm_hmm import glm_hmm as glm_hmm_module

        calls = _spy_calls(monkeypatch, glm_hmm_module, "prepare_mstep_update_fn")
        model = GLMHMM(
            n_states=glm_hmm_data["n_states"],
            observation_model="Poisson",
            inverse_link_function=jax.nn.softplus,
        )
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )
        assert len(calls) == 1
        _, kwargs = calls[0]
        assert kwargs["observation_model"] is model._observation_model
        p = model._validator.to_model_params(
            filter_params(glm_hmm_data["init_params"], model)
        )
        assert eqx.tree_equal(p.model_params, kwargs["init_params"])
        assert kwargs["inverse_link_function"] is model._inverse_link_function

    def test_estep_ll_receives_observation_config(self, monkeypatch):
        """prepare_estep_log_likelihood receives the model's observation_model and inverse_link_function.

        Uses non-default Poisson + softplus so identity checks fail if the code
        always forwards the Bernoulli/sigmoid defaults.
        """
        from nemos.glm_hmm import glm_hmm as glm_hmm_module

        calls = _spy_calls(monkeypatch, glm_hmm_module, "prepare_estep_log_likelihood")
        model = GLMHMM(
            n_states=2,
            observation_model="Poisson",
            inverse_link_function=jax.nn.softplus,
        )
        model._log_likelihood(
            _make_model_params(2, 2, model=model), jnp.zeros((10, 2)), jnp.zeros(10)
        )
        assert len(calls) == 1
        args, _ = calls[0]
        assert args[1] is model._observation_model
        assert args[2] is model._inverse_link_function

    def test_is_population_false_for_1d_y(
        self, glm_hmm_data, mock_glm_hmm_optimizer_run, monkeypatch
    ):
        """is_population_glm=False for 1-D y (population not yet supported by GLMHMMValidator)."""
        from nemos.glm_hmm import glm_hmm as glm_hmm_module

        calls = _spy_calls(monkeypatch, glm_hmm_module, "prepare_mstep_update_fn")
        model = GLMHMM(n_states=glm_hmm_data["n_states"])
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )
        assert len(calls) == 1
        _, kwargs = calls[0]
        assert kwargs["is_population_glm"] is False

    def test_maxiter_and_tol_threaded_into_em(self, glm_hmm_data, monkeypatch):
        """_optimizer_run partial binds maxiter and tol from the model."""
        from types import SimpleNamespace

        custom_maxiter = 17
        custom_tol = 3e-6
        captured = {}

        real_init = GLMHMM._initialize_optimizer_and_state

        def capturing_init(self, init_params, data, y):
            result = real_init(self, init_params, data, y)
            captured["optimizer_run"] = self._optimizer_run
            self._optimizer_run = lambda p, *a, **kw: (
                p,
                SimpleNamespace(iterations=1, converged=True),
            )
            return result

        monkeypatch.setattr(GLMHMM, "_initialize_optimizer_and_state", capturing_init)

        model = GLMHMM(
            n_states=glm_hmm_data["n_states"],
            maxiter=custom_maxiter,
            tol=custom_tol,
        )
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )

        opt_run = captured["optimizer_run"]
        assert opt_run.keywords["maxiter"] == custom_maxiter
        assert opt_run.keywords["tol"] == custom_tol

    def test_optimizer_run_and_update_share_mstep_fn(self, glm_hmm_data, monkeypatch):
        """_optimizer_run and _optimizer_update receive the same m_step_fn_model_params closure."""
        from types import SimpleNamespace

        captured = {}

        real_init = GLMHMM._initialize_optimizer_and_state

        def capturing_init(self, init_params, data, y):
            result = real_init(self, init_params, data, y)
            captured["optimizer_run"] = self._optimizer_run
            captured["optimizer_update"] = self._optimizer_update
            self._optimizer_run = lambda p, *a, **kw: (
                p,
                SimpleNamespace(iterations=1, converged=True),
            )
            return result

        monkeypatch.setattr(GLMHMM, "_initialize_optimizer_and_state", capturing_init)

        model = GLMHMM(n_states=glm_hmm_data["n_states"])
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )

        assert (
            captured["optimizer_run"].keywords["m_step_fn_model_params"]
            is captured["optimizer_update"].keywords["m_step_fn_model_params"]
        )


# ---------------------------------------------------------------------------
# TestDirichletPriorRouting — integration: model attribute -> setup -> EM -> M-step
# ---------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore:The fit did not converge:RuntimeWarning")
class TestDirichletPriorRouting:
    """The Dirichlet priors must survive every hop from the constructor to the M-step.

    Each hop already has unit coverage (the setters in test_hmm_base_class.py, the
    analytic updates in test_glm_hmm_analytic_mstep.py), but a prior silently dropped
    *between* the model and ``em_hmm``/``em_step`` passes all of them. These tests spy
    the GLM-HMM optimizer setup and the EM entry points in the same run, then check the
    end of the chain numerically.
    """

    ALPHAS_INIT = np.array([4.0, 1.0, 1.0])
    ALPHAS_TRANS = np.eye(3) * 3.0 + 1.0

    def _model(self, glm_hmm_data, with_priors=True, **kwargs):
        """GLMHMM with a few EM iterations, with or without the Dirichlet priors."""
        priors = (
            dict(
                dirichlet_initial_proba=self.ALPHAS_INIT,
                dirichlet_transition_proba=self.ALPHAS_TRANS,
            )
            if with_priors
            else {}
        )
        return GLMHMM(n_states=glm_hmm_data["n_states"], maxiter=3, **priors, **kwargs)

    def test_setup_does_not_bake_priors_into_the_em_partials(
        self, glm_hmm_data, monkeypatch
    ):
        """The priors stay out of the optimizer setup: they are data, not configuration.

        Binding them into ``_optimizer_run``/``_optimizer_update`` would make a change
        of prior require a new setup, which rebuilds the *static* m-step closure and
        forces a retrace (see test_changing_a_prior_does_not_retrace).
        """
        captured = {}
        real_init = GLMHMM._initialize_optimizer_and_state

        def capturing_init(self, init_params, data, y):
            result = real_init(self, init_params, data, y)
            captured["run"] = self._optimizer_run
            captured["update"] = self._optimizer_update
            self._optimizer_run = lambda p, *a, **kw: (
                p,
                SimpleNamespace(iterations=1, converged=True),
            )
            return result

        monkeypatch.setattr(GLMHMM, "_initialize_optimizer_and_state", capturing_init)

        model = self._model(glm_hmm_data)
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )

        for partial_fn in (captured["run"], captured["update"]):
            assert "dirichlet_initial_proba" not in partial_fn.keywords
            assert "dirichlet_transition_proba" not in partial_fn.keywords
        # the static configuration does stay bound
        assert captured["run"].keywords["maxiter"] == model.maxiter

    def test_fit_forwards_priors_to_em_hmm(self, glm_hmm_data, monkeypatch):
        """fit() reaches em_hmm with the priors as stored on the model."""
        from nemos.glm_hmm import glm_hmm as glm_hmm_module

        calls = _spy_calls(monkeypatch, glm_hmm_module, "em_hmm")
        model = self._model(glm_hmm_data)
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )

        assert len(calls) == 1
        _, kwargs = calls[0]
        np.testing.assert_array_equal(
            kwargs["dirichlet_initial_proba"], self.ALPHAS_INIT
        )
        np.testing.assert_array_equal(
            kwargs["dirichlet_transition_proba"], self.ALPHAS_TRANS
        )

    def test_fit_arg_type_to_em_hmm_nap_pytree(self, glm_hmm_data_pytree, monkeypatch):
        """fit() reaches em_hmm with the priors as stored on the model."""
        from nemos.glm_hmm import glm_hmm as glm_hmm_module

        calls = _spy_calls(monkeypatch, glm_hmm_module, "em_hmm")
        model = GLMHMM(n_states=glm_hmm_data_pytree["n_states"])
        model.fit(
            jax.tree_util.tree_map(
                lambda x: nap.TsdFrame(np.arange(len(x)), x), glm_hmm_data_pytree["X"]
            ),
            glm_hmm_data_pytree["y"],
            init_params=filter_params(glm_hmm_data_pytree["init_params"], model),
        )

        assert len(calls) == 1
        args, kwargs = calls[0]
        Xinp = kwargs["X"]
        assert all(isinstance(x, jnp.ndarray) for x in jax.tree_util.tree_leaves(Xinp))

    def test_update_forwards_priors_to_em_step(self, glm_hmm_data, monkeypatch):
        """A manual EM iteration reaches em_step with the same priors as fit()."""
        from nemos.glm_hmm import glm_hmm as glm_hmm_module

        calls = _spy_calls(monkeypatch, glm_hmm_module, "em_step")
        model = self._model(glm_hmm_data)
        params = filter_params(glm_hmm_data["init_params"], model)
        state = model.initialize_optimizer_and_state(
            params, glm_hmm_data["X"], glm_hmm_data["y"]
        )
        model.update(params, state, glm_hmm_data["X"], glm_hmm_data["y"])

        assert len(calls) == 1
        _, kwargs = calls[0]
        np.testing.assert_array_equal(
            kwargs["dirichlet_initial_proba"], self.ALPHAS_INIT
        )
        np.testing.assert_array_equal(
            kwargs["dirichlet_transition_proba"], self.ALPHAS_TRANS
        )

    def test_flat_prior_forwards_none(self, glm_hmm_data, monkeypatch):
        """Without priors the EM receives None, i.e. the flat-prior branch of the M-step."""
        from nemos.glm_hmm import glm_hmm as glm_hmm_module

        calls = _spy_calls(monkeypatch, glm_hmm_module, "em_hmm")
        model = self._model(glm_hmm_data, with_priors=False)
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )

        assert len(calls) == 1
        _, kwargs = calls[0]
        assert kwargs["dirichlet_initial_proba"] is None
        assert kwargs["dirichlet_transition_proba"] is None

    def test_priors_reach_the_analytical_m_step(self, glm_hmm_data, monkeypatch):
        """The priors cross the jit boundary and land in the analytic M-step updates.

        Inside ``em_hmm`` the alphas are traced, so only their presence and shape can
        be asserted here; the values are checked by the numerical test below.
        """
        from nemos.hmm import expectation_maximization as em_module

        init_calls = _spy_calls(
            monkeypatch, em_module, "_analytical_m_step_log_initial_prob"
        )
        trans_calls = _spy_calls(
            monkeypatch, em_module, "_analytical_m_step_log_transition_prob"
        )

        n_states = glm_hmm_data["n_states"]
        model = self._model(glm_hmm_data)
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )

        # each log holds one (args, kwargs) pair per call, in call order
        assert init_calls and trans_calls
        _, first_init_kwargs = init_calls[0]  # first EM iteration
        _, first_trans_kwargs = trans_calls[0]
        for kwargs, expected_shape in (
            (first_init_kwargs, (n_states,)),
            (first_trans_kwargs, (n_states, n_states)),
        ):
            alphas = kwargs["dirichlet_prior_alphas"]
            assert alphas is not None
            assert alphas.shape == expected_shape

    @pytest.mark.parametrize("entry_point", ["fit", "update"])
    def test_priors_are_recast_to_the_observation_dtype(
        self, entry_point, glm_hmm_data, monkeypatch
    ):
        """The priors reach EM in y's precision, whatever they were stored in.

        The setters convert the alphas at assignment, before any data exists, so their
        dtype comes from the x64 config at that moment — enabling x64 afterwards leaves
        float32 priors against a float64 y. The EM while_loop needs an invariant carry
        dtype, so a mismatch breaks compilation. float16 stands in here for "stored
        under a different configuration".
        """
        from nemos.glm_hmm import glm_hmm as glm_hmm_module

        spied = "em_hmm" if entry_point == "fit" else "em_step"
        calls = _spy_calls(monkeypatch, glm_hmm_module, spied)

        model = self._model(glm_hmm_data)
        model._dirichlet_initial_proba = jnp.asarray(self.ALPHAS_INIT, jnp.float16)
        model._dirichlet_transition_proba = jnp.asarray(self.ALPHAS_TRANS, jnp.float16)

        X, y, params = (
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            filter_params(glm_hmm_data["init_params"], model),
        )
        if entry_point == "fit":
            model.fit(X, y, init_params=params)
        else:
            state = model.initialize_optimizer_and_state(params, X, y)
            model.update(params, state, X, y)

        assert len(calls) == 1
        args, kwargs = calls[0]
        # em_hmm receives y as a keyword, em_step positionally
        y_dtype = (kwargs["y"] if "y" in kwargs else args[3]).dtype
        assert y_dtype != jnp.float16  # otherwise the test proves nothing
        for key in ("dirichlet_initial_proba", "dirichlet_transition_proba"):
            assert kwargs[key].dtype == y_dtype
        # the cast preserves the values
        np.testing.assert_allclose(
            kwargs["dirichlet_initial_proba"], self.ALPHAS_INIT, rtol=1e-3
        )

    def test_prior_changed_after_setup_takes_effect_on_next_update(
        self, glm_hmm_data, monkeypatch
    ):
        """A prior set after initialize_optimizer_and_state reaches the next update().

        Passing the priors at call time is what makes this work: bound into the setup
        partials, the second update would silently keep using the stale prior.
        """
        from nemos.glm_hmm import glm_hmm as glm_hmm_module

        calls = _spy_calls(monkeypatch, glm_hmm_module, "em_step")
        model = self._model(glm_hmm_data, with_priors=False)
        params = filter_params(glm_hmm_data["init_params"], model)
        state = model.initialize_optimizer_and_state(
            params, glm_hmm_data["X"], glm_hmm_data["y"]
        )
        model.update(params, state, glm_hmm_data["X"], glm_hmm_data["y"])

        # change the prior without re-running the optimizer setup
        model.dirichlet_initial_proba = self.ALPHAS_INIT
        model.update(params, state, glm_hmm_data["X"], glm_hmm_data["y"])

        # _spy_calls logs one (args, kwargs) pair per call, in call order
        assert len(calls) == 2
        (_, before_kwargs), (_, after_kwargs) = calls
        assert before_kwargs["dirichlet_initial_proba"] is None
        np.testing.assert_array_equal(
            after_kwargs["dirichlet_initial_proba"], self.ALPHAS_INIT
        )

    def test_changing_a_prior_does_not_retrace(self, glm_hmm_data):
        """Varying the prior values across update() calls costs no recompilation.

        The alphas are traced arguments, so only their shape/dtype key the jit cache.
        This is the reason they are passed per call instead of bound at setup: re-running
        the setup to pick up a new prior would rebuild the static m-step closure and
        retrace the whole M-step.
        """
        from nemos.hmm.expectation_maximization import run_m_step

        if not hasattr(run_m_step, "_cache_size"):  # pragma: no cover - jax internal
            pytest.skip("jax build does not expose the jit cache size")

        model = self._model(glm_hmm_data)
        params = filter_params(glm_hmm_data["init_params"], model)
        state = model.initialize_optimizer_and_state(
            params, glm_hmm_data["X"], glm_hmm_data["y"]
        )
        model.update(params, state, glm_hmm_data["X"], glm_hmm_data["y"])

        traces_after_first = run_m_step._cache_size()
        for multiplier in (2.0, 3.0, 4.0):
            model.dirichlet_initial_proba = self.ALPHAS_INIT * multiplier
            model.dirichlet_transition_proba = self.ALPHAS_TRANS * multiplier
            model.update(params, state, glm_hmm_data["X"], glm_hmm_data["y"])

        assert run_m_step._cache_size() == traces_after_first

    def test_strong_prior_dominates_fitted_hmm_params(self, glm_hmm_data):
        """A prior heavy enough to swamp the data drives the fitted HMM parameters.

        This is the end of the chain: the priors are not merely forwarded, they change
        the numbers coming out of the M-step.
        """
        n_states = glm_hmm_data["n_states"]
        strong = 1.0 + 1e6
        alphas_init = np.ones(n_states)
        alphas_init[0] = strong
        alphas_trans = np.eye(n_states) * strong + 1.0
        model = GLMHMM(
            n_states=n_states,
            maxiter=5,
            dirichlet_initial_proba=alphas_init,
            dirichlet_transition_proba=alphas_trans,
        )
        fit_kwargs = dict(
            X=glm_hmm_data["X"],
            y=glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )
        model.fit(**fit_kwargs)
        flat = GLMHMM(n_states=n_states, maxiter=5).fit(**fit_kwargs)

        # the prior mode: all initial mass on state 0, self-transitions only
        assert model.initial_prob_[0] > 0.99
        np.testing.assert_allclose(
            np.diag(model.transition_prob_), np.ones(n_states), atol=1e-3
        )
        # and the data alone does not land there
        assert flat.initial_prob_[0] < 0.99
        assert np.diag(flat.transition_prob_).mean() < 0.99


# ---------------------------------------------------------------------------
# save_params / load_model round-trip
# ---------------------------------------------------------------------------


def _assert_params_equal(a, b, path=""):
    """Recursively assert two param trees are equal, dispatching by type."""
    if a is None:
        assert b is None, f"{path}: expected None, got {b!r}"
    elif isinstance(a, dict):
        for (ka, va), (kb, vb) in zip(a.items(), b.items(), strict=True):
            assert ka == kb, f"{path}: key mismatch {ka!r} != {kb!r}"
            _assert_params_equal(va, vb, f"{path}.{ka}" if path else ka)
    elif isinstance(a, (np.ndarray, jnp.ndarray)):
        np.testing.assert_allclose(
            np.array(a), np.array(b), err_msg=f"array mismatch at {path}"
        )
    elif isinstance(a, (bool, int, float, str)):
        assert a == b, f"{path}: {a!r} != {b!r}"
    else:
        # callables and class instances (e.g. observation model objects): compare by name
        assert _get_name(a) == _get_name(b), (
            f"{path}: name mismatch {_get_name(a)} != {_get_name(b)}"
        )


def _collect_params(model, *, skip_solver_state=True):
    """Merge get_params() and _get_fit_state() into a single flat dict."""
    params = model.get_params()
    fit_state = model._get_fit_state()
    if skip_solver_state:
        fit_state.pop("solver_state_", None)
    params.update(fit_state)
    return params


def _custom_glm_init(
    n_states,
    X,
    y,
    inverse_link_function,
    observation_model,
    session_starts,
    random_key,
):
    """Custom GLM-params initializer used to exercise the custom-callable path."""
    return jnp.zeros((X.shape[1], n_states)), jnp.zeros((n_states,))


@pytest.fixture(scope="module")
def fitted_glmhmm():
    f = instantiate_glm_hmm_func(simulate=False)
    f.model.fit(f.X, f.y, init_params=_init_params_from_fixture(f))
    return f.model


@pytest.fixture(scope="module")
def fitted_glmhmm_custom():
    f = instantiate_glm_hmm_func(simulate=False)
    f.model.setup(glm_params_init=_custom_glm_init)
    f.model.fit(f.X, f.y, init_params=_init_params_from_fixture(f))
    return f.model


class TestGLMHMMSaveLoad:
    """save_params / load_model round-trip with native and custom initializers."""

    def test_native_round_trip(self, fitted_glmhmm, tmp_path):
        """All params and fit-state survive a save/load cycle with default initializers."""
        save_path = tmp_path / "glmhmm.npz"
        fitted_glmhmm.save_params(save_path)
        loaded = nmo.load_model(save_path)

        _assert_params_equal(_collect_params(fitted_glmhmm), _collect_params(loaded))

    def test_custom_callable_requires_mapping(self, fitted_glmhmm_custom, tmp_path):
        """Custom callable can't be resolved from name alone; load raises a clear error."""
        save_path = tmp_path / "glmhmm.npz"
        fitted_glmhmm_custom.save_params(save_path)

        with pytest.raises(
            ValueError, match="Failed to instantiate model class"
        ) as excinfo:
            nmo.load_model(save_path)
        assert "glm_params_init" in str(excinfo.value.__cause__)

    @pytest.mark.parametrize(
        "mapping_dict",
        [
            {"model_initialization_funcs": {"glm_params_init": _custom_glm_init}},
            {"model_initialization_funcs__glm_params_init": _custom_glm_init},
        ],
        ids=["nested-dict", "sklearn-key"],
    )
    def test_custom_callable_mapping(
        self, fitted_glmhmm_custom, tmp_path, mapping_dict
    ):
        """Both mapping_dict formats resolve the custom callable and preserve all params."""
        save_path = tmp_path / "glmhmm.npz"
        fitted_glmhmm_custom.save_params(save_path)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            loaded = nmo.load_model(save_path, mapping_dict=mapping_dict)

        assert loaded.model_initialization_funcs["glm_params_init"] is _custom_glm_init
        _assert_params_equal(
            _collect_params(fitted_glmhmm_custom), _collect_params(loaded)
        )


# ---------------------------------------------------------------------------
# TestUpdateFitEquivalence — N update steps == fit with maxiter=N
# ---------------------------------------------------------------------------


class TestUpdateFitEquivalence:
    """Verify that calling update() N times produces the same result as fit(maxiter=N)."""

    @pytest.mark.requires_x64
    def test_n_update_steps_matches_fit(self):
        """fit(maxiter=N) and N manual update() calls from the same init produce identical params."""
        rng = np.random.default_rng(0)
        n, k, s = 80, 3, 2
        X = rng.standard_normal((n, k))
        y = rng.binomial(1, 0.4, size=n)
        session_starts = jnp.zeros(n, dtype=bool).at[0].set(True)

        # shared init params so both paths start from exactly the same point
        seed = jax.random.PRNGKey(7)
        init_coef = jnp.zeros((k, s))
        init_intercept = jnp.zeros((s,))
        init_scale = jnp.ones((s,))
        init_initial_prob = jnp.ones(s) / s
        init_transition_prob = jnp.ones((s, s)) / s
        init_params = dict(
            coef=init_coef,
            intercept=init_intercept,
            scale=init_scale,
            initial_prob=init_initial_prob,
            transition_prob=init_transition_prob,
        )
        # --- path A: fit with maxiter=n_steps ---
        n_steps = 3
        model_fit = GLMHMM(n_states=s, maxiter=n_steps, tol=1e-300, seed=seed)
        init_params = filter_params(init_params, model_fit)
        model_fit.fit(X, y, init_params=init_params)

        # --- path B: manual update loop ---
        model_update = GLMHMM(n_states=s, maxiter=n_steps, tol=1e-300, seed=seed)
        opt_state = model_update.initialize_optimizer_and_state(init_params, X, y)
        params = init_params
        for _ in range(n_steps):
            params, opt_state = model_update.update(
                params, opt_state, X, y, session_starts
            )

        np.testing.assert_allclose(model_fit.coef_, model_update.coef_)
        np.testing.assert_allclose(model_fit.intercept_, model_update.intercept_)
        np.testing.assert_allclose(model_fit.initial_prob_, model_update.initial_prob_)
        np.testing.assert_allclose(
            model_fit.transition_prob_, model_update.transition_prob_
        )


# ---------------------------------------------------------------------------
# TestUpdate — single EM iteration via the public update() method
# ---------------------------------------------------------------------------


class TestUpdate:
    """GLMHMM.update() runs one EM iteration and persists the fitted attributes.

    Pytree-X coverage of update() is provided by the shared
    test_base_regressor_subclasses.py::TestModelVsPytree::test_update_pytree_x.
    """

    @staticmethod
    def _prepare(model, X, y):
        """Run the init handshake update() documents as its precondition."""
        init_params = model.initialize_params(X, y)
        opt_state = model.initialize_optimizer_and_state(init_params, X, y)
        return init_params, opt_state

    def test_update_runs_and_sets_attrs(self, glm_hmm_data):
        """One update() call returns a 5-tuple and sets every fit attribute."""
        d = glm_hmm_data
        model = GLMHMM(n_states=d["n_states"], solver_kwargs={"maxiter": 1})
        init_params, opt_state = self._prepare(model, d["X"], d["y"])

        params, _ = model.update(
            init_params, opt_state, d["X"], d["y"], d["session_starts"]
        )

        assert len(params) == 4
        assert all(v is not None for v in model._get_fit_state().values())

    def test_update_safe_calls_validate_inputs(self, glm_hmm_data, monkeypatch):
        """update() forwards X and y to GLMHMMValidator.validate_inputs exactly zero times."""
        d = glm_hmm_data
        model = GLMHMM(n_states=d["n_states"], solver_kwargs={"maxiter": 1})
        init_params, opt_state = self._prepare(model, d["X"], d["y"])

        calls = _spy_calls(monkeypatch, GLMHMMValidator, "validate_inputs")
        model.update(
            init_params, opt_state, d["X"], d["y"], session_starts=d["session_starts"]
        )

        assert len(calls) == 1
        _, kwargs = calls[0]
        assert kwargs["X"] is d["X"]
        assert kwargs["y"] is d["y"]

    def test_update_unsafe_no_calls_validate_inputs(self, glm_hmm_data, monkeypatch):
        """update() forwards X and y to GLMHMMValidator.validate_inputs exactly zero times."""
        d = glm_hmm_data
        model = GLMHMM(n_states=d["n_states"], solver_kwargs={"maxiter": 1})
        init_params, opt_state = self._prepare(model, d["X"], d["y"])

        calls = _spy_calls(monkeypatch, GLMHMMValidator, "validate_inputs")
        model.update(
            init_params,
            opt_state,
            d["X"],
            d["y"],
            sesison_starts=d["session_starts"],
            safe=False,
        )

        assert len(calls) == 0

    @pytest.mark.parametrize("safe", [True, False])
    def test_update_default_session_starts(self, safe, glm_hmm_data, monkeypatch):
        """With no session_starts, update() builds a single-session indicator array."""
        d = glm_hmm_data
        n = d["X"].shape[0]
        model = GLMHMM(n_states=d["n_states"], solver_kwargs={"maxiter": 1})
        init_params, opt_state = self._prepare(model, d["X"], d["y"])

        captured = {}
        real_update = model._optimizer_update

        def capturing(params, state, data, y, *, session_starts, **kwargs):
            captured["session_starts"] = session_starts
            return real_update(
                params, state, data, y, session_starts=session_starts, **kwargs
            )

        monkeypatch.setattr(model, "_optimizer_update", capturing)
        model.update(init_params, opt_state, d["X"], d["y"], safe=safe)

        session_starts = captured["session_starts"]
        assert np.array_equal(session_starts, jnp.zeros(n, dtype=bool).at[0].set(True))

    def test_update_forces_first_bin_new_session(self, glm_hmm_data, monkeypatch):
        """update() marks the first sample as a session start before the EM step,
        regardless of the session_starts passed in."""
        d = glm_hmm_data
        n = d["X"].shape[0]
        model = GLMHMM(n_states=d["n_states"], solver_kwargs={"maxiter": 1})
        init_params, opt_state = self._prepare(model, d["X"], d["y"])

        captured = {}
        real_update = model._optimizer_update

        def capturing(params, state, data, y, *, session_starts, **kwargs):
            captured["session_starts"] = session_starts
            return real_update(
                params, state, data, y, session_starts=session_starts, **kwargs
            )

        monkeypatch.setattr(model, "_optimizer_update", capturing)
        model.update(
            init_params,
            opt_state,
            d["X"],
            d["y"],
            session_starts=np.zeros(n, dtype=bool),
        )

        assert bool(captured["session_starts"][0]) is True

    def test_update_drops_leading_nan_and_preserves_session_boundaries(
        self, glm_hmm_data, monkeypatch
    ):
        """Leading NaN rows are dropped before the EM step and session boundaries at
        non-NaN rows land at the correct post-drop indices."""
        d = glm_hmm_data
        n = d["X"].shape[0]
        n_leading_nan = 3
        second_session_row = 30  # a non-NaN row with an explicit session boundary
        model = GLMHMM(n_states=d["n_states"], solver_kwargs={"maxiter": 1})
        init_params, opt_state = self._prepare(model, d["X"], d["y"])

        X_nan = d["X"].copy().astype(float)
        X_nan[:n_leading_nan, :] = np.nan
        session_starts = np.zeros(n, dtype=bool)
        session_starts[0] = True
        session_starts[second_session_row] = True

        captured = {}
        real_update = model._optimizer_update

        def capturing(params, state, data, y, *, session_starts, **kwargs):
            captured["session_starts"] = session_starts
            captured["n_samples"] = data.shape[0]
            return real_update(
                params, state, data, y, session_starts=session_starts, **kwargs
            )

        monkeypatch.setattr(model, "_optimizer_update", capturing)
        model.update(
            init_params, opt_state, X_nan, d["y"], session_starts=session_starts
        )

        assert captured["n_samples"] == n - n_leading_nan
        assert bool(captured["session_starts"][0]) is True
        # second_session_row shifts left by n_leading_nan after the drop
        assert (
            bool(captured["session_starts"][second_session_row - n_leading_nan]) is True
        )

    # a boundary far enough from the edges
    SECOND_SESSION_ROW = 30

    @pytest.mark.parametrize(
        "nan_rows, expected_second_start, expectation",
        [
            # NaN before either boundary: the marker on it moves to the next valid
            # sample, and every later row shifts left by one
            (0, SECOND_SESSION_ROW - 1, does_not_raise()),
            # NaN on the last row of the first session, i.e. a trailing border
            (SECOND_SESSION_ROW - 1, SECOND_SESSION_ROW - 1, does_not_raise()),
            # NaN on the boundary row itself: the marker must move to the next valid
            # sample rather than be dropped along with the row it sits on
            (SECOND_SESSION_ROW, SECOND_SESSION_ROW, does_not_raise()),
            # NaN strictly inside the second session: dropping it would splice bins
            # that are not adjacent in time
            (
                SECOND_SESSION_ROW + 10,
                None,
                pytest.raises(ValueError, match="requires continuous time-series data"),
            ),
            # no valid sample left to run the EM step on
            (
                slice(None),
                None,
                pytest.raises(ValueError, match="At least a NaN or an Inf"),
            ),
        ],
    )
    def test_update_nan_placement_preserves_session_structure(
        self,
        nan_rows,
        expected_second_start,
        expectation,
        glm_hmm_data,
        monkeypatch,
    ):
        """update() hands the EM step the session partition fit() would hand it.

        Each NaN placement is a distinct behaviour of the preamble: a NaN at a session
        border is dropped and the boundary re-indexed, a NaN inside a session is
        refused because dropping it would make two non-adjacent bins consecutive, and
        an all-NaN input leaves nothing to iterate on.
        """
        d = glm_hmm_data
        n = d["X"].shape[0]
        model = GLMHMM(n_states=d["n_states"], solver_kwargs={"maxiter": 1})
        init_params, opt_state = self._prepare(model, d["X"], d["y"])

        X_nan = d["X"].copy().astype(float)
        X_nan[nan_rows] = np.nan
        session_starts = np.zeros(n, dtype=bool)
        session_starts[0] = True
        session_starts[self.SECOND_SESSION_ROW] = True

        calls = _spy_calls(monkeypatch, model, "_optimizer_update")
        with expectation:
            model.update(
                init_params, opt_state, X_nan, d["y"], session_starts=session_starts
            )

        if expected_second_start is not None:
            data, passed_starts = calls[0][0][2], calls[0][1]["session_starts"]
            assert data.shape[0] == n - 1
            np.testing.assert_array_equal(
                np.flatnonzero(np.asarray(passed_starts)), [0, expected_second_start]
            )


# ---------------------------------------------------------------------------
# TestGLMHMMParamsContainer — static helpers on the GLMHMMParams class itself
# ---------------------------------------------------------------------------


class TestGLMHMMParamsContainer:
    """Static helpers on GLMHMMParams that are not exercised via the model path."""

    def test_regularizable_subtrees_extracts_coef(self):
        """The single subtree accessor returns model_params.coef (params.py:27-31)."""
        n_features, n_states = 4, 3
        coef = jnp.arange(n_features * n_states, dtype=float).reshape(
            n_features, n_states
        )
        params = GLMHMMParams(
            model_params=GLMParams(
                coef=coef,
                intercept=jnp.zeros(n_states),
                obs_params={"scale": jnp.zeros(n_states)},
            ),
            hmm_params=HMMParams(
                log_initial_prob=jnp.log(jnp.ones(n_states) / n_states),
                log_transition_prob=jnp.log(jnp.ones((n_states, n_states)) / n_states),
            ),
        )
        wheres = GLMHMMParams.regularizable_subtrees()
        assert len(wheres) == 1
        extracted = wheres[0](params)
        # eqx.tree_at uses ``is`` identity on the where-accessor, so the lambda
        # must return the exact leaf — not a copy.
        assert extracted is params.model_params.coef
        assert jnp.array_equal(extracted, coef)


# ---------------------------------------------------------------------------
# TestInferenceMethods — smooth_proba / filter_proba / decode_state overrides
# ---------------------------------------------------------------------------


class TestInferenceMethods:
    """GLMHMM.smooth_proba/filter_proba/decode_state are thin overrides that add a
    GLM-HMM-specific docstring example and delegate to BaseHMM. These tests
    confirm the override wires X/y/session_starts/state_format through and that
    the public surface returns the expected shapes. The score tests cover the
    aggregation of the per-sample terms in BaseHMM.score."""

    @pytest.fixture
    def fitted_model(self, glm_hmm_data, mock_glm_hmm_optimizer_run):
        model = GLMHMM(n_states=glm_hmm_data["n_states"])
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
        )
        return model

    @pytest.fixture
    def fitted_model_pytree(self, glm_hmm_data_pytree, mock_glm_hmm_optimizer_run):
        model = GLMHMM(n_states=glm_hmm_data_pytree["n_states"])
        model.fit(
            glm_hmm_data_pytree["X"],
            glm_hmm_data_pytree["y"],
            init_params=filter_params(glm_hmm_data_pytree["init_params"], model),
        )
        return model

    @pytest.mark.parametrize("method_name", ["smooth_proba", "filter_proba"])
    def test_returns_normalized_posteriors(
        self, method_name, fitted_model, glm_hmm_data
    ):
        out = getattr(fitted_model, method_name)(glm_hmm_data["X"], glm_hmm_data["y"])
        n, n_states = glm_hmm_data["X"].shape[0], glm_hmm_data["n_states"]
        assert out.shape == (n, n_states)
        assert jnp.allclose(jnp.asarray(out).sum(axis=1), 1.0)

    @pytest.mark.parametrize("method_name", ["smooth_proba", "filter_proba"])
    @pytest.mark.parametrize("array_type", ["numpy", "pynapple"])
    def test_returns_normalized_posteriors_pytree(
        self, method_name, fitted_model_pytree, glm_hmm_data_pytree, array_type
    ):
        X, y = (
            to_pynapple(glm_hmm_data_pytree["X"], glm_hmm_data_pytree["y"])
            if array_type == "pynapple"
            else (glm_hmm_data_pytree["X"], glm_hmm_data_pytree["y"])
        )
        out = getattr(fitted_model_pytree, method_name)(X, y)
        n, n_states = y.shape[0], glm_hmm_data_pytree["n_states"]
        assert out.shape == (n, n_states)
        assert jnp.allclose(jnp.asarray(out).sum(axis=1), 1.0)

    @pytest.mark.parametrize(
        "state_format, expected_shape",
        [
            ("one-hot", lambda n, s: (n, s)),
            ("index", lambda n, s: (n,)),
        ],
    )
    def test_decode_state_output_shape(
        self, state_format, expected_shape, fitted_model, glm_hmm_data
    ):
        out = fitted_model.decode_state(
            glm_hmm_data["X"], glm_hmm_data["y"], state_format=state_format
        )
        n, n_states = glm_hmm_data["X"].shape[0], glm_hmm_data["n_states"]
        assert out.shape == expected_shape(n, n_states)
        if state_format == "one-hot":
            assert jnp.all(jnp.asarray(out).sum(axis=1) == 1)

    @pytest.mark.parametrize(
        "state_format, expected_shape",
        [
            ("one-hot", lambda n, s: (n, s)),
            ("index", lambda n, s: (n,)),
        ],
    )
    @pytest.mark.parametrize("array_type", ["numpy", "pynapple"])
    def test_decode_state_output_shape_pytree(
        self,
        state_format,
        expected_shape,
        fitted_model_pytree,
        glm_hmm_data_pytree,
        array_type,
    ):
        X, y = glm_hmm_data_pytree["X"], glm_hmm_data_pytree["y"]
        if array_type == "pynapple":
            X, y = to_pynapple(X, y)
        out = fitted_model_pytree.decode_state(X, y, state_format=state_format)
        n, n_states = y.shape[0], glm_hmm_data_pytree["n_states"]
        assert out.shape == expected_shape(n, n_states)
        if state_format == "one-hot":
            assert jnp.all(jnp.asarray(out).sum(axis=1) == 1)

    @pytest.mark.parametrize(
        "method_name", ["smooth_proba", "filter_proba", "decode_state"]
    )
    def test_session_starts_forwarded_to_base(
        self, method_name, fitted_model, glm_hmm_data, monkeypatch
    ):
        """The override forwards session_starts verbatim to BaseHMM."""
        captured = {}
        real = getattr(BaseHMM, method_name)

        def spy(self_inner, X, y, **kw):
            captured.update(kw)
            return real(self_inner, X, y, **kw)

        monkeypatch.setattr(BaseHMM, method_name, spy)
        n = glm_hmm_data["X"].shape[0]
        is_ns = jnp.zeros(n, dtype=bool).at[0].set(True).at[n // 2].set(True)
        getattr(fitted_model, method_name)(
            glm_hmm_data["X"], glm_hmm_data["y"], session_starts=is_ns
        )
        np.testing.assert_array_equal(captured["session_starts"], is_ns)

    def test_decode_state_forwards_state_format(
        self, fitted_model, glm_hmm_data, monkeypatch
    ):
        """state_format reaches BaseHMM.decode_state unchanged."""
        captured = {}
        real = BaseHMM.decode_state

        def spy(self_inner, X, y, **kw):
            captured.update(kw)
            return real(self_inner, X, y, **kw)

        monkeypatch.setattr(BaseHMM, "decode_state", spy)
        fitted_model.decode_state(
            glm_hmm_data["X"], glm_hmm_data["y"], state_format="index"
        )
        assert captured["state_format"] == "index"

    def test_pynapple_input_returns_tsdframe(self, fitted_model, glm_hmm_data):
        n = glm_hmm_data["X"].shape[0]
        X_tsd = nap.TsdFrame(t=np.arange(n, dtype=float), d=glm_hmm_data["X"])
        y_tsd = nap.Tsd(t=np.arange(n, dtype=float), d=glm_hmm_data["y"])
        assert isinstance(fitted_model.smooth_proba(X_tsd, y_tsd), nap.TsdFrame)

    @pytest.mark.parametrize("n_nan", [0, 3])
    def test_score_aggregates_per_sample_terms(
        self, n_nan, fitted_model, glm_hmm_data, monkeypatch
    ):
        """score passes the per-sample terms of the valid samples to the aggregator and returns its output."""
        computed = []
        real = BaseHMM._log_normalizers

        def spy(self_inner, *args):
            out = real(self_inner, *args)
            computed.append(out)
            return out

        monkeypatch.setattr(BaseHMM, "_log_normalizers", spy)
        received = []

        def aggregate(terms):
            received.append(terms)
            return "aggregated"

        X = np.array(glm_hmm_data["X"], dtype=float)
        X[:n_nan] = np.nan
        out = fitted_model.score(
            X, glm_hmm_data["y"], aggregate_sample_scores=aggregate
        )

        assert out == "aggregated"
        assert received[0].shape == (X.shape[0] - n_nan,)
        np.testing.assert_array_equal(received[0], computed[0])

    def test_score_default_aggregate_is_mean(self, fitted_model, glm_hmm_data):
        """The default score is the mean of the per-sample terms."""
        X, y = glm_hmm_data["X"], glm_hmm_data["y"]
        terms = fitted_model.score(X, y, aggregate_sample_scores=lambda x: x)
        np.testing.assert_allclose(fitted_model.score(X, y), jnp.mean(terms))


def test_get_optimal_solver_params_config():
    """GLMHMM has no SVRG optimal-params config: returns (None, None, None)
    (glm_hmm.py:1258-1260)."""
    assert GLMHMM(n_states=2)._get_optimal_solver_params_config() == (
        None,
        None,
        None,
    )


# ---------------------------------------------------------------------------
# E-step routing
# ---------------------------------------------------------------------------

# Derived from the registry rather than written out, so a third E-step reaches
# every test below without touching this file. The guard in TestEStepRouting
# keeps the two registries and the setter from drifting apart from each other.
ESTEP_TYPES = tuple(FORWARD_BACKWARD)


def _spy_registry(monkeypatch, registry, key):
    """Wrap ``registry[key]`` with a spy that forwards to the real callable.

    The dict counterpart of ``_spy_calls``: the E-step implementations are selected
    by ``registry[self._estep_type]`` rather than by attribute, so the entry has to
    be replaced with ``setitem``. Patching the item rather than rebinding the module
    attribute is also what makes this visible from ``glm_hmm.py``, which imports
    ``FORWARD_BACKWARD`` by name and so holds a reference to the same dict.

    Returns a list of ``(args, kwargs)`` tuples per call.
    """
    calls = []
    real = registry[key]

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setitem(registry, key, spy)
    return calls


class TestEStepRouting:
    """``estep_type`` selects which registry entry every E-step call site reaches."""

    @staticmethod
    def _spy_both(monkeypatch, registry):
        return {key: _spy_registry(monkeypatch, registry, key) for key in ESTEP_TYPES}

    @staticmethod
    def _fit_model(glm_hmm_data, estep_type, **kwargs):
        """Fit on the small fixture for one iteration, the least that leaves a model fitted."""
        model = GLMHMM(
            n_states=glm_hmm_data["n_states"],
            observation_model="Bernoulli",
            estep_type=estep_type,
            maxiter=1,
            **kwargs,
        )
        model.fit(
            glm_hmm_data["X"],
            glm_hmm_data["y"],
            init_params=filter_params(glm_hmm_data["init_params"], model),
            session_starts=glm_hmm_data["session_starts"],
        )
        return model

    @pytest.mark.parametrize("estep_type", ESTEP_TYPES)
    def test_fit_routes_to_selected_estep(self, monkeypatch, glm_hmm_data, estep_type):
        """``fit`` reaches the forward-backward implementation ``estep_type`` names."""
        calls = self._spy_both(monkeypatch, FORWARD_BACKWARD)
        self._fit_model(glm_hmm_data, estep_type)

        other = next(key for key in ESTEP_TYPES if key != estep_type)
        assert calls[estep_type]
        assert calls[other] == []

    @pytest.mark.parametrize(
        "method, base_method",
        [
            pytest.param("smooth_proba", "_smooth_proba", id="smooth_proba"),
            pytest.param("filter_proba", "_filter_proba", id="filter_proba"),
        ],
    )
    def test_inference_delegates_to_the_base(
        self, monkeypatch, glm_hmm_data, method, base_method, mock_glm_hmm_optimizer_run
    ):
        """The overrides here add documentation only, and reach the base implementation.

        Which E-step each base method then selects is checked in
        ``tests/test_hmm_base_class.py``, alongside the methods themselves.
        """
        model = self._fit_model(glm_hmm_data, "sequential")
        calls = _spy_calls(monkeypatch, BaseHMM, base_method)

        getattr(model, method)(glm_hmm_data["X"], glm_hmm_data["y"])

        assert len(calls) == 1

    def test_setting_estep_type_invalidates_the_solver(self, glm_hmm_data):
        """The optimizer partials are dropped, the E-step being bound into them."""
        model = GLMHMM(n_states=glm_hmm_data["n_states"], observation_model="Bernoulli")
        model.initialize_optimizer_and_state(
            filter_params(glm_hmm_data["init_params"], model),
            glm_hmm_data["X"],
            glm_hmm_data["y"],
        )
        assert model._optimizer_run is not None

        model.estep_type = "associative"
        assert model._optimizer_run is None
        assert model._optimizer_update is None

    def test_update_follows_a_change_of_estep_type(self, monkeypatch, glm_hmm_data):
        """``update`` after switching runs the new algorithm, not the bound one.

        Regression test: the E-step is bound into ``_optimizer_update`` by
        ``eqx.Partial`` when the solver is instantiated, so without invalidation the
        switch would be silently ignored here.
        """
        X, y = glm_hmm_data["X"], glm_hmm_data["y"]
        model = GLMHMM(n_states=glm_hmm_data["n_states"], observation_model="Bernoulli")
        init_params, session_starts = (
            filter_params(glm_hmm_data["init_params"], model),
            glm_hmm_data["session_starts"],
        )

        model.initialize_optimizer_and_state(init_params, X, y)  # binds sequential

        model.estep_type = "associative"
        # the spies must be installed before the solver is rebuilt: the E-step is
        # bound into the partials there, not looked up when update runs.
        calls = self._spy_both(monkeypatch, FORWARD_BACKWARD)
        opt_state = model.initialize_optimizer_and_state(init_params, X, y)
        model.update(init_params, opt_state, X, y, session_starts)

        assert calls["associative"]
        assert calls["sequential"] == []


class TestGetEmptyParams:
    """_get_empty_params returns a GLMHMMParams with correct shapes derived from X, y, and n_states."""

    @pytest.fixture
    def empty(self):
        model = GLMHMM(N_STATES, "Gaussian")
        X = np.ones((20, N_FEATURES))
        y = np.zeros(20)
        return model._get_empty_params(X, y)

    def test_returns_glm_hmm_params(self, empty):
        assert isinstance(empty, GLMHMMParams)

    def test_coef_shape(self, empty):
        assert empty.model_params.coef.shape == (N_FEATURES, N_STATES)

    def test_intercept_shape(self, empty):
        assert empty.model_params.intercept.shape == (N_STATES,)

    def test_scale_shape(self, empty):
        assert empty.model_params.obs_params["scale"].shape == (N_STATES,)

    def test_log_initial_prob_shape(self, empty):
        assert empty.hmm_params.log_initial_prob.shape == (N_STATES,)

    def test_log_transition_prob_shape(self, empty):
        assert empty.hmm_params.log_transition_prob.shape == (N_STATES, N_STATES)

    @pytest.mark.parametrize(
        "y, model_shape",
        [
            (np.zeros(20), (N_STATES,)),
            (np.zeros((20, 4)), (4, N_STATES)),
        ],
    )
    def test_params_shape(self, y, model_shape):
        shapes = GLMHMM(N_STATES, "Gaussian")._get_params_shape(
            np.ones((20, N_FEATURES)), y
        )
        expected = GLMHMMParams(
            model_params=GLMParams(
                coef=(N_FEATURES, *model_shape),
                intercept=model_shape,
                obs_params={"scale": model_shape},
            ),
            hmm_params=HMMParams(
                log_initial_prob=(N_STATES,),
                log_transition_prob=(N_STATES, N_STATES),
            ),
        )
        assert shapes == expected

    @pytest.mark.parametrize(
        "X, y, expectation",
        [
            (
                jnp.ones((3, 1), dtype=jnp.float32),
                jnp.ones(3, dtype=jnp.float32),
                does_not_raise(),
            ),
            (
                jnp.ones((3, 1), dtype=jnp.int16),
                jnp.ones(3, dtype=jnp.int16),
                does_not_raise(),
            ),
            (
                [jnp.ones((3, 1), dtype=jnp.int16)] * 2,
                jnp.ones(3, dtype=jnp.int16),
                does_not_raise(),
            ),
            (
                jnp.ones((3, 1), dtype=jnp.float32),
                jnp.ones(3, dtype=jnp.int16),
                pytest.raises(ValueError, match="X and y have mixed dtypes"),
            ),
            (
                [jnp.ones((3, 1), dtype=jnp.int16)] * 2,
                jnp.ones(3, dtype=jnp.float32),
                pytest.raises(ValueError, match="X and y have mixed dtypes"),
            ),
            (
                [
                    jnp.ones((3, 1), dtype=jnp.int16),
                    jnp.ones((3, 1), dtype=jnp.float32),
                ],
                jnp.ones(3, dtype=jnp.int16),
                pytest.raises(ValueError, match="X and y have mixed dtypes"),
            ),
        ],
    )
    def test_mixed_types_raise(self, X, y, expectation):
        with expectation:
            GLMHMM(N_STATES)._get_empty_params(X, y)
