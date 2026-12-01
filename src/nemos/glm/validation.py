"""Validation classes for GLM and PopulationGLM models."""

from typing import Any, Callable, Dict, Literal, Optional, Tuple, Union

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike
from numpy.typing import ArrayLike, NDArray

from .. import validation
from .._read_only_dict import ReadOnlyDict
from ..base_validator import RegressorValidator
from ..observation_models import Observations
from ..pytrees import FeaturePytree
from ..tree_utils import pytree_map_and_reduce, tree_astype
from ..typing import DESIGN_INPUT_TYPE
from .params import FromGLMParams, GLMParams, GLMUserParams, ToGLMParams


class GLMValidator(RegressorValidator[GLMUserParams, GLMParams]):
    """
    Validator for single-neuron GLM models.

    Validates and transforms user-provided parameters, inputs, and checks consistency
    between parameters and data for single-neuron GLMs. Single-neuron GLMs have:
    - 1D coefficients: shape (n_features,) or dict of (n_features,) arrays
    - 1D intercept: shape (1,)
    - 2D input X: shape (n_samples, n_features) or pytree of same
    - 1D output y: shape (n_samples,)

    This validator extends RegressorValidator with GLM-specific validation logic,
    including custom error messages and consistency checks between model parameters
    and input data.
    """

    config: dict = None
    expected_param_dims: ReadOnlyDict[Any, int] = ReadOnlyDict(
        {
            "coef": 1,
            "intercept": 1,
            "dispersion": 1,
        }
    )  # this should be (coef.ndim, intercept.ndim)
    # Shared param names
    # the attribute should include the names of the
    # parameters that are fit directly.
    model_param_names: frozenset[str] = frozenset(
        {
            "coef",
            "intercept",
        }
    )
    model_class: str = "GLM"
    X_dimensionality: int = 2
    y_dimensionality: int = 1
    params_validation_sequence: Tuple[Tuple[str, None] | Tuple[str, dict[str, Any]]] = (
        *RegressorValidator.params_validation_sequence[:2],
        (
            "check_array_dimensions",
            dict(
                err_message_format="Invalid parameter dimensionality. coef must be an array "
                "or pytree with array leaves of shape "
                "(n_features, ). intercept must be of shape (1,)."
            ),
        ),
        *RegressorValidator.params_validation_sequence[3:],
        ("validate_intercept_shape", None),
    )
    to_model_params: Callable[[GLMUserParams], GLMParams] = None
    from_model_params: Callable[[GLMParams], GLMUserParams] = None

    def with_observation_model(self, observation_model: Observations) -> "GLMValidator":
        """Return a copy of the validator configured for the observation model parameters."""
        return eqx.tree_at(
            lambda x: (x.to_model_params, x.from_model_params, x.model_param_names),
            self,
            (
                ToGLMParams(observation_model.map_to),
                FromGLMParams(observation_model.map_from),
                # model_param_names includes only the parameters that are fit
                # separable parameters such has the scale of the gaussian, are
                # estimated a posteriori and should not be listed here
                frozenset(
                    {
                        *self.__class__.model_param_names,
                        *[
                            k
                            for k, v in observation_model.extra_params.items()
                            if not v.separable
                        ],
                    }
                ),
            ),
            is_leaf=lambda x: x is None,
        )

    def validate_intercept_shape(
        self, params: GLMParams[jnp.ndarray | NDArray], **kwargs
    ):
        """
        Perform GLM-specific parameter validation.

        Validates that the intercept has the correct shape for a single-neuron GLM.

        Parameters
        ----------
        params : GLMParams
            GLM parameters with coef and intercept attributes.
        **kwargs
            Additional keyword arguments (unused).

        Returns
        -------
        GLMParams
            The validated parameters.

        Raises
        ------
        ValueError
            If intercept does not have shape (1,).
        """
        # check intercept shape
        if params.intercept is not None and params.intercept.shape != (1,):
            raise ValueError(
                "Intercept term should be a one-dimensional array with shape ``(1,)``."
            )
        return params

    def additional_validation_param_specs(
        self, params: GLMParams[jnp.ndarray | NDArray], **kwargs
    ) -> GLMParams[jnp.ndarray | NDArray]:
        """Add the GLM intercept-shape check to a partial parameter specification.

        The intercept is optional in a spec (``None`` when left learnable), so the
        shape check only runs when an intercept is actually fixed.
        """
        if params.intercept is not None:
            self.validate_intercept_shape(params)
        return params

    def check_array_dimensions(
        self,
        params: GLMUserParams[jnp.ndarray | NDArray],
        err_msg: Optional[str] = None,
        err_message_format: str = None,
    ) -> GLMUserParams[jnp.ndarray | NDArray]:
        """
        Check array dimensions with custom error formatting for GLM parameters.

        Overrides the base implementation to provide GLM-specific error messages
        that include the actual shapes of the provided coefficient and intercept arrays.

        Parameters
        ----------
        params : GLMUserParams
            User-provided parameters as a tuple (coef, intercept).
        err_msg : str, optional
            Custom error message (unused, overridden by err_message_format).
        err_message_format : str, optional
            Format string for error message that takes two shape arguments.

        Returns
        -------
        GLMUserParams
            The validated parameters.

        Raises
        ------
        ValueError
            If arrays have incorrect dimensionality.
        """
        shapes = {
            k: jax.tree_util.tree_map(lambda x: x.shape, v) for k, v in params.items()
        }
        err_msg = err_message_format
        for k, s in shapes.items():
            err_msg += f"\n- The provided {k} is shape {s}."
        return super().check_array_dimensions(params, err_msg=err_msg)

    def check_user_params_structure(
        self, params: GLMUserParams, **kwargs
    ) -> GLMUserParams:
        """
        Validate that user parameters are a two-element structure.

        Parameters
        ----------
        params : GLMUserParams
            User-provided parameters (should be a tuple/list of length 2).
        **kwargs
            Additional keyword arguments (unused).

        Returns
        -------
        GLMUserParams
            The validated parameters.

        Raises
        ------
        ValueError
            If parameters do not have length two.
        """
        if not isinstance(params, dict):
            raise TypeError("Parameters must of dictionary type.")
        if not params.keys() <= self.model_param_names:
            raise KeyError(f"Parameters must have keys {list(self.model_param_names)}.")
        return params

    def validate_consistency(
        self,
        params: GLMParams[jnp.ndarray | NDArray],
        X: Optional[DESIGN_INPUT_TYPE] = None,
        y: Optional[jnp.ndarray] = None,
    ):
        """
        Validate consistency between parameters and inputs for single-neuron GLM.

        For single-neuron GLM, only validates feature consistency with X.
        Does not validate y since it's 1D (single neuron, no neuron axis to check).
        """
        if params.coef is None:
            return
        if X is not None:
            # check that X and params.coef have the same structure
            msg = "X and coef have mismatched structure."
            if isinstance(X, FeaturePytree):
                data = X.data
                msg += (
                    " X was provided as a FeaturePytree, and coef should be a dictionary with matching keys. "
                    f"X keys are ``{X.keys()}``, the provided coef is {params.coef} instead."
                )
            else:
                data = X
                msg += (
                    f" X has pytree structure ``{jax.tree_util.tree_structure(X)}``, "
                    f"but coef has structure ``{jax.tree_util.tree_structure(params.coef)}``."
                )

            validation.check_tree_structure(
                data,
                params.coef,
                err_message=msg,
            )
            # check the consistency of the feature axis
            validation.check_tree_axis_consistency(
                params.coef,
                data,
                axis_1=0,
                axis_2=1,
                err_message="Inconsistent number of features. "
                f"Model coefficients have {jax.tree_util.tree_map(lambda p: p.shape[0], params.coef)} features, "
                f"X has {jax.tree_util.tree_map(lambda x: x.shape[1], X)} features instead!",
            )

    @staticmethod
    def validate_and_cast_feature_mask(
        feature_mask: Union[DESIGN_INPUT_TYPE, dict[str, ArrayLike], ArrayLike, None],
        data_type: Optional[DTypeLike] = None,
    ) -> Union[dict[str, jnp.ndarray], jnp.ndarray, None]:
        """
        Validate and cast a feature mask to JAX arrays.

        Validates that the feature mask contains only 0s and 1s, then converts
        it to JAX arrays with the specified data type. Handles pytree inputs
        by extracting the underlying data. Subclasses can extend
        this to add parameter-specific validation (e.g., checking that mask
        shape matches parameter dimensions).

        Parameters
        ----------
        feature_mask :
            Feature mask indicating which features are used. Must contain only 0s and 1s.
            If a pytree, the underlying data dict is extracted.
        data_type :
            Target data type for the mask arrays. Defaults to float.

        Returns
        -------
        :
            The validated and cast feature mask, or None if input was None.

        Raises
        ------
        ValueError
            If feature_mask contains values other than 0 or 1.
        """
        if feature_mask is None:
            return None

        # Extract data if needed
        if isinstance(feature_mask, FeaturePytree):
            feature_mask = feature_mask.data

        # Convert values to jnp.asarray
        (feature_mask,) = tree_astype(feature_mask, dtype=data_type)

        if pytree_map_and_reduce(
            lambda x: jnp.any(jnp.logical_and(x != 0, x != 1)), any, feature_mask
        ):
            raise ValueError("'feature_mask' must contain only 0s and 1s!")

        return feature_mask

    def feature_mask_consistency(
        self,
        feature_mask: Union[dict[str, jnp.ndarray], jnp.ndarray] | None,
        params: GLMParams[jnp.ndarray | NDArray],
    ):
        """Check that feature_mask mirrors the structure and the shape of ``params.coef``."""
        if feature_mask is None:
            return
        validation.check_tree_structure(
            params.coef,
            feature_mask,
            err_message=f"feature_mask and X must have the same structure, but feature_mask has structure  "
            f"{jax.tree_util.tree_structure(feature_mask)}, coef is of "
            f"{jax.tree_util.tree_structure(params.coef)} structure instead!",
        )

        shape_match = pytree_map_and_reduce(
            lambda fm, coef: fm.shape == self._expected_mask_shape(coef),
            all,
            feature_mask,
            params.coef,
        )
        if not shape_match:
            raise ValueError(
                "The ``feature_mask`` must match the shape of the ``coef``, leaf by leaf. "
                f"Expected "
                f"{jax.tree_util.tree_map(lambda c: self._expected_mask_shape(c), params.coef)}, "
                f"got {jax.tree_util.tree_map(lambda m: m.shape, feature_mask)} instead. "
                "A pytree mask holding one entry per neuron is no longer accepted; broadcast "
                "it to the shape of the coefficients."
            )

    @staticmethod
    def _expected_mask_shape(coef: jnp.ndarray) -> tuple[int, ...]:
        """Shape a ``feature_mask`` leaf must have to mask ``coef``.

        The mask selects features, so it carries one entry per coefficient the model
        estimates. Subclasses whose coefficients carry an axis the mask does not
        distinguish (the classes of a classifier) drop that axis here.
        """
        return coef.shape


class PopulationGLMValidator(GLMValidator):
    """
    Validator for population (multi-neuron) GLM models.

    Validates and transforms user-provided parameters, inputs, and checks consistency
    between parameters and data for population GLMs. Population GLMs have:
    - 2D coefficients: shape (n_features, n_neurons) or dict of (n_features, n_neurons) arrays
    - 1D intercept: shape (n_neurons,)
    - 2D input X: shape (n_samples, n_features) or pytree of same
    - 2D output y: shape (n_samples, n_neurons)

    This validator extends GLMValidator with additional validation for the neuron dimension,
    checking that the number of neurons is consistent between model parameters and output y.
    """

    y_dimensionality: int = 2
    expected_param_dims: ReadOnlyDict[Any, int] = ReadOnlyDict(
        {
            "coef": 2,
            "intercept": 1,
            "dispersion": 1,
        }
    )  # this should be (coef.ndim, intercept.ndim)
    model_class: str = "PopulationGLM"
    params_validation_sequence: Tuple[Tuple[str, None] | Tuple[str, dict[str, Any]]] = (
        *RegressorValidator.params_validation_sequence[:2],
        (
            "check_array_dimensions",
            dict(
                err_message_format="Invalid parameter dimensionality. "
                "coef must be an array or pytree "
                "with array leaves of shape (n_features, n_neurons). "
                "intercept must be of shape (n_neurons,)."
            ),
        ),
        *RegressorValidator.params_validation_sequence[3:],
    )

    def validate_consistency(
        self,
        params: GLMParams[jnp.ndarray | NDArray],
        X: Optional[DESIGN_INPUT_TYPE] = None,
        y: Optional[jnp.ndarray] = None,
    ):
        """
        Validate consistency between parameters and inputs for population GLM.

        For population GLM, validates both feature consistency with X and
        neuron count consistency with y (since y is 2D with shape (n_timebins, n_neurons)).
        """
        # First validate X consistency (features) using parent implementation
        super().validate_consistency(params, X=X, y=None)

        # Then validate y consistency (neurons) - specific to population GLM
        if y is not None:
            validation.check_array_shape_match_tree(
                params.coef,
                y,
                axis=1,
                err_message="Inconsistent number of neurons. "
                f"Model coefficients assume "
                f"{jax.tree_util.tree_map(lambda p: p.shape[1], params.coef)} neurons, "
                f"y has {jax.tree_util.tree_map(lambda x: x.shape[1], y)} neurons instead!",
            )
            n_neurons = y.shape[1]
            if params.intercept.shape[0] != n_neurons:
                raise ValueError(
                    "Inconsistent number of neurons. "
                    f"Intercept has shape {params.intercept.shape}, "
                    f"but y has {n_neurons} neurons"
                )
            matches = jax.tree_util.tree_map(
                lambda x: x.shape == (n_neurons,), params.obs_params
            )
            if not all(jax.tree_util.tree_leaves(matches)):
                msg = (
                    f"Inconsistent number of neurons. y has {n_neurons} neurons, "
                    "but the following parameters have shapes:"
                )
                msg += "".join(
                    [
                        "\n- '{}': {}".format(k, v.shape)
                        for k, v in params.obs_params.items()
                    ]
                )
                msg += f"\ninstead of ({n_neurons},)."
                raise ValueError(msg)

    def additional_validation_param_specs(
        self, params: GLMParams[jnp.ndarray | NDArray], **kwargs
    ) -> GLMParams[jnp.ndarray | NDArray]:
        """No setter-time intercept-shape check for population GLM.

        The intercept has shape ``(n_neurons,)`` and ``n_neurons`` is only known once
        ``y`` is available, so the exact shape is validated by ``validate_consistency``
        at fit time. ``check_array_dimensions`` still enforces the intercept ndim.
        """
        return params


class ClassifierGLMValidator(GLMValidator):
    """
    Validator for classifier GLM models.

    Validates and transforms user-provided parameters, inputs, and checks consistency
    between parameters and data for classifier GLMs. Classifier GLMs have:
    - 2D coefficients: shape (n_features, n_classes) or dict of (n_features, n_classes) arrays
    - 1D intercept: shape (n_classes,)
    - 2D input X: shape (n_samples, n_features) or pytree of same
    - 1D output y: shape (n_samples,) containing integer class labels
    """

    config: Dict[Literal["n_classes"], int] = eqx.field(kw_only=True)
    expected_param_dims: ReadOnlyDict[Any, int] = ReadOnlyDict(
        {
            "coef": 2,
            "intercept": 1,
            "dispersion": 1,
        }
    )  # this should be (coef.ndim, intercept.ndim)
    model_class: str = "ClassifierGLM"

    @staticmethod
    def _expected_mask_shape(coef: jnp.ndarray) -> tuple[int, ...]:
        """Drop the trailing class axis: a feature is masked for a neuron or not at all.

        Coefficients carry a class axis, but nothing distinguishes the classes when
        deciding whether a feature reaches a neuron, and a mask free to vary across
        classes would make the per-neuron residual degrees of freedom ambiguous. The
        mask is therefore ``(n_features, n_neurons)`` (or ``(n_features,)`` for the
        single-neuron classifier) and broadcasts over classes at prediction time.
        """
        return coef.shape[:-1]

    params_validation_sequence: Tuple[Tuple[str, None] | Tuple[str, dict[str, Any]]] = (
        *RegressorValidator.params_validation_sequence[:2],
        (
            "check_array_dimensions",
            dict(
                err_message_format="Invalid parameter dimensionality. "
                "coef must be an array or pytree "
                "with array leaves of shape (n_features, n_classes). "
                "intercept must be of shape (n_classes,)."
            ),
        ),
        (
            "validate_n_classes_shape",
            dict(
                intercept_err_format="intercept must have shape ({},) for n_classes={}. "
                "Got intercept with shape {}."
            ),
        ),
        *RegressorValidator.params_validation_sequence[3:],
    )

    def validate_n_classes_shape(
        self,
        params: GLMUserParams[jnp.ndarray | NDArray],
        intercept_err_format: str = None,
        **kwargs,
    ) -> GLMUserParams[jnp.ndarray | NDArray]:
        """
        Validate that coef and intercept last dimensions match n_classes.

        Parameters
        ----------
        params : GLMUserParams
            User-provided parameters as a tuple (coef, intercept).
        intercept_err_format : str
            Format string for intercept error message. Should have 3 placeholders:
            expected_class_dim, n_classes, actual_shape.
        """
        n_classes = self.config["n_classes"]
        for key, pytree in params.items():
            # Check coef last dimension
            param_class_mismatch = pytree_map_and_reduce(
                lambda c: c.shape[-1] != n_classes, any, pytree
            )
            if param_class_mismatch:
                if key == "coef":
                    coef_shapes = jax.tree_util.tree_map(lambda c: c.shape, pytree)
                    raise ValueError(
                        f"coef last dimension must be n_classes = {n_classes}. "
                        f"Got coef with shape(s) {coef_shapes}."
                    )
                elif key == "intercept":
                    raise ValueError(
                        intercept_err_format.format(n_classes, n_classes, pytree.shape)
                    )
                else:
                    raise KeyError(f"Unknown key '{key}' for GLM parameter dictionary.")
        return params

    def additional_validation_param_specs(
        self, params: GLMParams[jnp.ndarray | NDArray], **kwargs
    ) -> GLMParams[jnp.ndarray | NDArray]:
        """Check that a fixed intercept's class dimension matches ``n_classes``.

        The last axis of the intercept is ``n_classes`` (known from ``config``),
        so it can be checked at setter time. For the population classifier the neuron
        axis is left to ``validate_consistency`` at fit time. ``check_array_dimensions``
        already enforces the intercept ndim.
        """
        if params.intercept is not None:
            n_classes = self.config["n_classes"]
            if params.intercept.shape[-1] != n_classes:
                raise ValueError(
                    f"intercept last dimension must be n_classes = {n_classes}. "
                    f"Got intercept with shape {params.intercept.shape}."
                )
        return params

    def validate_consistency(
        self,
        params: GLMParams[jnp.ndarray | NDArray],
        X: Optional[DESIGN_INPUT_TYPE] = None,
        y: Optional[jnp.ndarray] = None,
    ):
        """
        Validate consistency between parameters and inputs for classifier GLM.

        For classifier GLM, validates feature consistency with X.
        Does not validate y since it's 1D (single output, no neuron axis to check).
        """
        if X is not None:
            # check that X and params.coef have the same structure
            msg = "X and coef have mismatched structure. "
            if isinstance(X, FeaturePytree):
                data = X.data
                msg += (
                    " X was provided as a FeaturePytree, and coef should be a dictionary with matching keys. "
                    f"X keys are ``{X.keys()}``, the provided coef is {params.coef} instead."
                )
            else:
                data = X
                msg += (
                    f" X has pytree structure ``{jax.tree_util.tree_structure(X)}``, "
                    f"but coef has structure ``{jax.tree_util.tree_structure(params.coef)}``."
                )

            validation.check_tree_structure(
                data,
                params.coef,
                err_message=msg,
            )
            # check the consistency of the feature axis
            # For classifier GLM: coef is (n_features, n_classes), X is (n_samples, n_features)
            validation.check_tree_axis_consistency(
                params.coef,
                data,
                axis_1=0,
                axis_2=1,
                err_message="Inconsistent number of features. "
                f"Model coefficients have {jax.tree_util.tree_map(lambda p: p.shape[0], params.coef)} features, "
                f"X has {jax.tree_util.tree_map(lambda x: x.shape[1], X)} features instead!",
            )

    @staticmethod
    def check_and_cast_y_to_integer(
        y: ArrayLike,
    ) -> jnp.ndarray:
        """Check that y is an array of integers.

        This method checks that the entries of y are all integers.
        If so, it converts the array to integer type.
        """
        y = jnp.asarray(y)
        if not jnp.issubdtype(y.dtype, jnp.integer):
            y_int = y.astype(int)
            if not jnp.all(y == y_int):
                raise ValueError("y must be an array of integers.")
        else:
            y_int = y
        return y_int


class PopulationClassifierGLMValidator(ClassifierGLMValidator):
    """
    Validator for population (multi-neuron) classifier GLM models.

    Validates and transforms user-provided parameters, inputs, and checks consistency
    between parameters and data for population classifier GLMs. Population classifier GLMs have:
    - 3D coefficients: shape (n_features, n_neurons, n_classes) or dict of same
    - 2D intercept: shape (n_neurons, n_classes)
    - 2D input X: shape (n_samples, n_features) or pytree of same
    - 2D output y: shape (n_samples, n_neurons) containing integer class labels per neuron
    """

    y_dimensionality: int = 2
    expected_param_dims: ReadOnlyDict[Any, int] = ReadOnlyDict(
        {
            "coef": 3,
            "intercept": 2,
            "dispersion": 2,  # Question: 2 or 1??
        }
    )  # this should be (coef.ndim, intercept.ndim)
    model_class: str = "PopulationClassifierGLM"
    params_validation_sequence: Tuple[Tuple[str, None] | Tuple[str, dict[str, Any]]] = (
        *RegressorValidator.params_validation_sequence[:2],
        (
            "check_array_dimensions",
            dict(
                err_message_format="Invalid parameter dimensionality. "
                "coef must be an array or pytree "
                "with array leaves of shape (n_features, n_neurons, n_classes). "
                "intercept must be of shape (n_neurons, n_classes)."
            ),
        ),
        (
            "validate_n_classes_shape",
            dict(
                intercept_err_format="intercept last dimension must be n_classes = {} "
                "for n_classes={}. Got intercept with shape {}."
            ),
        ),
        *RegressorValidator.params_validation_sequence[3:],
    )

    def validate_consistency(
        self,
        params: GLMParams[jnp.ndarray | NDArray],
        X: Optional[DESIGN_INPUT_TYPE] = None,
        y: Optional[jnp.ndarray] = None,
    ):
        """
        Validate consistency between parameters and inputs for population classifier GLM.

        For population classifier GLM, validates both feature consistency with X and
        neuron count consistency with y.
        """
        # First validate X consistency (features) using parent implementation
        super().validate_consistency(params, X=X, y=None)

        # Then validate y consistency (neurons) - specific to population classifier GLM
        if y is not None:
            # coef shape is (n_features, n_neurons, n_classes), y shape is (n_samples, n_neurons)
            validation.check_array_shape_match_tree(
                params.coef,
                y,
                axis=1,
                err_message="Inconsistent number of neurons. "
                f"Model coefficients assume "
                f"{jax.tree_util.tree_map(lambda p: p.shape[1], params.coef)} neurons, "
                f"y has {jax.tree_util.tree_map(lambda x: x.shape[1], y)} neurons instead!",
            )
