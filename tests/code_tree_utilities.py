import ast
import inspect
import textwrap
from collections import defaultdict


def _iter_nemos_methods(cls):
    """Yield ``(class, function_node)`` for every method defined by a nemos class in the MRO of ``cls``."""
    for outer_cls in cls.__mro__:
        if not outer_cls.__module__.startswith("nemos."):
            continue
        source = textwrap.dedent(inspect.getsource(outer_cls))
        tree = ast.parse(source)
        class_node = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef))

        for func_node in class_node.body:
            # skip class attributes, nested classes, etc.
            if isinstance(func_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield outer_cls, func_node


def _is_setter(func_node):
    """Whether ``func_node`` is decorated as a property setter."""
    return any(ast.unparse(d).endswith(".setter") for d in func_node.decorator_list)


def _is_property(func_node):
    """Whether ``func_node`` is a property getter or setter."""
    return _is_setter(func_node) or any(
        ast.unparse(d) == "property" for d in func_node.decorator_list
    )


def _public_reachers(cls, find_targets, accessor="both"):
    """Map each public method of ``cls`` to the targets it reaches, directly or through other self methods.

    ``find_targets(node)`` returns the targets ``node`` hits. ``accessor`` selects the
    body that a ``self.<property>`` reference follows: the getter (``"getter"``), the
    setter (``"setter"``), or both of them (``"both"``).
    """
    if accessor not in ("both", "getter", "setter"):
        raise ValueError(f"Unknown accessor {accessor!r}.")

    direct_targets = defaultdict(
        set
    )  # method name -> targets it calls itself (any class in the MRO)
    self_refs = defaultdict(
        set
    )  # method name -> self.<name> lookups (any class in the MRO)
    properties = set()
    for _, func_node in _iter_nemos_methods(cls):
        if _is_property(func_node):
            properties.add(func_node.name)
            # skip the accessor that is not followed
            if (accessor == "getter" and _is_setter(func_node)) or (
                accessor == "setter" and not _is_setter(func_node)
            ):
                continue
        found_targets, found_self_refs = set(), set()
        for node in ast.walk(func_node):
            found_targets |= find_targets(node)
            # self.<name>: maybe another method; non-methods are dropped in the walk
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
            ):
                found_self_refs.add(node.attr)

        direct_targets[func_node.name] |= found_targets
        self_refs[func_node.name] |= found_self_refs

    # keys: outer-class methods (public and private)
    # values: set of MyClass methods each one ends up calling, directly or through other outer-class methods
    reachable = {}

    def collect_targets(method_name, visited):
        if method_name in reachable:
            return reachable[method_name]
        targets = set(direct_targets.get(method_name, ()))
        for ref in self_refs.get(method_name, ()):
            # follow only methods defined in the class, and don't loop on recursion
            if ref in direct_targets and ref not in visited:
                targets |= collect_targets(ref, visited | {ref})
        return targets

    for method_name in direct_targets:
        reachable[method_name] = collect_targets(method_name, {method_name})

    result = defaultdict(set)
    result.update(
        {
            name: targets
            for name, targets in reachable.items()
            if targets
            and not name.startswith("_")
            # with "both", a property that reaches a target is kept, as before the split
            and (accessor == "both" or name not in properties)
        }
    )
    return result


def public_callers_of(cls, attr_name, target_methods, accessor="both"):
    """Map each public method of `outer_cls` to the methods in `target_methods`
    it reaches on `self.<attr_name>`, directly or through other self methods."""

    def find_targets(node):
        # self.<attr_name>.<method>: a call into the wrapped instance
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == attr_name
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id == "self"
            and node.attr in target_methods
        ):
            return {node.attr}
        return set()

    return _public_reachers(cls, find_targets, accessor)


WRITE_CALLS = {"setattr", "delattr", "object.__setattr__", "object.__delattr__"}


def _is_write_call(node):
    """Whether ``node`` is a call to one of ``WRITE_CALLS`` with an attribute-name argument."""
    return (
        isinstance(node, ast.Call)
        and ast.unparse(node.func) in WRITE_CALLS
        and len(node.args) > 1
    )


def _is_fit_state_name(name_node):
    """Whether ``name_node`` spells a fit-state name: a literal ending in ``_`` or ``<expr> + "_"``."""
    if isinstance(name_node, ast.Constant):
        return name_node.value.endswith("_") and not name_node.value.endswith("__")
    return (
        isinstance(name_node, ast.BinOp)
        and isinstance(name_node.right, ast.Constant)
        and name_node.right.value == "_"
    )


def _is_none(value_node):
    """Whether ``value_node`` is the literal ``None``."""
    return isinstance(value_node, ast.Constant) and value_node.value is None


def public_fit_state_writers(cls):
    """List the public methods of ``cls`` that set a fit-state attribute to a non-None value, directly or through other self methods."""

    def find_targets(node):
        # self.<name>_ = <value>
        if isinstance(node, ast.Assign) and not _is_none(node.value):
            return {
                t.attr
                for t in node.targets
                if isinstance(t, ast.Attribute)
                and isinstance(t.value, ast.Name)
                and t.value.id == "self"
                and _is_fit_state_name(ast.Constant(t.attr))
            }
        # setattr(self, "<name>_", <value>) or setattr(self, <expr> + "_", <value>)
        if (
            _is_write_call(node)
            and ast.unparse(node.func) == "setattr"
            and ast.unparse(node.args[0]) == "self"
            and _is_fit_state_name(node.args[1])
            and not _is_none(node.args[2])
        ):
            return {ast.unparse(node.args[1])}
        return set()

    return sorted(_public_reachers(cls, find_targets))


def attribute_writes(cls, attr_name):
    """List ``(class, function_node, node)`` for every write to ``attr_name`` in the nemos methods of ``cls``."""
    writes = []
    for outer_cls, func_node in _iter_nemos_methods(cls):
        for node in ast.walk(func_node):
            # <x>.<attr_name> = ... or del <x>.<attr_name>
            is_store = (
                isinstance(node, ast.Attribute)
                and node.attr == attr_name
                and isinstance(node.ctx, (ast.Store, ast.Del))
            )
            # setattr(x, "<attr_name>", ...), delattr(x, "<attr_name>"), object.__setattr__(...)
            is_literal_call = (
                _is_write_call(node)
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == attr_name
            )
            if is_store or is_literal_call:
                writes.append((outer_cls, func_node, node))
    return writes


def computed_name_writes(cls):
    """List ``(class, function_node, node)`` for every ``WRITE_CALLS`` call whose attribute name is not a literal."""
    return [
        (outer_cls, func_node, node)
        for outer_cls, func_node in _iter_nemos_methods(cls)
        for node in ast.walk(func_node)
        if _is_write_call(node) and not isinstance(node.args[1], ast.Constant)
    ]


if __name__ == "__main__":
    import nemos as nmo

    targets = {"log_likelihood", "_negative_log_likelihood"}
    PATHS = public_callers_of(nmo.glm.PopulationGLM, "_observation_model", targets)
    print(PATHS)
