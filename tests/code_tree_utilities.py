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


def public_callers_of(cls, attr_name, target_methods):
    """Map each public method of `outer_cls` to the methods in `target_methods`
    it reaches on `self.<attr_name>`, directly or through other self methods."""

    direct_targets = defaultdict(
        set
    )  # method name -> targets it calls itself (any class in the MRO)
    self_refs = defaultdict(
        set
    )  # method name -> self.<name> lookups (any class in the MRO)
    for _, func_node in _iter_nemos_methods(cls):
        found_targets, found_self_refs = set(), set()
        for node in ast.walk(func_node):
            if not isinstance(node, ast.Attribute):
                continue
            owner = node.value  # the part before the last dot

            # self.<attr_name>.<method>: a call into the wrapped instance
            if (
                isinstance(owner, ast.Attribute)
                and owner.attr == attr_name
                and isinstance(owner.value, ast.Name)
                and owner.value.id == "self"
                and node.attr in target_methods
            ):
                found_targets.add(node.attr)

            # self.<name>: maybe another method; non-methods are dropped in the walk
            elif isinstance(owner, ast.Name) and owner.id == "self":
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
            if targets and not name.startswith("_")
        }
    )
    return result


WRITE_CALLS = {"setattr", "delattr", "object.__setattr__", "object.__delattr__"}


def _is_write_call(node):
    """Whether ``node`` is a call to one of ``WRITE_CALLS`` with an attribute-name argument."""
    return (
        isinstance(node, ast.Call)
        and ast.unparse(node.func) in WRITE_CALLS
        and len(node.args) > 1
    )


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
