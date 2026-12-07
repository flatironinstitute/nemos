"""Index the tagged examples, and link to them filtered by tag.

Every tutorial and how-to guide carries a ``nemos_tags`` block in its
frontmatter (see ``developers_notes/10-example_tags.md``). This extension

- writes those blocks to ``_static/examples.json``, which the Example Finder
  page filters;
- provides the ``nemos-examples`` directive, a link to the Example Finder with
  the filters given as options, e.g. ``:model: GLM, PopulationGLM``;
- provides the ``nemos-examples`` role, the same link inline, with the filters
  given as ``field=values`` pairs, e.g. ``spike counts <observation_model=Poisson>``.
"""

import json
from pathlib import Path
from urllib.parse import quote

from docutils import nodes
from sphinx.util.docutils import SphinxDirective, SphinxRole
from sphinx.util.nodes import split_explicit_title

FIELDS = ("model", "observation_model", "regularizer", "signal", "topic", "data")


def write_examples_index(app, exception):
    """Collect the ``nemos_tags`` of every example into ``_static/examples.json``.

    Written into the build rather than the sources, so it is never out of step
    with the pages it links to.
    """
    if exception is not None:
        return
    env = app.env
    examples = []
    for docname in sorted(env.found_docs):
        tags = env.metadata[docname].get("nemos_tags")
        if tags is None:
            continue
        examples.append(
            {
                "title": env.titles[docname].astext(),
                "url": app.builder.get_target_uri(docname),
                # myst_parser hands nested frontmatter over as a JSON string
                **json.loads(tags),
            }
        )
    out = Path(app.outdir) / "_static" / "examples.json"
    out.write_text(json.dumps(examples, indent=2))


def finder_uri(env, filters):
    """Address of the Example Finder filtered by ``filters``, relative to the current page."""
    # values in a field are comma-separated, as in the Example Finder's address
    query = "&".join(
        f"{field}={','.join(quote(v.strip()) for v in values.split(','))}"
        for field, values in filters.items()
    )
    uri = env.app.builder.get_relative_uri(env.docname, "examples")
    return f"{uri}?{query}"


class ExamplesDirective(SphinxDirective):
    """Link to the Example Finder, filtered by the options."""

    option_spec = {field: str for field in FIELDS}

    def run(self):
        link = nodes.reference(
            "",
            "See the examples in the Example Finder",
            refuri=finder_uri(self.env, self.options),
        )
        return [nodes.paragraph("", "", link)]


class ExamplesRole(SphinxRole):
    """Inline link to the Example Finder, filtered by ``field=values`` pairs separated by ``;``."""

    def run(self):
        has_title, title, target = split_explicit_title(self.text)
        filters = dict(pair.strip().split("=") for pair in target.split(";"))
        link = nodes.reference(
            self.rawtext,
            title if has_title else "examples",
            refuri=finder_uri(self.env, filters),
        )
        return [link], []


def setup(app):
    app.add_directive("nemos-examples", ExamplesDirective)
    app.add_role("nemos-examples", ExamplesRole())
    app.connect("build-finished", write_examples_index)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
