"""Sphinx configuration for the meshferry documentation (mirrors kneemesh's and biomech_sim_core's)."""

import re
from importlib.metadata import metadata

_metadata = metadata("meshferry")

project = "meshferry"
author = "Scott Sibole"
copyright = f"2026, {author}"
release = _metadata["Version"]

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build"]

myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3

napoleon_google_docstring = True
napoleon_numpy_docstring = False

autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_default_options = {"members": True, "show-inheritance": True}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
}

# Docstrings use `single backticks` for code, as in Markdown.
default_role = "literal"
# Untagged code blocks (and docstring `::` blocks) are shown as plain text, not guessed.
highlight_language = "text"

html_theme = "furo"
html_title = "meshferry"
copybutton_prompt_text = r"^\$ "
copybutton_prompt_is_regexp = True


# --- Docstrings are written in a plain, Markdown-like style. Two of its habits mean
# something else in reStructuredText: |x| (a substitution there) and a word ending in
# "_" (a link target there). Escape both, outside `code` spans and literal blocks.
_CODE = re.compile(r"(``[^`]*``|`[^`]*`)")
_TRAILING_UNDERSCORE = re.compile(r"(?<=\w)_(?=[\s.,;:)\]]|$)")


def _escape(text: str) -> str:
    parts = _CODE.split(text)
    for i in range(0, len(parts), 2):  # even parts are outside code spans
        parts[i] = _TRAILING_UNDERSCORE.sub(r"\\_", parts[i].replace("|", r"\|"))
    return "".join(parts)


def _plain_docstrings(app, what, name, obj, options, lines: list[str]) -> None:
    literal_indent: int | None = None  # inside a literal block (after "::"), its parent's indent
    for i, line in enumerate(lines):
        indent = len(line) - len(line.lstrip())
        if literal_indent is not None:
            if line.strip() and indent <= literal_indent:
                literal_indent = None
            else:
                continue
        lines[i] = _escape(line)
        if line.rstrip().endswith("::"):
            literal_indent = indent


def setup(app):
    app.connect("autodoc-process-docstring", _plain_docstrings)
