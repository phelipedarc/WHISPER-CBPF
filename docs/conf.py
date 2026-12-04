"""Sphinx configuration for the WHISPER-CBPF documentation (built on Read the Docs)."""
import os
import sys

sys.path.insert(0, os.path.abspath(".."))
import whisper_cbpf  # noqa: E402

project = "WHISPER-CBPF"
author = "Phelipe Darc and the WHISPER-CBPF contributors"
copyright = "2025-2026, " + author
release = whisper_cbpf.__version__
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_nb",                   # Markdown pages and notebooks (shown with their saved outputs)
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",       # numpy-style docstrings
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
    "sphinx_design",
]

# The tutorials are run once on a GPU and saved with their outputs; Read the Docs only renders them.
nb_execution_mode = "off"
myst_enable_extensions = ["colon_fence", "dollarmath", "amsmath", "deflist", "substitution"]
myst_heading_anchors = 3

autodoc_typehints = "none"
autodoc_member_order = "bysource"
autodoc_default_options = {"members": False}
# The JAX half is imported lazily; nothing GPU-related is needed to build the docs.
autodoc_mock_imports = ["jax", "jaxlib", "numpyro", "pymc", "pytensor", "torch", "sbi", "redback",
                        "diffrax", "bilby"]
napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_rtype = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "astropy": ("https://docs.astropy.org/en/stable", None),
}

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "_scripts", "tutorials/data",
                    "**.ipynb_checkpoints",
                    "MIGRATION.md"]  # commented out of the site (see index.md)
# The in-depth guides link to files of the repository (README.md, tests/...) that are not pages.
suppress_warnings = ["myst.xref_missing", "myst.header"]

html_theme = "furo"
html_title = f"WHISPER-CBPF {release}"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_favicon = "_static/favicon.png"
html_theme_options = {
    "light_logo": "whisper_logo.png",
    "dark_logo": "whisper_logo.png",
    "sidebar_hide_name": True,
    "source_repository": "https://github.com/phelipedarc/WHISPER-CBPF",
    "source_branch": "main",
    "source_directory": "docs/",
    "light_css_variables": {"color-brand-primary": "#1d4f9c", "color-brand-content": "#1d4f9c"},
    "dark_css_variables": {"color-brand-primary": "#7fa8e8", "color-brand-content": "#7fa8e8"},
}
pygments_style = "friendly"
pygments_dark_style = "monokai"
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True
