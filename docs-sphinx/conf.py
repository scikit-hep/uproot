# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
# import os
# import sys
# sys.path.insert(0, os.path.abspath("."))

# -- Project information -----------------------------------------------------

project = "Uproot"
copyright = "2017-2021, Jim Pivarski"
author = "Jim Pivarski"

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named "sphinx.ext.*") or your custom
# ones.
extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx_llm.txt"]

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# -- Options for LLM-friendly output -----------------------------------------

# The default is the full README, which is too long for the summary block
llms_txt_description = (
    "Uproot is a library for reading and writing ROOT files in pure Python and"
    " NumPy, without a dependency on C++ ROOT."
)

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "sphinx_rtd_theme"
html_logo = "../docs-img/logo/logo-300px-white.png"
html_show_sourcelink = False
html_theme_options = {"logo_only": True, "sticky_navigation": False}

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = []  # "_static"

# Additional stuff
master_doc = "index"

exec(open("prepare_docstrings.py").read(), dict(globals()))
exec(open("make_changelog.py").read(), dict(globals()))


def exclude_private_pages(app):
    # Sphinx still indexes Python objects on pages marked :nosearch:.
    # Prune those pages before Sphinx serializes the HTML search index.
    indexer = getattr(app.builder, "indexer", None)
    if indexer is not None:
        indexer.prune(
            {
                name
                for name in app.env.all_docs
                if "nosearch" not in app.env.metadata.get(name, {})
            }
        )
    return []


def setup(app):
    app.connect("html-collect-pages", exclude_private_pages)
