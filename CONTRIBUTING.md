# Contributing to uproot

Thank you for your interest in contributing to **uproot**! uproot is a community-driven project, and we welcome contributions of all kinds, including bug reports, feature requests, documentation improvements, and code contributions.

This guide will help you get started with contributing.

---

## 🚀 Quick Start

1. **Fork** the repository on GitHub.
2. **Clone** your fork locally:
   ```bash
   git clone git@github.com:YOUR_USERNAME/uproot.git
   cd uproot
   ```

3. **Set up the development environment**:

   We recommend using a conda environment. You can reproduce the full developer environment with:

   ```bash
   conda create -n uproot-py313 python=3.13
   conda activate uproot-py313

   # Add conda-forge channel and prioritize it
   conda config --add channels conda-forge
   conda config --set channel_priority strict

   # Install dependencies
   conda install xrootd
   conda install root
   conda install pandas
   conda install dask

   # pip-only dependencies
   pip install scikit-hep-testdata
   pip install rangehttpserver
   pip install boost_histogram
   pip install hist
   pip install dask_awkward
   pip install awkward-pandas
   pip install pytest-timeout
   pip install fsspec-xrootd
   pip install uv

   # Run local HTTP server (if needed for test data)
   python -m RangeHTTPServer
   ```

4. **Install Uproot in editable mode**:
   ```bash
   uv pip install -e. --group=dev
   ```

---

## 🌿 Branching and Naming Conventions

- Always work on a **feature branch**:
  ```bash
  git checkout -b YOUR_USERNAME/my-cool-feature
  ```
- Use descriptive names, such as:
  - `fix_streamer-parsing`
  - `feature_custom-interpretation-api`
  - `docs_improve-tutorials`

---

## 🎨 Code Style

- Use **pre-commit** for automatic linting, style issues, and formatting:
  ```bash
  pre-commit run --all

---

## ✅ Running Tests

Uproot uses **pytest** for testing.

To run the full test suite:
```bash
python -m pytest tests -ss -vv
```

To run a specific test module:
```bash
pytest tests/test_my_module.py
```

Some tests may depend on having ROOT or XRootD installed. These are covered in the environment setup.

---

## Before opening a pull request

Newly opened `good first issue` and `help wanted` issues attract drive-by pull requests, many of them AI-generated, that patch the symptom without a diagnosis or any prior coordination. Reviewing such a pull request often takes us longer than fixing the bug ourselves. To keep review time for contributions that move the project forward, we apply three gates.

1. **Assignment is required for labeled issues.** Before you open a pull request for an issue labeled `good first issue` or `help wanted`, comment on the issue with your diagnosis of the root cause and your planned approach, and wait for a maintainer to assign the issue to you. Contributors may hold **at most one active assigned issue** at a time. A pull request that links such an issue (for example with "Fixes #1234") and whose author is not assigned to it is closed automatically by the [PR assignment gate](.github/workflows/pr-gate.yml). Maintainers and collaborators are exempt.
2. **Bug fixes need a root-cause explanation.** A bug-fix pull request must explain, in your own words, *why* the bug happens (which code path, which assumption was wrong), not only what the patch changes, and it must add a minimal regression test that fails without the change and passes with it, in a new file named `tests/test_<issue-number>_<short_description>.py`. The [pull request template](.github/PULL_REQUEST_TEMPLATE.md) has a section for this. Bug-fix pull requests without a human-verified root-cause explanation, including unvetted AI-generated patches, will be **closed without review**.
3. **You are accountable for AI-assisted code.** AI tools are allowed (see [AI-assisted contributions](#-ai-assisted-contributions)), but you are fully responsible for understanding, testing, and defending every line of code you submit.

If your pull request was closed by these gates, that is not a judgement on you: follow the steps above and we will be glad to reopen it or review a new one.

---

## 🔃 Submitting a Pull Request

First check that the gates in [Before opening a pull request](#before-opening-a-pull-request) are met. Then:

1. Make sure all tests pass and your code is cleanly formatted.
2. Push your changes to your fork:
   ```bash
   git push origin YOUR_USERNAME/my-cool-feature
   ```
3. Open a pull request (PR) from your fork to the `main` branch of [scikit-hep/uproot](https://github.com/scikit-hep/uproot).
4. Fill in the PR template and explain what you did and why. For a bug fix, include the root cause and a regression test. The PR title must follow [Conventional Commits](https://www.conventionalcommits.org/) (for example `fix: ...` or `feat: ...`); a check enforces this and sets the `type/...` label.
5. Be responsive to feedback from reviewers—we’re all here to help!

---

## 🤖 AI-assisted contributions

We welcome the use of AI tools as part of the development process. They can be valuable aids for drafting, refactoring, documentation, and exploration. However, contributions to Uproot require human judgment, contextual understanding, and familiarity with the project’s structure, goals, and standards.

When using AI tools:

* **You remain the author of the contribution.** Review, understand, and test all AI-assisted code or documentation before submitting it under your name. You should be able to explain and defend the changes on request.
* **Avoid fully automated submissions.** Issues or pull requests generated end-to-end by automated tools, without meaningful human review or intent, are not appropriate.
* **Be respectful of reviewers’ time.** Ensure that both the content of the PR and its description reflect your own understanding. Reviewers should not be expected to infer authorship or unknowingly interact with an AI during review.
* **Disclose significant AI assistance.** If AI tools were used for a substantial portion of the contribution, please note this in the PR description. (This guide is an example of that: we used ChatGPT to help with the writing, and in this comment, we acknowledge that fact.)

Contributors are responsible for the correctness, maintainability, and long-term impact of all submitted changes, regardless of whether AI tools were used.

Pull requests that do not meet these expectations may be closed without review. Bug-fix pull requests must also meet the root-cause requirement in [Before opening a pull request](#before-opening-a-pull-request).

---

## 🐛 Reporting Bugs

1. Check if the bug is already reported on the [issue tracker](https://github.com/scikit-hep/uproot/issues).
2. If not, [open a new issue](https://github.com/scikit-hep/uproot/issues/new/choose) and provide:
   - A minimal reproducible example
   - Expected vs. actual behavior
   - Version info (`python -m uproot --version`)
   - Any relevant stack trace or logs

If you want to fix an existing issue yourself, say so in a comment on the issue. Maintainers can assign it to you. For issues labeled `good first issue` or `help wanted`, assignment is required before you open a pull request: see [Before opening a pull request](#before-opening-a-pull-request).

---

## 💡 Requesting Features

1. Search the issues to see if a similar feature has been discussed.
2. If not, open a **Feature Request** issue and describe:
   - What problem the feature solves
   - A suggested implementation or interface (if applicable)
   - Any related prior art in other libraries or experiments

---

## 📚 Improving Documentation

Documentation lives in the `docs-sphinx/` folder and is built using **Sphinx**. To build locally
make sure you have Sphinx and the ReadTheDocs theme installed in your virtualenv:
```bash
pip install sphinx sphinx-rtd-theme
```
Navigate to your docs folder and invoke the Sphinx builder to produce HTML in the _build/html directory:
```
cd docs-sphinx
sphinx-build -b html . _build/html
```
Once it finishes, open:
```
open _build/html/index.html
```

You can also suggest improvements to examples, tutorials, and API references.

---

## 🙌 Thanks!

uproot thrives on its community. Whether you're fixing a typo, contributing a feature, or suggesting a design&mdash;you're making a difference!
