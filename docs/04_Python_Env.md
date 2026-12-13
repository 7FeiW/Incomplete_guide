# Python Environments and Packaging

Use this section to choose a Python environment, record dependencies, and
install your project during development. It compares `pip` and `conda`, covers
environment and packaging files, and explains considerations for cross-platform
and high-performance computing (HPC) workflows.

## What Is a Python Environment?

A Python environment is an isolated runtime containing a specific Python
interpreter, installed libraries, and environment-specific settings, such as
`PATH` and environment variables. It determines which Python executable and
package versions your code uses.

Using an isolated environment prevents package-version conflicts between projects, which makes development, testing, and deployment safer and more reproducible.

Common environment types:

- `venv` (built-in): lightweight tool included with Python 3. Create an environment with `python -m venv .venv`.
- `virtualenv` (third-party): older tool that supports more Python versions and extra features.
- `conda` environments: provided by Anaconda or Miniconda; manage both environments and prebuilt binary packages.

---

## `pip` and `conda`

`pip` and `conda` are two commonly used Python package managers. `pip` is the standard Python package installer and installs packages from PyPI and other sources. `conda` is an environment and package manager (from Anaconda or Miniconda) that installs prebuilt binary packages and manages environments; it is commonly used in data-science stacks.

### Choosing Between `pip` and `conda`

- Use `pip` (with `venv` or `virtualenv`) for most Python projects when your PyPI dependencies install cleanly. Not all packages are available as PyPI wheels; some, such as `rdkit`, are commonly installed with `conda`.
- Use `conda` when you need reliable binary packages (such as `numpy`, `pandas`, or other compiled C extensions), or when your stack depends heavily on native libraries.
- You can mix `pip` and `conda`, but do so carefully (see [Mixing `conda` and `pip`](#mixing-conda-and-pip) below).

---

## `venv` and `virtualenv`

### `venv` (Built Into Python)

- Available in Python 3.3+ as `python -m venv`.
- Good default for new projects.

Create and activate an environment on macOS or Linux (`bash` or `zsh`):

```bash
python -m venv .venv
source .venv/bin/activate
# deactivate when done
deactivate
```

Create and activate an environment on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### `virtualenv` (Third-Party)

- Older, more feature-complete tool that supports more Python versions and additional options.
- Install with `pip install virtualenv` and create an environment with `virtualenv .venv`.

Use `virtualenv` mainly for legacy projects or when you need features not offered by `venv`. For modern projects, `venv` is typically sufficient.

---

## Using `pip` and `requirements.txt`

A `requirements.txt` file lists packages for `pip` to install. Common formats include:

- `package==1.2.3` (exact pinned version)
- `package>=1.2` (minimum version)
- Git installs: `git+https://github.com/owner/repo.git@branch#egg=package`

Install from `requirements.txt`:

```bash
pip install -r requirements.txt
```

Create a pinned list for deployment:

```bash
pip freeze > requirements.txt
```

Keep development and test tools in a separate file such as `requirements-dev.txt`:

```bash
pip install -r requirements-dev.txt
```

For larger projects, use `pip-tools` (`pip-compile`) or Poetry to separate human-edited dependency lists from pinned deployment lists.

To constrain package versions without installing every package listed in the file, pass a constraints file with `-c constraints.txt`.

### Editable Installs During Development

```bash
pip install -e .
# or with extras
pip install -e '.[dev]'
```

An editable install requires packaging metadata (in `pyproject.toml`, `setup.cfg`, or `setup.py`) and lets you edit source files without reinstalling the package.

---

## `pyproject.toml` vs `requirements.txt`

Choose dependency files according to the project's packaging and deployment
needs:

- Prefer `pyproject.toml` for new projects. It is the modern standard (PEP 518 and PEP 621), keeps project metadata and dependencies together, and works with tools such as `uv`, Poetry, PDM, and Hatch.
- Keep `requirements.txt` for legacy workflows, simple Docker base installs, or deployment systems that expect a flat list.
- Use a lock file from your chosen tool (`uv.lock`, `poetry.lock`, `pdm.lock`) for reproducible builds; export to `requirements.txt` only when needed for deployment images.

Minimal `pyproject.toml` (setuptools backend):

```toml
[project]
name = "myapp"
version = "0.1.0"
description = "Example app"
requires-python = ">=3.10"
dependencies = [
	"requests>=2.32",
	"pydantic>=2.8",
]

[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"
```

Common workflows:

- Install from `pyproject.toml` with plain `pip` (no lock file):

```bash
python -m pip install .
```

- Add dependencies and sync with `uv` (creates `uv.lock`):

```bash
uv add requests
uv sync
```

- Export to `requirements.txt` for environments that only consume `pip` requirement files:

```bash
uv export --format requirements-txt > requirements.txt
# or with Poetry: poetry export -f requirements.txt --output requirements.txt --without-hashes
```

- Editable install with extras (works for both setups):

```bash
pip install -e '.[dev]'
```

As a rule of thumb, declare dependencies in `pyproject.toml`, lock them with a
tool-specific lock file, and generate `requirements.txt` only when an external
system requires it.

### Why Use `pyproject.toml` for Reusable Projects

- Declares package metadata: name, version, Python requirement, dependencies, optional extras, and entry points. Other projects can then install and depend on your project by name.
- Standard build isolation and backends (PEP 517 and PEP 518) enable reproducible builds and `pip install .` without ad-hoc setup scripts.
- Easier reuse: once published (or referenced by version control), other projects can depend on a versioned release instead of copying code or relying on a raw `requirements.txt`.
- Supports optional dependency groups (extras) and tool-managed lock files, which `requirements.txt` alone does not model.

After publishing this project as `myapp`, another project can declare it as a
dependency in `pyproject.toml`:

```toml
[project]
name = "otherapp"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
	"myapp>=0.1.0",
]
```

During development, you can instead reference the project through Git:

```toml
[project]
name = "otherapp"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
	"myapp @ git+https://github.com/yourorg/myapp.git@v0.1.0",
]
```

Build and install this project as a wheel for reuse:

```bash
python -m pip install build
python -m build
pip install dist/myapp-0.1.0-py3-none-any.whl
```

Why reuse is harder with only `requirements.txt`:

- Without package metadata (name, version, extras, entry points), consumers cannot declare a dependency on your project; they only get a list of third-party packages.
- Without a standardized build, consumers typically copy source files, rely on editable installs, or pin a Git URL without versioned releases, which complicates upgrades and reproducibility.

---

## Using `conda` and `environment.yml`

Create and activate an environment with a specific Python version:

```bash
conda create -n myenv python=3.10 -y
conda activate myenv
```

Install packages with `conda` (preferred for binary and C dependencies):

```bash
conda install numpy pandas -y
```

Export and restore an environment:

```bash
conda env export > environment.yml
conda env create -f environment.yml
```

### Editable Installs in Conda Environments

Because `conda develop` is no longer available, use `pip` inside your conda environment:

```bash
pip install -e .
# or with extras
pip install -e '.[dev]'
```

Notes:

- Prefer `conda install` for packages that require compiled binaries (such as NumPy or SciPy) to avoid local builds.
- Use the `conda-forge` channel for many community packages: `conda install -c conda-forge <pkg>`, replacing `<pkg>` with the package name.

### Mixing `conda` and `pip`

- If you must use `pip` inside a conda environment, install conda packages first, then run `pip install` for the remaining packages.
- An exported `environment.yml` may include `pip`-installed packages under a `pip:` section.

---

## `uv`

See the [official `uv` documentation](https://docs.astral.sh/uv/).

---

## Cross-Platform Issues (`pip` and `conda`)

Watch for these differences when supporting Windows, macOS, and Linux:

- Binary wheels: many packages publish prebuilt wheels for common platforms (Linux `x86_64`, macOS, Windows). On platforms without a wheel, `pip` builds from source, which can require compilers and system libraries.
- Path separators and executable scripts: installed scripts behave differently on Windows (no shebang) versus Unix (shebang lines). Define entry points in `pyproject.toml` or `setup.cfg` for cross-platform behavior.
- Activation commands: `source .venv/bin/activate` on Unix versus `.\.venv\Scripts\Activate.ps1` in Windows PowerShell.
- Permissions: Unix may require `chmod +x` for scripts, whereas Windows uses execution policies.
- Line endings: CRLF versus LF can cause scripts to fail. Configure `.gitattributes` or your editor to use LF for scripts.
- Conda availability: `conda` is not available on all platforms or in every CI or HPC environment; prefer `venv` and `pip` when `conda` is unavailable.
- Locale and encoding: differences across platforms can surface in tests; set `PYTHONUTF8=1` or normalize I/O in your code.

---

## Working on HPC Systems

HPC environments often have site-specific setups, including module systems,
restricted network access, and shared filesystems:

- Check your cluster's documentation before creating environments. Many clusters use Environment Modules (`module load python`) or Lmod.
- You may not be able to install system-wide packages or run `conda` installers without approval.
- Use `--user` installs or create environments in your home directory if allowed:

```bash
pip install --user -r requirements.txt
```

- Consider using containers (Singularity or Apptainer) for reproducible environments on HPC systems where Docker is not available.
- If using `conda`, prefer Miniconda installed in your home directory and follow site rules.
- Some clusters provide prebuilt Python stacks; prefer those when they match your needs.

Consult your cluster's user guide before setting up an environment; site-specific instructions override general guidance.

---

## Troubleshooting Common Problems

- "No wheel available": try `conda install` (if available) or install system build tools (such as `build-essential` and compilers).
- Errors after mixing `pip` and `conda`: recreate the environment and install `conda` packages first, then `pip` packages.
- SSL or proxy certificate errors: configure the organization's approved certificate bundle with `--cert <certificate-bundle.pem>` or `PIP_CERT`, or use an approved HTTPS package mirror. Replace `<certificate-bundle.pem>` with the bundle's path. Avoid using `--trusted-host` as a routine fix, because it permits connections without valid HTTPS verification. See [pip's certificate guidance](https://pip.pypa.io/en/stable/topics/https-certificates/) and [the trusted-host option](https://pip.pypa.io/en/stable/cli/pip/#cmdoption-trusted-host). For offline installation, obtain the required packages through the site's documented process; changing certificate settings does not provide network access.
- `PATH` issues where scripts are not found: verify that the environment's `bin` (Unix) or `Scripts` (Windows) directory is on `PATH` after activation.

---

## Quick Command Reference

`venv` (macOS / Linux):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

`venv` (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`conda`:

```bash
conda create -n myenv python=3.10 -y
conda activate myenv
conda install -c conda-forge numpy pandas -y
conda env export > environment.yml
```

Install from Git (`pip`), replacing `<owner>` and `<repo>` with the repository owner and name:

```bash
pip install git+https://github.com/<owner>/<repo>.git
```

Freeze exact versions for deployment:

```bash
pip freeze > requirements.txt
```

---

## Further Resources

- [pip documentation](https://pip.pypa.io/)
- [virtualenv documentation](https://virtualenv.pypa.io/)
- [conda documentation](https://docs.conda.io/)
- [Poetry documentation](https://python-poetry.org/) (alternative packaging tool)
- [uv GitHub repository](https://github.com/astral-sh/uv)

## What to Ask an LLM Agent

Avoid: "Make my Python environment work."

Ask instead:

```text
Inspect the project's Python-version declaration, pyproject.toml, lock files,
requirements or environment files, documented setup commands, and the exact
error output I provide. Diagnose the likely compatibility or dependency issue,
distinguishing observed facts from hypotheses. Propose a minimal recovery plan
and the checks that would confirm it. Do not upgrade, install, remove, or lock
dependencies, or replace environment files, until I approve the proposed change.
```
