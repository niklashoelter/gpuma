# Installation

## Option 1: Install from PyPI (recommended)

```bash
pip install gpuma
```

This installs `gpuma` together with its core dependencies. At the moment, installation and tests have only been
validated under Python 3.12; using other Python versions is currently
considered experimental.

### GPU support

By default, `pip install` may pull a **CPU-only** build of PyTorch
(especially on Windows). To enable GPU acceleration, install PyTorch with
CUDA **before** installing GPUMA.

Visit [pytorch.org/get-started](https://pytorch.org/get-started/locally/)
to get the install command matching your platform and CUDA version. Keep
`torch==2.13.0`, which gpuma pins, and only change the `cuXXX` index, e.g.:

```bash
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu129
```

The `cu129` build runs on NVIDIA drivers from 525 on. The default PyPI build of
torch 2.13 targets CUDA 13 and needs driver 580 or newer.

Then install GPUMA. pip keeps the installed torch 2.13.0; any other torch
version is replaced by the default PyPI build:

```bash
pip install gpuma
```

This pulls in all model backends (Fairchem UMA, ORB-v3, SevenNet and AIMNet2) as
core dependencies — there is no separate optional extra to install.

### Pinned dependencies

Every dependency in `pyproject.toml` is pinned to the exact version gpuma is
tested with (`==`, no ranges), including torch, fairchem-core, torch-sim, the
`dev` extra and the build backend. Installing gpuma into an environment that
already holds other versions of these packages replaces them, so use a fresh
environment.

### GPU conformer embedding

SMILES → 3D conversion can run on the GPU via
[nvMolKit](https://nvidia-bionemo.github.io/nvMolKit/), which is a core
dependency and installs automatically from PyPI (it pins `rdkit==2026.9.2`
to match the RDKit build it is linked against, so no extra package index is
needed). The backend is selected by `technical.device`: a CUDA device uses
nvMolKit, otherwise the CPU (morfeus) backend is used. The GPU path needs an
NVIDIA GPU (compute capability 7.0+); on CPU-only machines the package still
installs and the CPU backend is used.

### Environment setup examples

- **Using a `uv` virtual environment**
  ```bash
  # create and activate a fresh environment (Python 3.12)
  uv venv .venv --python 3.12
  source .venv/bin/activate  # Windows: .venv\Scripts\activate

  # install PyTorch 2.13.0 with CUDA support (keep the version, pick the cuXXX index for your driver)
  uv pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu129

  # install gpuma from PyPI inside the environment
  uv pip install gpuma
  ```

- **Using a `conda` environment**
  ```bash
  # create and activate a fresh environment with Python 3.12
  conda create -n gpuma-py312 python=3.12
  conda activate gpuma-py312

  # install PyTorch 2.13.0 with CUDA support (keep the version, pick the cuXXX index for your driver)
  pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu129

  # install gpuma from PyPI inside the environment
  pip install gpuma
  ```

> ⚠️ **Required for UMA models:**</br>
> The UMA weights are gated on Hugging Face. Request access on the [facebook/UMA](https://huggingface.co/facebook/UMA) model page, then log in once with `hf auth login`, or provide the token via the `HF_TOKEN` environment variable or the config (`huggingface_token` or `huggingface_token_file`). ORB-v3, SevenNet and AIMNet2 need no token.

## Option 2: Install from source

```bash
# clone the repository
git clone https://github.com/niklashoelter/gpuma.git
cd gpuma

# create and activate a fresh environment (Python 3.12)
uv venv .venv --python 3.12
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# install PyTorch 2.13.0 with CUDA support (keep the version, pick the cuXXX index for your driver)
uv pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu129

# install gpuma
uv pip install .

# or, for development: editable, with the pinned test, lint and docs tools
uv pip install -e ".[dev]"
```

Without uv, create the environment with `python3.12 -m venv .venv` and use `pip`
in place of `uv pip`.

## Check the installation

```bash
gpuma doctor
```

`gpuma doctor` checks the GPU, the model packages, nvMolKit and, for UMA models,
the Hugging Face token. See [Environment checks](cli.md#environment-checks) for the full list.

## Running the tests

With the `dev` extra installed, from the repository root:

```bash
python -m pytest
```

The tests load real models, so the first run downloads them. GPU tests skip
without CUDA, and a few need two GPUs. The Fairchem (UMA) tests skip unless
`HF_TOKEN` is set to a token with access to
[facebook/UMA](https://huggingface.co/facebook/UMA):

```bash
HF_TOKEN=hf_... python -m pytest
```

Run a subset with `python -m pytest tests/test_cli.py` or `-k <pattern>`. The
docs build with `mkdocs build --strict`.
