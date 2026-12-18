# GPUMA

<div align="center">
  <img src="logo.png"/>
</div>

---

GPUMA is a minimalist Python toolkit for facile and rapid high-throughput molecular geometry optimization
based on machine-learning interatomic potentials (MLIPs).

Four model backends are supported out of the box:

- **Fairchem UMA** ([UMA/OMol25](https://arxiv.org/abs/2505.08762)) — the default backend.
- **ORB-v3** ([orbital-materials/orb-models](https://github.com/orbital-materials/orb-models)) — included in core dependencies.
- **SevenNet** ([SevenNet](https://github.com/MDIL-SNU/SevenNet)) — included in core dependencies, with support for multi-modal checkpoints such as `7net-omni`.
- **AIMNet2** ([isayevlab/aimnetcentral](https://github.com/isayevlab/aimnetcentral)) — included in core dependencies: `aimnet2`, the open-shell `aimnet2-nse` and `aimnet2-2025`.

Fairchem UMA, ORB-v3 and SevenNet support optional DFT-D3(BJ) dispersion correction. It is
off by default and rejected for the default `uma-s-1p2p1-ft-d4rev` and the AIMNet2 models,
which already include dispersion.

GPUMA is especially designed for batch optimizations of many structures (conformer ensembles, datasets) on GPU,
ensuring efficient parallelization and maximum GPU utilization by leveraging the [torch-sim library](https://arxiv.org/abs/2508.06628).
It wraps model backends and torch-sim functionality to provide both a simple command-line
interface (CLI) and a small but expressive Python API for single- and multi-structure optimizations.

If conformer sampling is desired, GPUMA can generate conformer ensembles on the fly from SMILES strings.
The SMILES → 3D embedding runs on the GPU via [nvMolKit](https://nvidia-bionemo.github.io/nvMolKit/)
when a CUDA device is configured, and on the CPU via the
[morfeus library](https://digital-chemistry-laboratory.github.io/morfeus/) otherwise; the backend is
selected from `technical.device`. Alternative input formats
are described in the CLI section below.

Feedback and improvements are always welcome!

## Installation

> **Required for UMA models:**</br>
> The UMA weights are gated on Hugging Face. Request access on the [facebook/UMA](https://huggingface.co/facebook/UMA) model page, then log in once with `hf auth login`, or provide the token via the `HF_TOKEN` environment variable or the config (`huggingface_token` or `huggingface_token_file`). ORB-v3, SevenNet and AIMNet2 need no token.

### Option 1: Install from PyPI (recommended)

This installs `gpuma` together with all dependencies (including the
Fairchem UMA, ORB-v3, SevenNet and AIMNet2 backends, plus the nvMolKit GPU
conformer-embedding backend).
Every dependency is pinned to the exact tested version, so install gpuma into
a fresh environment.
At the moment, installation and tests have only been
validated under Python 3.12; using other Python versions is currently
considered experimental.

> **GPU support:** By default, `pip install` may pull a CPU-only build of
> PyTorch (especially on Windows). To enable GPU acceleration, install
> PyTorch with CUDA **before** installing GPUMA. Visit
> [pytorch.org/get-started](https://pytorch.org/get-started/locally/) to
> get the install command for your platform and CUDA version. Keep
> `torch==2.13.0`, which gpuma pins, and only change the `cuXXX` index, e.g.:
> ```bash
> pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu129
> ```
> The `cu129` build runs on drivers from 525 on; the default PyPI build needs driver 580 or newer.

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

### ORB-v3 support

ORB-v3 models are included in the standard installation. To use them,
set `"model_type": "orb"` and `"model_name": "orb_v3_direct_omol"` in the
`model` section of your configuration file (see [Configuration](config.md)
and `examples/config_orb.json`).

### SevenNet support

SevenNet models are included in the standard installation. To use them,
set `"model_type": "sevennet"` (alias `"7net"`) and a `"model_name"` such as
`"7net-omni"` in the `model` section of your configuration file. Multi-modal
checkpoints (e.g. `7net-omni`, `7net-mf-ompa`) additionally require a
`"model_modal"` fidelity such as `"omol25_high"` (see [Configuration](config.md)
and `examples/config_sevennet.json`).

### AIMNet2 support

AIMNet2 models are included in the standard installation. Set
`"model_type": "aimnet"` (alias `"aimnet2"`) and a `"model_name"` of
`"aimnet2"`, `"aimnet2-nse"` or `"aimnet2-2025"` (see [Configuration](config.md)
and `examples/config_aimnet.json`). They cover 14 elements (H, B, C, N, O, F,
Si, P, S, Cl, As, Se, Br, I); only `aimnet2-nse` handles open-shell structures.


### Option 2: Install from source

```bash
# clone the repository
git clone https://github.com/niklashoelter/gpuma.git
cd gpuma

# install PyTorch 2.13.0 with CUDA support (keep the version, pick the cuXXX index for your driver)
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu129

# install using (uv) pip
uv pip install .
# or, without uv:
pip install .
```
## Documentation

Full documentation is available at [https://niklashoelter.github.io/gpuma/](https://niklashoelter.github.io/gpuma/).

Please refer to the documentation for detailed configuration options and advanced usage. Using a configuration file is highly recommended for reproducibility and ease of use.

Also check the examples folder in the repository for sample config files and usage examples.

## CLI Usage

The CLI is provided via the command `gpuma`. For best results, create a
config file (JSON or YAML) and reference it in all CLI calls.

Refer to the documentation for details on configuration options and CLI usage.

## Python API

A minimalistic and high-level Python API is provided for easy integration into custom scripts and workflows.

Please refer to the documentation for detailed usage examples and API reference.

## Known limitations

When a run is started from SMILES, an RDKit/MMFF force field (via nvMolKit on GPU or the morfeus library on CPU) is used to generate an initial structure. Spin is not taken into account during this step, so the initial estimated geometries can be incorrect. When the MLIP models are applied subsequently, the structure can sometimes be optimized to a maximum rather than a minimum because the model is not provided with Hessian matrices. This behavior only affects runs originating from SMILES; it does not occur with better starting geometries (e.g., when starting from XYZ files).

## Troubleshooting
- Version conflicts: gpuma pins every dependency exactly; install it into a fresh environment.
- Fairchem/UMA: the first run downloads the model, which needs network access and a
  Hugging Face token with access to [facebook/UMA](https://huggingface.co/facebook/UMA).
  `gpuma doctor` checks that a token is set, not that Hugging Face accepts it; a 401 or
  403 error on download means the token is invalid or lacks access (`hf auth whoami`).
- ORB-v3: set `"model_type": "orb"` in the `model` section of your config.
- SevenNet: set `"model_type": "sevennet"` in the `model` section of your
  config; multi-modal checkpoints also need a `"model_modal"` fidelity.
- AIMNet2: set `"model_type": "aimnet"`. Structures with other elements, an
  open-shell structure on a closed-shell model, or an H–H distance below 0.8 Å
  (for `aimnet2` and `aimnet2-2025`) are rejected before the model loads.
- BFGS: `"batch_optimizer": "bfgs"` keeps a dense Hessian per structure and can
  run out of GPU memory on large batch jobs with any backend; prefer `lbfgs` or `fire`.
- D3 dispersion correction: off by default. Enable it with
  `"d3_correction": true` for models trained without dispersion. It is
  rejected for `uma-s-1p2p1-ft-d4rev` and the AIMNet2 models and logs a warning for the other UMA
  models, ORB `*_omol` models and SevenNet `omol25_*` modals (see
  [Configuration](config.md)).

## License
MIT License (see LICENSE)
