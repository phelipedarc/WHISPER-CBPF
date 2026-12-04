# Installation

Install WHISPER on a CPU or an NVIDIA GPU and verify the setup. About five minutes.

## 1. What you need

- **Python 3.10 to 3.14** (Linux, macOS or Windows) and **git**, to install from GitHub.
- For the GPU: **Linux**, an NVIDIA card of compute capability 5.2 or newer and an NVIDIA
  driver **>= 525** (CUDA 12). Only the driver is needed, not the CUDA toolkit.

A CPU runs every model and sampler. A GPU speeds up the physical models (supernovae,
TDEs, kilonovae) and fits of many objects.

## 2. Make a clean environment

```bash
python -m venv whisper-env
source whisper-env/bin/activate
```

(On Windows: `whisper-env\Scripts\activate`. A conda environment works too.)

## 3. Install

`````{tab-set}
````{tab-item} CPU
```bash
pip install "git+https://github.com/phelipedarc/WHISPER-CBPF.git"
pip install jax
```

The first line (about 30 s) gives the CPU samplers, the plots and the empirical models.
`jax` adds the physical supernova, kilonova and TDE models.
````

````{tab-item} NVIDIA GPU (Linux)
```bash
pip install "whisper-cbpf[gpu] @ git+https://github.com/phelipedarc/WHISPER-CBPF.git"
```

This installs JAX for CUDA 12 and the GPU samplers: about 2-3 minutes and several GB of
`nvidia-*` packages. Plain `jax` is the CPU build, so do not add it here.
````
`````

Once WHISPER-CBPF is released on PyPI, `pip install whisper-cbpf` (with the same extras,
e.g. `pip install "whisper-cbpf[gpu,models]"`) replaces the GitHub form.

## 4. Optional extras

Add extras comma-separated inside the brackets:

| Extra | Adds |
|---|---|
| `[gpu]` | JAX on CUDA 12, every JAX model, the GPU samplers |
| `[models]` | the original redback models and priors, sncosmo (Bessell and other filters) |
| `[sbi]` | neural posterior estimation (`snpe`, `npe`; pulls torch) |
| `[analysis]` | arviz and astroquery, for a CPU-only install |
| `[ode]` | diffrax, for `general_magnetar_driven` |

Extras combine. For example, JAX TDE models on the GPU plus OTTER's Bessell bands:

```bash
pip install \
    "whisper-cbpf[gpu,models] @ git+https://github.com/phelipedarc/WHISPER-CBPF.git"
```

## 5. GPU sessions

Before starting Python, source the environment script. It picks the card (GPU 0 unless you
set `CUDA_VISIBLE_DEVICES`), the memory fraction and the library path:

```bash
source "$(whisper-cbpf-env)"
python your_fit.py
```

`wp.check_gpu()` (below) confirms which device JAX is using.

## 6. Check your install

The physical models run in float64: switch it on first, before any array exists.

```python
import jax
jax.config.update("jax_enable_x64", True)
import whisper_cbpf as wp

print("whisper", wp.__version__)
print("devices:", jax.devices())
print("float64:", wp.x64_enabled())
ok, message = wp.check_gpu()
print("gpu:", ok)
```

On a CPU:

```text
whisper 0.3.0
devices: [CpuDevice(id=0)]
float64: True
gpu: False
```

On a GPU, `devices` lists `CudaDevice(id=0)` and `gpu` is `True`; `print(message)` names
the GPU devices JAX sees.

**Next:** your first fit in {doc}`quickstart`.
