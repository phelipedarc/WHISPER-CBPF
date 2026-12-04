# GPU and CPU

WHISPER's physical models are written in JAX, so the *same* model runs on a laptop CPU or on
GPUs; a GPU makes it faster. The models come from [redback](https://github.com/nikhil-sarin/redback)
([Sarin et al. 2024](https://arxiv.org/abs/2308.12806)) and MOSFiT (Guillochon et al. 2018); the
original redback models are also usable, on the CPU samplers ({doc}`models`).

## 1. What runs where

| Sampler or tool | Device |
|---|---|
| `mcmc` (emcee), `nested` (dynesty), `abc`, `abc_smc`; redback's own models | CPU |
| `emcee_jax`, `nuts_gpu`, `pymc_jax_gpu_*`, `abc_gpu`, `abc_smc_gpu`, `snpe_gpu` | GPU |
| `wp.fit_batch` (many light curves in one call) | GPU |
| `wp.run_jobs` (one fit per process, over cards and cores) | GPU and CPU |

Without a GPU the GPU samplers run on the CPU through JAX ({doc}`samplers`). On AT 2018dyb with
`tde_analytical`, `emcee_jax` run to convergence takes about 60 s on one RTX A6000.

## 2. GPU setup

Linux, an NVIDIA GPU (compute capability 5.2+) and driver 525+; the `[gpu]` extra brings CUDA:

```bash
pip install "whisper-cbpf[gpu] @ git+https://github.com/phelipedarc/WHISPER-CBPF.git"
export CUDA_VISIBLE_DEVICES=0    # one idle card (nvidia-smi)
source "$(whisper-cbpf-env)"     # card, memory fraction, CUDA library path
```

In Python, switch on float64 *before anything else* and confirm the card. For bit-identical GPU
runs also set `XLA_FLAGS=--xla_gpu_deterministic_ops=true` ({doc}`GPU_SETUP`).

```python
import jax
jax.config.update("jax_enable_x64", True)   # the TDE and supernova models need float64
import whisper_cbpf as wp

print(wp.check_gpu())                       # strict=True raises if JAX has no GPU
```

```text
(True, 'JAX sees 1 GPU device(s): [CudaDevice(id=0)]')
```

## 3. Many light curves on one GPU

`wp.fit_batch` compiles the model once and runs one emcee ensemble per light curve side by side,
each with its own prior. One model serves both TDEs: `redshift` is a parameter that each
object's prior fixes with `wp.Fixed`:

```bash
curl -O "https://raw.githubusercontent.com/phelipedarc/WHISPER-CBPF/main/\
docs/tutorials/data/{2018dyb,2020opy,2021lo}.ecsv"
```
```python
names = ["2018dyb", "2020opy"]
full = [wp.load_lightcurve(f"{n}.ecsv") for n in names]
lcs = [lc.where(upper_limit=False) for lc in full]          # detections
windows = [wp.default_t_exp_prior(lc) for lc in full]
bands = sorted({b for lc in lcs for b in lc.bands})

t_exp_all = wp.Uniform(min(w.low for w in windows), max(w.high for w in windows))
m = wp.tde_analytical_model(bands, free=["t_exp", "redshift"],
                            redshift_prior=wp.Uniform(1e-3, 1.0),
                            prior=wp.Prior({"t_exp": t_exp_all}))
priors = []                                     # one prior per object
for lc, w in zip(lcs, windows):
    p = dict(m.default_prior.distributions)
    p["temperature_floor"] = wp.LogUniform(1e3, 1e5)
    p["sigma"] = wp.LogUniform(1e-3, 2.0)       # gaussian_scatter's scatter term
    p["t_exp"] = w
    p["redshift"] = wp.Fixed(float(lc.redshift))
    priors.append(wp.Prior(p))

fits = wp.fit_batch(lcs, m, prior=priors, nsteps=20000, burnin=5000, thin=10, seed=0,
                    likelihood="gaussian_scatter", space="magnitude")
for n, r in zip(names, fits):
    print(n, r.samples["t_exp"].median().round(1), r.samples["sigma"].median().round(2))
```

```text
2018dyb 58290.8 0.09
2020opy 59005.9 0.26
```

Each element is a full result: `r.diagnostics()`, `wp.plot_ppc(r, lc, model=m)` and
`wp.plot_corner` work as after `wp.fit` ({doc}`plotting`).

## 4. Faster MOSFiT TDE models

`wp.tde_mosfit_model` and `wp.tde_fallback_model` (MOSFiT's TDE, Guillochon et al. 2018) spend
most of their time in the viscous delay. `viscous_delay_32bit=True` computes that step in float32
and the rest in float64: a 3000-step `fit_batch` on AT 2018dyb takes 19 s instead of 39 s on an
RTX A6000, with fluxes equal to 2e-5 (relative). Use it like any model:
`wp.tde_mosfit_model(lc.bands, z, dl, viscous_delay_32bit=True)`.

## 5. Several GPUs and CPU cores

`wp.run_jobs` runs each fit in its own process: one GPU job per idle card, CPU jobs (e.g.
`nested`) on the cores beside them; `cache_dir` lets a run resume. In a script, `batch.py`:

```python
import jax
jax.config.update("jax_enable_x64", True)
import whisper_cbpf as wp

def tde_job(name):
    lc = wp.load_lightcurve(f"{name}.ecsv")
    det, z = lc.where(upper_limit=False), float(lc.redshift)
    m = wp.tde_analytical_model(
        lc.bands, z, wp.luminosity_distance_cm(z), free=["t_exp"],
        t_exp_days=float(det.time.min()),
        prior=wp.Prior({"t_exp": wp.default_t_exp_prior(lc),
                        "temperature_floor": wp.LogUniform(1e3, 1e5)}),
    )
    sigma = wp.LogUniform(1e-3, 2.0)
    prior = wp.Prior({**m.default_prior.distributions, "sigma": sigma})
    kw = dict(prior=prior, seed=0, until_converged=True,
              likelihood="gaussian_scatter", space="magnitude")
    return wp.Job(det, m, "emcee_jax", name=name, kwargs=kw)

if __name__ == "__main__":
    jobs = [tde_job(n) for n in ["2018dyb", "2020opy", "2021lo"]]
    report = wp.run_jobs(jobs, gpus="auto", cache_dir="runs")
    print(report.table()[["status", "device", "wall_s"]])
```

`python batch.py` logs each job and prints one row per fit (one free card here, so in turn):

```text
        status device   wall_s
name
2018dyb     ok  gpu 3   96.106
2020opy     ok  gpu 3  117.315
2021lo      ok  gpu 3  732.659
```

Next: {doc}`plotting`, or the full TDE walkthrough in {doc}`tutorials/tde_otter`.
