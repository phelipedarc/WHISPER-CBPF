# FAQ

Short how-to answers. The code blocks run in order, on a CPU, with the two files of the
{doc}`quickstart` (`at2017gfo.csv`, `2018dyb.ecsv`). Common set-up:

```python
import jax
jax.config.update("jax_enable_x64", True)   # physical models run in float64
import numpy as np
import whisper_cbpf as wp

lc = wp.load_lightcurve("at2017gfo.csv", redshift=0.0098)
lc = lc.select_bands(["g"]).set_explosion_date(57982.529)
lc = lc.select_time_window(0.0, 10.0)
flare_prior = wp.Prior({"amplitude": wp.LogUniform(1e-5, 1e-1),
                        "rise_time": wp.LogUniform(0.01, 5.0),
                        "decay_time": wp.LogUniform(0.1, 20.0)})
```

## How do I use my own model?

Write `predict(params, times, bands)` returning flux density in Jy, give it a prior and
register it. It then works by name in `wp.fit`, `wp.compare` and the plots:

```python
def power_law(params, times, bands):
    t = np.clip(np.asarray(times, dtype=float), 1e-3, None)
    return params["f1"] * t ** (-params["alpha"])

prior = wp.Prior({"f1": wp.LogUniform(1e-6, 1e-1), "alpha": wp.Uniform(0.1, 5.0)})
wp.register_model("power_law", power_law, ["f1", "alpha"], prior=prior, overwrite=True)
res = wp.fit(lc, "power_law", sampler="mcmc", space="magnitude", seed=0)
print(round(res.summary["alpha"]["median"], 2))
```

```text
1.73
```

A JAX version (`predict_jax=`) runs on the GPU samplers too; see {doc}`models`.

## How do I use a redback model, or its JAX version?

Many redback models are reimplemented in JAX inside WHISPER, and every redback model
with a `flux_density` output is available as is through `wp.redback_model` (`[models]`
extra). Both give a `Model` with the same parameters; pick the one that suits the run:

```python
tde = wp.load_lightcurve("2018dyb.ecsv")
z, dl = tde.redshift, wp.luminosity_distance_cm(tde.redshift)

m_jax = wp.supernova_model("arnett", tde.bands, z, dl)   # JAX: CPU or GPU, gradients
m_rb = wp.redback_model("arnett", redshift=z)            # original redback, CPU
print(m_jax.name, m_jax.parameters)
print(m_rb.name, m_rb.parameters)
```

```text
arnett_jax ['f_nickel', 'mej', 'vej', 'kappa', 'kappa_gamma', 'temperature_floor']
arnett_redback ['f_nickel', 'mej', 'vej', 'kappa', 'kappa_gamma', 'temperature_floor']
```

Pass either to `wp.fit` or `wp.compare`. The full list is in {doc}`model_catalogue`.

## How do I fit magnitudes or fluxes?

Load either; WHISPER converts with each band's zero point. `space=` sets where the
likelihood is evaluated: `"magnitude"`, `"flux"`, or `"auto"` (follows the data, and
uses flux with the censored likelihood when there are upper limits):

```python
for space in ["magnitude", "flux"]:
    r = wp.fit(lc, "flare", sampler="mcmc", prior=flare_prior, space=space, seed=0)
    print(space, round(r.summary["decay_time"]["median"], 3))
```

```text
magnitude 0.958
flux 0.952
```

## How do I fix the redshift, or fit it?

A known redshift (`redshift=` in the loader, or the ECSV header) is fixed. Leave it out
and give a `redshift_prior`; the physical model factories then fit it:

```python
lc_z = wp.LightCurve(time=tde.time, band=tde.band, flux=tde.flux, flux_err=tde.flux_err,
                     upper_limit=tde.upper_limit, name="2018dyb_zfree",
                     redshift_prior=wp.Uniform(0.005, 0.05))
m_z = wp.supernova_model("arnett", lc_z.bands, free=["redshift"],
                         redshift_prior=lc_z.redshift_prior)
print(lc_z.redshift_known, "redshift" in m_z.parameters)
```

```text
False True
```

`wp.compare` does this for named models automatically when `lc.redshift` is unknown.

## How do I add an intrinsic scatter term?

`likelihood="gaussian_scatter"` adds a free `sigma` (in the units of the fit space) in
quadrature to the errors. In `wp.compare`, give its prior once next to the model priors:

```python
cmp = wp.compare(lc, ["flare", "power_law"], sampler="mcmc", evidence_check=False,
                 likelihood="gaussian_scatter", space="magnitude",
                 prior={"flare": flare_prior, "sigma": wp.LogUniform(1e-3, 2.0)})
cols = ["model", "n_params", "bic", "weight", "converged"]
print(cmp.table[cols].round(2).to_string(index=False))
```

```text
    model  n_params   bic  weight converged
    flare         4 46.58     1.0      True
power_law         3 65.81     0.0      True
```

`sigma` counts in `n_params`, the `k` of BIC. `print(cmp.summary())` gives the full
ranking with grades; {doc}`comparison` covers the rest.

## How do I choose a sampler?

| goal | sampler |
|---|---|
| one light curve, posterior, CPU | `"mcmc"` (emcee) |
| evidence ln Z, CPU | `"nested"` (dynesty) |
| physical JAX models, GPU | `"emcee_jax"`, `"nuts_gpu"`, `"pymc_jax_gpu_vectorized"` |
| likelihood-free / amortised | `"abc"`, `"abc_smc"`, `"abc_gpu"`, `"snpe"`, `"npe"` |

All take the same `wp.fit(lc, model, sampler=...)` call; `wp.list_samplers()` lists
them. Details in {doc}`samplers`.

## How do I run on a GPU, or fit many objects?

Install `[gpu]`, run `source "$(whisper-cbpf-env)"` before Python, and pick a JAX
sampler (`sampler="emcee_jax"`); `wp.check_gpu()` confirms the device. For many objects:

- `wp.fit_batch(lcs, model, prior=[...])`: one compiled model, one ensemble per object.
- `wp.run_jobs([wp.Job(lc, model, sampler), ...])`: one process per fit over the free
  GPUs and CPU cores, resumable with `cache_dir=`.
- `wp.compare(..., parallel=True)`: the models of one comparison at the same time.

Worked examples in {doc}`gpu_cpu`.

## How do I cite WHISPER and the models?

See {doc}`citing`. Questions and requests: <https://github.com/phelipedarc/WHISPER-CBPF/issues>.
