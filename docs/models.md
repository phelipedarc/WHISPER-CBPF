# Models

A **model** is a function `predict(params, times, bands)` that returns flux density in Jy, with
its parameter names and a default prior. This page binds a physical model to a light curve, sets
its priors, predicts with it and adds your own model. Every model WHISPER has, with its parameters
and references, is in the {doc}`model_catalogue`.

WHISPER's physical models come from [redback](https://github.com/nikhil-sarin/redback) (Sarin et
al. 2024, MNRAS 531, 1203, [arXiv:2308.12806](https://arxiv.org/abs/2308.12806)): many are
reimplemented in JAX (fast, GPU), and any redback model also runs as it is, on the CPU
({doc}`model_catalogue`). `tde_mosfit` and `tde_fallback` follow MOSFiT (Guillochon et al. 2018).

## 1. Bind a physical model to a light curve

A physical model needs the bands (for the band integral), the redshift and the luminosity
distance. `free=["t_exp"]` fits the explosion (or disruption) time, with a prior from the data;
`free=["redshift"]` with `redshift_prior=` fits the redshift too. AT 2018dyb, a TDE from OTTER:

```python
import jax
jax.config.update("jax_enable_x64", True)    # physical models need float64
import numpy as np
import whisper_cbpf as wp

lc = wp.load_lightcurve("2018dyb.ecsv")
z = lc.redshift
dl = float(wp.luminosity_distance_cm(z))
t_first = float(lc.where(upper_limit=False).time.min())
t_prior = wp.Prior({"t_exp": wp.default_t_exp_prior(lc)})

m = wp.tde_analytical_model(lc.bands, z, dl, free=["t_exp"],
                            t_exp_days=t_first, prior=t_prior)
print(m.parameters)
```

```text
['l0', 't_0_turn', 'mej', 'vej', 'kappa', 'kappa_gamma', 'temperature_floor', 't_exp']
```

Every factory of the catalogue (`wp.supernova_model("arnett", ...)`, `wp.kilonova_two_model`,
`wp.tde_mosfit_model`, ...) takes the same arguments. `wp.fit(lc, m)` and `wp.compare(lc, [m, ...])`
take the model object; `wp.compare` also binds families by name (`"tde_analytical"`, `"arnett"`).

## 2. Predict a light curve

`m.predict` evaluates the model at any MJD, in any of its bands (these values are the posterior
medians of the {doc}`tutorials/tde_otter` fit):

```python
params = {"l0": 5.45e54, "t_0_turn": 33.0, "mej": 0.68, "vej": 2530.0,
          "kappa": 0.36, "kappa_gamma": 0.093, "temperature_floor": 1.4e4,
          "t_exp": 58290.8}
mjd = np.array([58300.0, 58320.0, 58340.0, 58400.0, 58500.0])
flux = m.predict(params, mjd, ["sdssg"] * len(mjd))
print((-2.5 * np.log10(flux / 3631)).round(2))
```

```text
[17.46 15.14 14.56 15.87 17.42]
```

```{figure} /_static/figures/models_tde_predict.png
`m.predict` on a fine time grid, over AT 2018dyb's g-band data (1σ error bars smaller than the
symbols).
```

## 3. Priors: change, fix, pin

`m.default_prior` holds redback's prior for each physical parameter. Pass only what you want to
change: a distribution (`Uniform`, `LogUniform`, `Normal`, `TruncatedNormal`) replaces it,
`wp.Fixed(value)` keeps the parameter but holds it at that value, and `pin=` removes it from the
model altogether:

```python
prior = wp.Prior({"t_exp": wp.default_t_exp_prior(lc),
                  "bhmass": wp.LogUniform(1e5, 1e8),
                  "efficiency": wp.Fixed(0.1)})
mosfit = wp.tde_mosfit_model(lc.bands, z, dl, free=["t_exp"], t_exp_days=t_first,
                             prior=prior, pin={"b": 1.0})
print(mosfit.parameters)
print(mosfit.default_prior.distributions["efficiency"])
```

```text
['bhmass', 'starmass', 'efficiency', 'Tviscous', 'Rph0', 'lphoto', 't_exp']
Fixed(0.1)
```

A fit takes `prior=` as well; without it the model's `default_prior` is used.

## 4. Your own model

Write `predict` in NumPy and register it with its parameters and prior. To run it on the GPU
samplers too (`emcee_jax`, `nuts_gpu`, `abc_gpu`), add `predict_jax(theta, times, band_idx)`: the
same function in `jax.numpy`, with the parameters as an array in the order of `parameters`. Here
is a stretched exponential, $f(t) = A \exp[-(t/\tau)^\beta]$:

```python
import jax.numpy as jnp

def stretched_exp(params, times, bands=None):
    t = np.clip(np.asarray(times, dtype=float), 0.0, None)
    return params["amplitude"] * np.exp(-(t / params["tau"]) ** params["beta"])

def stretched_exp_jax(theta, times, band_idx=None):
    amplitude, tau, beta = theta
    t = jnp.clip(times, 0.0, None)
    return amplitude * jnp.exp(-(t / tau) ** beta)

prior = wp.Prior({"amplitude": wp.LogUniform(1e-5, 1e-2),
                  "tau": wp.Uniform(0.5, 10.0),
                  "beta": wp.Uniform(0.3, 2.5)})
wp.register_model("stretched_exp", stretched_exp, ["amplitude", "tau", "beta"],
                  prior=prior, predict_jax=stretched_exp_jax, overwrite=True)
```

It now fits by name with every sampler, and `res.diagnostics()` reports every convergence check
({doc}`inference`). The g band of the kilonova AT2017gfo, first ten days, with `emcee_jax`
(on the GPU when JAX sees one):

```python
import pandas as pd

kn = wp.load_lightcurve("at2017gfo.csv", redshift=0.0098, bands=["g"],
                        magnitude_unit="mag")
kn = kn.set_explosion_date(57982.529).select_time_window(0.0, 10.0)
res = wp.fit(kn, "stretched_exp", sampler="emcee_jax", until_converged=True, seed=0)
print("converged:", res.info["convergence_verdict"]["passed"])
print(pd.DataFrame(res.summary).T[["median", "ci16", "ci84"]].map("{:.3g}".format))
```

```text
converged: True
             median      ci16      ci84
amplitude  0.000874  0.000844  0.000907
tau           0.674      0.65     0.698
beta           0.84     0.827     0.853
```

A model you only pass as an object needs no registration: `wp.Model(name=..., predict=...,
parameters=..., default_prior=..., predict_jax=...)`. For parallel CPU workers (`n_jobs > 1`)
define `predict` in a `.py` file, not a notebook.

**Next:** make synthetic data in {doc}`simulation`, or fit a model in {doc}`inference`.
