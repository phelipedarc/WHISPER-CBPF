# Inference

One fit from file to posterior: the tidal disruption event AT 2018dyb (OTTER, z = 0.018) with
`tde_analytical`, WHISPER's JAX version of the model from
[redback](https://github.com/nikhil-sarin/redback) (Sarin et al. 2024,
[MNRAS 531, 1203](https://arxiv.org/abs/2308.12806)). Bessell bands need the `[models]` extra.

## 1. Data

```bash
curl -O https://raw.githubusercontent.com/phelipedarc/WHISPER-CBPF/main/\
docs/tutorials/data/2018dyb.ecsv
```

`wp.load_lightcurve` reads the ECSV file with its header (name, redshift, units). A fit in
magnitudes uses the detections; a fit in flux space can also use the upper limits.

```python
import jax
jax.config.update("jax_enable_x64", True)   # the TDE models need float64
import pandas as pd
import whisper_cbpf as wp

lc = wp.load_lightcurve("2018dyb.ecsv")
det = lc.where(upper_limit=False)
print(lc.name, lc.redshift, len(det), lc.bands)
```

```text
2018dyb 0.018 277 ['bessellb', 'bessellv', 'sdssg', 'sdssi', 'sdssr', 'sdssu']
```

## 2. Model and prior

The model is bound to the bands, the redshift (fixed) and the luminosity distance; the
explosion time `t_exp` is free over the window `wp.default_t_exp_prior` takes from the data.
`print(m.default_prior)` lists every parameter's prior. Override what you need (`Uniform`,
`LogUniform`, `Normal`, `TruncatedNormal`, `Fixed`) and keep the rest: here a wider
temperature floor, and the scatter `sigma` of the likelihood.

```python
z = float(lc.redshift)
d_L = float(wp.luminosity_distance_cm(z))
t_exp_prior = wp.Prior({"t_exp": wp.default_t_exp_prior(lc)})
m = wp.tde_analytical_model(lc.bands, z, d_L, name="tde_analytical",
                            free=["t_exp"], t_exp_days=float(det.time.min()),
                            prior=t_exp_prior)
prior = wp.Prior({**m.default_prior.distributions,
                  "temperature_floor": wp.LogUniform(1e3, 1e5),
                  "sigma": wp.LogUniform(1e-3, 2.0)})
```

## 3. Likelihood and fit

| `likelihood=` | What it does |
|---|---|
| `"gaussian"` | the error bars as given |
| `"gaussian_scatter"` | adds a fitted scatter `sigma` in quadrature (needs `sigma` in the prior) |
| `"upper_limits"` | censored Gaussian: detections and non-detections (flux space) |

```python
res = wp.fit(det, m, sampler="emcee_jax", prior=prior,
             likelihood="gaussian_scatter", space="magnitude",
             until_converged=True, seed=0)
```

`until_converged=True` runs until every convergence check passes: 59 s on one RTX A6000.

## 4. The posterior

```python
pd.set_option("display.float_format", "{:.6g}".format)
print(pd.DataFrame(res.summary).T[["median", "ci16", "ci84"]])
```

```text
                       median        ci16        ci84
l0                5.45246e+54 5.30312e+54 5.60863e+54
t_0_turn              33.0322     31.9196     34.2056
mej                  0.678893    0.185574     2.59644
vej                   2528.95     2455.81     2606.34
kappa                0.362859   0.0949103     1.32621
kappa_gamma         0.0927294   0.0241555    0.337648
temperature_floor     14026.8     13790.6     14268.9
t_exp                 58290.8     58290.4     58291.1
sigma               0.0894315   0.0856937   0.0935094
```

The explosion was at MJD 58290.8 ± 0.4, with an extra scatter of 0.09 mag.

## 5. Convergence diagnostics

Every MCMC fit is checked automatically (R-hat, bulk and tail ESS, autocorrelation time,
stuck walkers, prior-edge pile-up). `res.diagnostics()` gives the full report:

```python
rep = res.diagnostics()
print("passed:", rep.passed)
for row in rep.rows:
    print(f"{row.check:<46} {row.value:>9.4g}  {'pass' if row.passed else 'FAIL'}")
```

```text
passed: True
posterior draws                                1.024e+05  pass
data points                                          277  pass
stuck walkers                                          0  pass
chain length / autocorrelation time                53.66  pass
frozen walkers                                         0  pass
split R-hat across walkers (largest)               1.024  pass
bulk ESS (smallest)                                 4462  pass
tail ESS (smallest)                            1.593e+04  pass
R-hat between independent ensembles (largest)      1.001  pass
prior-edge pile-up                               0.01942  pass
```

`print(rep)` adds each threshold, and `rep.to_dict()` gives it as JSON.

## 6. Posterior predictive check, save and reload

```python
wp.plot_ppc(res, det, model=m, n_draws=200, save="2018dyb_ppc.png")
res.save("2018dyb_tde_analytical.npz", overwrite=True)
res = wp.load_result("2018dyb_tde_analytical.npz")
```

```{figure} /_static/figures/inference_ppc.png
AT 2018dyb: median model with the 68/95 % bands of a new observation (model ⊕ fitted σ = 0.09
mag) in each band, and the posterior medians. The 1σ error bars (0.002-0.02 mag) are smaller
than the symbols.
```

## Other data, other models

- **Data**: CSV, ECSV, ZTF and LSST alerts, OTTER or your own arrays, in magnitudes or
  fluxes ({doc}`light_curves`). The loader finds the columns, normalises the band names and
  drops bad rows; give the redshift (or a redshift prior) when the file does not carry it.
  The preprocessing steps are in {doc}`data_preparation`.
- **Models**: physical models come from redback. Many are reimplemented in JAX inside WHISPER
  (fast, GPU), and every original redback model is usable through `wp.redback_model` (CPU):
  pick the one that suits your problem ({doc}`model_catalogue`). Your own `predict` function
  works too ({doc}`models`). The fit call is the same for all of them.
- **Samplers**: change `sampler=` ({doc}`samplers`); rank models with {doc}`comparison`.
