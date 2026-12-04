# Compare models

`wp.compare` fits several models to the same light curve with the same settings, finds each
likelihood maximum, attaches the convergence report and ranks the models. Here: the tidal
disruption event AT 2018dyb, with a TDE model (`tde_analytical`) against a radioactively
powered supernova (`arnett`), both JAX versions of
[redback](https://github.com/nikhil-sarin/redback) models (Sarin et al. 2024,
[MNRAS 531, 1203](https://arxiv.org/abs/2308.12806)).

## 1. Models by name

```bash
curl -O https://raw.githubusercontent.com/phelipedarc/WHISPER-CBPF/\
main/docs/tutorials/data/2018dyb.ecsv
```

A model given by name is bound to the light curve: its bands, its redshift (fixed at
`lc.redshift`) and a free explosion time over the data's window. `prior=` overrides single
parameters of a model's default prior: here a wider temperature floor for the TDE and a wider
opacity range for `arnett`. The scatter `sigma` of
`likelihood="gaussian_scatter"` belongs to the likelihood: a top-level `"sigma"` entry gives
it to every model.

```python
import jax
jax.config.update("jax_enable_x64", True)   # the TDE models need float64
import whisper_cbpf as wp

lc = wp.load_lightcurve("2018dyb.ecsv")
det = lc.where(upper_limit=False)           # magnitude-space fit: detections

prior = {
    "sigma": wp.LogUniform(1e-3, 2.0),       # likelihood scatter, every model
    "tde_analytical": wp.Prior({"temperature_floor": wp.LogUniform(1e3, 1e5)}),
    "arnett": wp.Prior({"kappa": wp.LogUniform(0.005, 1.0)}),
}
cmp = wp.compare(det, ["tde_analytical", "arnett"], sampler="emcee_jax",
                 likelihood="gaussian_scatter", space="magnitude", prior=prior,
                 until_converged=True)
cols = ["model", "n_params", "bic", "delta", "weight", "grade", "converged"]
print(cmp.table[cols].round(2))
```

```text
            model  n_params     bic   delta  weight     grade converged
0  tde_analytical         9 -506.52    0.00     1.0  decisive      True
1          arnett         8 -140.69  365.83     0.0  decisive      True
```

Both fits converged, in under 4 minutes on one GPU. `n_params` counts `sigma`.
`cmp.winner` is the best model, `cmp.results[name]` each fit (with
`.diagnostics()`), and `print(cmp.summary())` the full text report.

Models can be mixed freely in the list: names, bound WHISPER models
(`wp.tde_analytical_model(...)`, `wp.supernova_model(...)`), original redback models
(`wp.redback_model(...)`) and your own registered models ({doc}`models`).

## 2. Reading the ranking

- **bic**, `-2 ln L_max + k ln n` at the optimised likelihood maximum, with `k` free
  parameters (`sigma` included) and `n` points. Lower is better.
- **delta**: BIC minus the best BIC; **weight**: `exp(-delta / 2)`, normalised.
- **grade**: Jeffreys' scale on the gap (inconclusive < 2.3 < substantial < 4.6 < strong
  < 9.2 < decisive).
- With `sampler="nested"` (the default of `wp.compare`) every fit carries ln Z and the
  ranking is by evidence. With an MCMC sampler and a small BIC gap, `evidence_check="auto"`
  adds nested sampling for the top two models.

```python
ax = wp.plot_model_comparison(cmp)
axes = wp.plot_models(cmp, det, bands=["bessellv", "sdssg"])
```

```{figure} /_static/figures/comparison_ranking.png
:width: 55%

`wp.plot_model_comparison`: the weight, gap and grade of each model.
```

```{figure} /_static/figures/comparison_models.png
:width: 90%

`wp.plot_models`: both models over the data, with residuals below; `arnett` (green)
fades too slowly after the peak.
```

## 3. Report

```python
cmp.report("out/")             # out/report.html
cmp.save("out/comparison")     # every fit, to reload later
```

The report is one self-contained HTML file with the ranking, the posteriors and every
model's diagnostics, ready to share.

**Next:** {doc}`forecasting`, to find where a new observation separates the two models.
