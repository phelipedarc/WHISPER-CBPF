# Samplers

The sampler is one keyword, `sampler=`; the model, prior, likelihood and result object stay
the same. `wp.list_samplers()` lists them all.

| Sampler | Device | Extra | What it gives |
|---|---|---|---|
| `emcee_jax` | GPU | `[gpu]` | affine-invariant ensemble MCMC, batched on the GPU |
| `mcmc` | CPU | — | the same ensemble MCMC (emcee) on CPU cores |
| `nested` (`dynesty`) | CPU | — | posterior and **evidence ln Z** |
| `nuts_gpu`, `pymc_jax_gpu_vectorized` | GPU | `[gpu]` | gradient-based NUTS (NumPyro, PyMC) |
| `abc`, `abc_smc` | CPU | — | likelihood-free (approximate Bayesian computation) |
| `abc_gpu`, `abc_smc_gpu` | GPU | `[gpu]` | ABC with simulations batched on the GPU |
| `snpe`, `snpe_gpu` | CPU/GPU | `[sbi]` | neural posterior estimation |

Without `sampler=`, `wp.fit` uses `emcee_jax` when JAX sees a GPU and `mcmc` otherwise.
Sampler settings go straight through `wp.fit`: `nlive` and `dlogz` for `nested`,
`nwalkers` and `nsteps` for `mcmc`, `num_warmup` and `num_samples` for `nuts_gpu`.

## One fit, two samplers

The AT 2018dyb fit of {doc}`inference`:

```python
import jax
jax.config.update("jax_enable_x64", True)
import time
import whisper_cbpf as wp

lc = wp.load_lightcurve("2018dyb.ecsv")
det = lc.where(upper_limit=False)
z = float(lc.redshift)
d_L = float(wp.luminosity_distance_cm(z))
t_exp_prior = wp.Prior({"t_exp": wp.default_t_exp_prior(lc)})
m = wp.tde_analytical_model(lc.bands, z, d_L, name="tde_analytical",
                            free=["t_exp"], t_exp_days=float(det.time.min()),
                            prior=t_exp_prior)
prior = wp.Prior({**m.default_prior.distributions,
                  "temperature_floor": wp.LogUniform(1e3, 1e5),
                  "sigma": wp.LogUniform(1e-3, 2.0)})
fit_kw = dict(prior=prior, likelihood="gaussian_scatter", space="magnitude", seed=0)
```

**Ensemble MCMC on the GPU**, run until every convergence check passes:

```python
t = time.time()
res_emcee = wp.fit(det, m, sampler="emcee_jax", until_converged=True, **fit_kw)
print("seconds:", round(time.time() - t))
print(res_emcee.diagnostics().passed)
```

```text
seconds: 58
True
```

**Nested sampling on 48 CPU cores**, which also returns the evidence ln Z and its error
(`nlive` live points, `n_jobs` worker processes):

```python
t = time.time()
res_nested = wp.fit(det, m, sampler="nested", nlive=1500, n_jobs=48, **fit_kw)
print("seconds:", round(time.time() - t))
info = res_nested.info
print(round(info["log_evidence"], 2), round(info["log_evidence_err"], 2))
```

```text
seconds: 1458
237.11 0.51
```

:::{note}
`n_jobs` starts worker processes. In a `.py` script, put the code under
`if __name__ == "__main__":`; in a notebook it works as is.
:::

**The two posteriors**, overlaid:

```python
wp.plot_corner([res_emcee, res_nested],
               labels=["emcee_jax (GPU)", "nested (CPU)"],
               save="2018dyb_corner.png")
```

```{figure} /_static/figures/samplers_corner.png
AT 2018dyb with `tde_analytical`: emcee_jax (GPU) and nested sampling (CPU), two
independent algorithms on the same posterior.
```

Both results have the same interface: `res.summary`, `res.samples`, `res.diagnostics()`,
`res.save()`, `wp.plot_ppc(res, ...)`.

## Choosing a sampler

- **`emcee_jax`** with `until_converged=True` on a GPU: the fastest route to a converged
  posterior. On a CPU, `mcmc` with `nsteps=` set to the length you need.
- **`nested`** when you want ln Z, for Bayes factors between models ({doc}`comparison`).
- **`nuts_gpu`** for smooth, well-identified posteriors, where gradients pay off.
- **`abc_gpu`** / **`snpe`** when the likelihood is a simulator rather than a formula.
- **`wp.fit_batch`** for many light curves with one model, in a single GPU call
  ({doc}`gpu_cpu`).

More detail: {doc}`CHOOSING`. Next: {doc}`comparison` to rank models.
