---
myst:
  html_meta:
    description: WHISPER-CBPF — Bayesian fitting and model comparison of transient light curves, on CPU or GPU.
---

# WHISPER-CBPF

**WHISPER** fits the light curves of astronomical transients (supernovae, kilonovae and
tidal disruption events) with physical and empirical models, and ranks the models by how
well the data support them. The same model runs on a CPU or a GPU, with any of a dozen
samplers, from one function call.

```python
import whisper_cbpf as wp

# your photometry: the g band of the kilonova AT2017gfo, first ten days
lc = wp.load_lightcurve("at2017gfo.csv", redshift=0.0098).select_bands(["g"])
lc = lc.set_explosion_date(57982.529).select_time_window(0.0, 10.0)

# fit a model, check that it converged, plot it over the data
prior = wp.Prior({"amplitude": wp.LogUniform(1e-5, 1e-1),
                  "rise_time": wp.LogUniform(0.01, 5.0),
                  "decay_time": wp.LogUniform(0.1, 20.0)})
res = wp.fit(lc, "flare", sampler="mcmc", prior=prior, space="magnitude")
print(res.diagnostics())
wp.plot_ppc(res, lc, model="flare")
```

::::{grid} 1 2 2 3
:gutter: 2

:::{grid-item-card} {octicon}`rocket` Get started
:link: installation
:link-type: doc
Install on a CPU or GPU, verify the setup, run a first fit.
:::

:::{grid-item-card} {octicon}`graph` Load data
:link: light_curves
:link-type: doc
CSV, ECSV, ZTF and LSST alerts, OTTER, or your own arrays.
:::

:::{grid-item-card} {octicon}`filter` Prepare your data
:link: data_preparation
:link-type: doc
Bands, magnitudes or fluxes, upper limits, explosion time, time windows.
:::

:::{grid-item-card} {octicon}`stack` Models
:link: model_catalogue
:link-type: doc
Empirical, supernova, kilonova and TDE models; any redback model; your own.
:::

:::{grid-item-card} {octicon}`beaker` Simulate
:link: simulation
:link-type: doc
Synthetic light curves from any model, and injection-recovery tests.
:::

:::{grid-item-card} {octicon}`goal` Inference
:link: inference
:link-type: doc
Priors, likelihoods, the fit, and its convergence report.
:::

:::{grid-item-card} {octicon}`git-compare` Samplers
:link: samplers
:link-type: doc
emcee, dynesty, NUTS, PyMC, ABC and neural posterior estimation.
:::

:::{grid-item-card} {octicon}`trophy` Compare models
:link: comparison
:link-type: doc
Rank models by BIC or ln Z, with weights and a Jeffreys grade.
:::

:::{grid-item-card} {octicon}`telescope` Forecast
:link: forecasting
:link-type: doc
Posterior forecasts, and the epoch where the models separate.
:::

:::{grid-item-card} {octicon}`paintbrush` Plots
:link: plotting
:link-type: doc
Light curves, posterior predictive checks and corner plots.
:::

:::{grid-item-card} {octicon}`zap` GPU and CPU
:link: gpu_cpu
:link-type: doc
Float64 on the GPU, batched fits, many cards and cores.
:::

:::{grid-item-card} {octicon}`book` Tutorials
:link: tutorials/tde_otter
:link-type: doc
End to end: a TDE from OTTER and the kilonova AT2017gfo.
:::
::::

## What WHISPER does

- **Data in:** CSV and ECSV files, ZTF and LSST alert packets, OTTER, or NumPy arrays;
  in magnitudes or fluxes, with upper limits. Bands resolve to real filter curves.
- **Models:** empirical shapes (Bazin, Villar, flare, ...); 16 supernova engines
  (Arnett, magnetar, CSM, shock cooling, ...); one- to three-component and
  magnetar-boosted kilonovae; five TDE models (MOSFiT fall-back, cooling envelope,
  stream-stream, ...); any redback model; and your own, registered in a few lines.
- **Samplers:** emcee and dynesty on the CPU; emcee, NUTS, PyMC and ABC on the GPU;
  neural posterior estimation. One call, `wp.fit`, for all of them.
- **Likelihoods:** Gaussian, Gaussian with a free scatter `sigma`, censored for upper
  limits, and an outlier mixture; fits in flux or magnitude space.
- **Results:** posteriors, a convergence report per fit (R-hat, ESS, autocorrelation),
  AIC, BIC, WAIC, PSIS-LOO and ln Z; model ranking with `wp.compare`; forecasts; HTML
  reports.
- **Scale:** the JAX models run on CPU or GPU; `wp.fit_batch` and `wp.run_jobs` fit many
  objects over several cards and cores.

## Built at CBPF, open to everyone

WHISPER is the Bayesian inference core developed at CBPF (Centro Brasileiro de Pesquisas
Físicas), built for integration in CBPF's transient pipelines and open to the community.

:::{admonition} Models: built on redback
:class: note
WHISPER's physical transient models come from
[redback](https://github.com/nikhil-sarin/redback) ([Sarin et al. 2024, MNRAS 531,
1203](https://arxiv.org/abs/2308.12806)). Many are reimplemented in JAX inside WHISPER
(fast, differentiable, GPU-ready); the original redback CPU versions are available too,
through `wp.redback_model`. Choose whichever suits your problem, and please cite redback
({doc}`citing`).
:::

## Roadmap

New models are on the way. Among them: electromagnetic counterparts of binary black hole
mergers in AGN discs.

```{toctree}
:hidden:
:caption: Getting started

installation
quickstart
```

```{toctree}
:hidden:
:caption: User guide

light_curves
data_preparation
models
model_catalogue
simulation
inference
samplers
comparison
forecasting
plotting
gpu_cpu
```

```{toctree}
:hidden:
:caption: Tutorials

tutorials/at2017gfo_kilonova
tutorials/tde_otter
```

```{toctree}
:hidden:
:caption: Reference

api
faq
citing
changelog
```

```{toctree}
:hidden:
:caption: In depth

LSST_ALERTS
MODEL_COMPARISON
CHOOSING
PHOTOMETRY
VALIDATION
GPU_SETUP
PORTING_NOTES
MIGRATION
API_REFERENCE
TUTORIAL
```
