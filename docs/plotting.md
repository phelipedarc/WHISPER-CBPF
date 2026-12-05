# Plots

Every WHISPER plot is one function call on a light curve, a fit or a comparison, styled for a
paper. This page shows each one on the TDE AT 2018dyb.

## 0. A fit to plot

Any fit works. This one is `tde_analytical` (a model from
[redback](https://github.com/nikhil-sarin/redback), Sarin et al. 2024, reimplemented in JAX inside
WHISPER) on AT 2018dyb, as in {doc}`inference`, about a minute on a GPU:

```bash
curl -O https://raw.githubusercontent.com/phelipedarc/WHISPER-CBPF/main/\
docs/tutorials/data/2018dyb.ecsv
```

```python
import jax
jax.config.update("jax_enable_x64", True)        # the TDE models need float64
import numpy as np
import whisper_cbpf as wp

lc = wp.load_lightcurve("2018dyb.ecsv")          # name, redshift, units from the header
det = lc.where(upper_limit=False)                # detections only
z = float(lc.redshift)
dl = wp.luminosity_distance_cm(z)
t_ref = float(det.time.min())                    # the model's clock starts here
window = wp.default_t_exp_prior(lc)              # explosion-time window

m = wp.tde_analytical_model(
    lc.bands, z, dl, name="tde_analytical", free=["t_exp"], t_exp_days=t_ref,
    prior=wp.Prior({"t_exp": window, "temperature_floor": wp.LogUniform(1e3, 1e5)}),
)
# gaussian_scatter fits an extra scatter "sigma" (in mag here)
prior = wp.Prior({**m.default_prior.distributions, "sigma": wp.LogUniform(1e-3, 2.0)})
fit_kw = dict(likelihood="gaussian_scatter", space="magnitude")
res = wp.fit(det, m, sampler="emcee_jax", prior=prior, until_converged=True, seed=0,
             **fit_kw)
```

## 1. The light curve

```python
wp.plot_light_curve(lc)                                  # magnitude and flux panels
wp.plot_light_curve(lc, layout="offset")                 # one panel, bands shifted
wp.plot_light_curve(lc, layout="grid", quantity="flux")  # one panel per band, flux
```

`quantity` is `"apparent_mag"` (default) or `"flux"`; `bands=["sdssg", "sdssr"]` keeps only those
bands. Triangles are upper limits.

## 2. The fit over the data

A posterior predictive check (PPC) draws curves from the posterior and shades their 68 % and 95 %
bands over the observations and their 1σ error bars. When the fit has a scatter term `sigma`
(`likelihood="gaussian_scatter"`), each draw's own `sigma` is added as noise, so the bands are
those of a new observation (the key reads "model ⊕ σ") and about 68 % of the points should fall
in the 68 % band. `predictive="model"` shades the model curve's own credible bands instead:

```python
wp.plot_ppc(res, det, model=m)                                    # one panel per band
wp.plot_ppc(res, det, model=m, layout="offset", quantity="both")  # magnitudes and flux
wp.plot_widths(res)                      # posterior width / prior width, per parameter
```

`quantity` is `"apparent_mag"`, `"flux"` or `"both"`; `layout` is `"grid"` or `"offset"`. With one
fit a box gives each parameter's median and 68 % interval (`show_params=False` hides it); several
fits go in a dict, `wp.plot_ppc({"a": res, "b": res_b}, det, model=m)`.

```{figure} /_static/figures/plotting_ppc_both.png
`layout="offset", quantity="both"`: the fit in magnitudes (left) and flux (right). The bands
include the fitted σ (0.09 mag); the data's 1σ error bars are smaller than the symbols.
```

## 3. Corner plot

`wp.plot_corner` overlays any number of posteriors, with each one's median and 99 % interval
above the histograms and a table of maximum-likelihood draws beside them. Here a second posterior
of the same model from `wp.fit_batch` ({doc}`gpu_cpu`):

```python
res_b = wp.fit_batch([det], m, prior=prior, nsteps=20000, burnin=5000, thin=10, seed=1,
                     **fit_kw)[0]
wp.plot_corner([res, res_b], labels=["emcee_jax", "fit_batch"],
               parameters=["l0", "t_0_turn", "mej", "vej", "sigma"])
```

Log-uniform parameters are drawn as log10. Options: `truths={...}` for simulations,
`title_interval=68`, `ml_table=False`.

```{figure} /_static/figures/plotting_corner.png
Two GPU samplers, one posterior.
```

## 4. Forecast

The next 90 days in two bands ({doc}`forecasting`):

```python
t_next = np.linspace(det.time.max(), det.time.max() + 90, 30)
fc = wp.forecast(res, t_next, ["sdssu", "sdssg"], lc=det, model=m)
wp.plot_forecast(fc, lc=det)
```

## 5. Model comparison

`wp.compare` fits several models and ranks them by BIC or ln Z ({doc}`comparison`). Models go in
as objects or by name (`["tde_analytical", "arnett"]`, bound to the light curve); a top-level
`sigma` prior goes to every model. Here `m` against redback's Arnett model, also in JAX:

```python
m2 = wp.supernova_model(
    "arnett", lc.bands, z, dl, name="arnett", free=["t_exp"], t_exp_days=t_ref,
    times=np.asarray(lc.time, float), max_phase_days=1000,
    prior=wp.Prior({"t_exp": window}),
)
cmp = wp.compare(det, [m, m2], sampler="emcee_jax",
                 prior={"sigma": wp.LogUniform(1e-3, 2.0)},     # for both models
                 until_converged=True, evidence_check=False, **fit_kw)
wp.plot_model_comparison(cmp)     # weights, gap to the best, grade
wp.plot_models(cmp, det, bands=["sdssg", "sdssu"])   # models over the data, residuals
```

```{figure} /_static/figures/plotting_models.png
`wp.plot_models`: both models over the data in two bands, with residual panels.
```

## 6. Saving

Every function draws on a new figure and leaves it open. `save=` writes a 300 dpi PNG; for a
vector PDF save the open figure (also after `plot_forecast` and `plot_model_comparison`):

```python
import matplotlib.pyplot as plt

wp.plot_ppc(res, det, model=m, save="ppc.png")   # 300 dpi PNG
plt.gcf().savefig("ppc.pdf")                     # vector PDF
```

Next: {doc}`gpu_cpu`, or the full walkthrough in {doc}`tutorials/tde_otter`.
