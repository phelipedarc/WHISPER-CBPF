# Forecast

Push the posterior forward in time: predict the light curve over the next 90 days, and find
the epoch and band where one new observation best separates two models. The example
continues {doc}`comparison`: AT 2018dyb with `tde_analytical` and `arnett`.

## 1. The comparison

```bash
curl -O https://raw.githubusercontent.com/phelipedarc/WHISPER-CBPF/\
main/docs/tutorials/data/2018dyb.ecsv
```

The models are built as objects here, so that `arnett` covers 1000 days after the explosion
and the forecast can run past the data; the priors are those of {doc}`comparison`.

```python
import jax
jax.config.update("jax_enable_x64", True)   # the TDE models need float64
import numpy as np
import whisper_cbpf as wp

lc = wp.load_lightcurve("2018dyb.ecsv")
det = lc.where(upper_limit=False)
z = float(lc.redshift)
dl = float(wp.luminosity_distance_cm(z))
kw = dict(t_exp_days=float(det.time.min()), free=["t_exp"],
          prior=wp.Prior({"t_exp": wp.default_t_exp_prior(lc)}))
tde = wp.tde_analytical_model(lc.bands, z, dl, name="tde_analytical", **kw)
sn = wp.supernova_model("arnett", lc.bands, z, dl, name="arnett",
                        max_phase_days=1000, **kw)     # room for the forecast
prior = {
    "sigma": wp.LogUniform(1e-3, 2.0),
    "tde_analytical": wp.Prior({**tde.default_prior.distributions,
                                "temperature_floor": wp.LogUniform(1e3, 1e5)}),
    "arnett": wp.Prior({**sn.default_prior.distributions,
                        "kappa": wp.LogUniform(0.005, 1.0)}),
}
cmp = wp.compare(det, [tde, sn], sampler="emcee_jax", likelihood="gaussian_scatter",
                 space="magnitude", prior=prior, until_converged=True)
```

## 2. Forecast the next 90 days

`cmp.forecast` pushes posterior draws of every model through its light curve at each
(time, band) cell. `survey_depth` is the 5σ limiting magnitude of your telescope.

```python
t_last = float(det.time.max())
times = np.linspace(t_last, t_last + 90, 46)       # every 2 days
bands = ["sdssu", "sdssg"]

fc = cmp.forecast(times, bands, survey_depth=20.5)
fc_tde = fc[fc["model"] == "tde_analytical"]
cols = ["time", "band", "mean_mag", "sd_mag", "q2.5", "q97.5"]
print(fc_tde[cols].iloc[[0, 1, 90, 91]].round(2))      # first and last epoch
ax = wp.plot_forecast(fc_tde, lc=det, window=90)       # 90 days before and after
```

```text
        time   band  mean_mag  sd_mag   q2.5  q97.5
0   58612.29  sdssu     18.70    0.03  18.63  18.76
1   58612.29  sdssg     18.76    0.04  18.69  18.83
90  58702.29  sdssu     19.56    0.04  19.49  19.63
91  58702.29  sdssg     19.63    0.04  19.55  19.70
```

Each row is one cell: the mean predicted magnitude, its spread and the 95 % range. The column
`frac_too_faint` is the fraction of draws fainter than the depth. For a single fit,
`wp.forecast(cmp.results["tde_analytical"], times, bands, lc=det, model=tde,
survey_depth=20.5)` gives the same table.

## 3. Where does a new observation separate the models?

For each cell, `D = |mean_a - mean_b| / sqrt(sd_a² + sd_b² + sd_phot²)`: the gap between the
two predictions in units of their combined uncertainty, with `sd_phot` the photometric error
at the depth. D of 3 or more separates the models.

```python
d = cmp.discriminate(times, bands, survey_depth=20.5)
cols = ["time", "band", "mean_a", "mean_b", "D", "observable"]
print(d.sort_values("D", ascending=False)[cols].head(3).round(2))
best = d.attrs["best"]          # the observable cell with the largest D
print(round(best["time"], 1), best["band"], round(best["D"], 1))
```

```text
       time   band  mean_a  mean_b     D  observable
1  58612.29  sdssg   18.76   19.57  9.32        True
3  58614.29  sdssg   18.79   19.60  9.31        True
5  58616.29  sdssg   18.81   19.63  9.30        True
58612.3 sdssg 9.3
```

```{figure} /_static/figures/forecasting_both.png
:width: 100%

`wp.plot_forecast` for each model: median, 68 and 95 % bands, the data of the last 90 days,
and the 20.5 mag depth (dashed); open circles are cells where most draws fall below it.
```

The two models already differ by 0.8 mag in g: one g point in the next few days separates them
(D ≈ 9), and `arnett` drops below the 20.5 mag depth after about two months.

**Next:** {doc}`plotting` for the other figures, or {doc}`gpu_cpu` to run many forecasts at
once.
