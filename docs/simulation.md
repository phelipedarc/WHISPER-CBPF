# Simulating transients

Make a synthetic light curve from any model, fit it, and measure how well the fit recovers
the parameters you put in. This **injection-recovery test** tells you, before observing,
which parameters a cadence and a set of bands constrain. A model's
`predict(parameters, times)` gives the noiseless flux; add noise and you have data.

## The short version (CPU, about 10 s)

```python
import numpy as np
import pandas as pd
import whisper_cbpf as wp

truth = {"amplitude": 5.0, "rise_time": 3.0, "decay_time": 15.0}
t = np.linspace(0.5, 30.0, 30)
noise = np.random.default_rng(1).normal(0.0, 0.1, 30)
flux = wp.get_model("flare").predict(truth, t) + noise
toy = wp.LightCurve(time=t, band=["r"] * 30, flux=flux, flux_err=np.full(30, 0.1))

res = wp.fit(toy, "flare", sampler="mcmc", seed=0)
rec = wp.recovery_metrics(res, truth)
table = pd.DataFrame({p: rec[p] for p in truth}).T
print(table[["true", "median", "std", "z_score"]].astype(float).round(2))
```

```text
            true  median   std  z_score
amplitude    5.0    5.19  0.26     0.71
rise_time    3.0    3.11  0.27     0.43
decay_time  15.0   14.40  0.61    -0.98
```

`z_score` is (posterior median − truth) / posterior std; |z| below about 2 means the truth
was recovered.

## A tidal disruption event in ZTF bands (GPU, about 1 min)

Physical models need float64; the model is bound to the bands, redshift and distance.

```python
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
import pandas as pd
import whisper_cbpf as wp

z = 0.1
dl = float(wp.luminosity_distance_cm(z))    # luminosity distance in cm
bands = ["ztfg", "ztfr"]
t_exp = 60000.0                             # true disruption time (MJD)
truth = {"l0": 5e54, "t_0_turn": 30.0, "mej": 0.7, "vej": 2500.0,
         "kappa": 0.3, "kappa_gamma": 0.1, "temperature_floor": 1.4e4}
sim = wp.tde_analytical_model(bands, z, dl, t_exp_days=t_exp)
```

`sim.parameters` lists what the truth must contain. Every model simulates the same way through
`predict`: the WHISPER JAX models, a redback model wrapped by `wp.redback_model`, or your own
({doc}`models`).

**Cadence and noise.** One g and one r visit (with jitter) every 3 days, with a 20-day gap.
A 5σ limiting magnitude of 20.5 sets the flux error; a point below 5σ becomes an upper limit.

```python
rng = np.random.default_rng(42)
nights = np.arange(t_exp - 30.0, t_exp + 150.0, 3.0)
nights = nights[(nights < t_exp + 60) | (nights > t_exp + 80)]
time = np.concatenate([nights, nights + 0.1])
time = time + rng.uniform(-0.3, 0.3, time.size)
band = np.repeat(bands, nights.size)

m_lim = 20.5                                # 5-sigma limiting magnitude
sigma = 3631.0 * 10 ** (-0.4 * m_lim) / 5.0  # flux error in Jy
true_flux = np.where(time > t_exp, sim.predict(truth, time, band), 0.0)
flux = true_flux + rng.normal(0.0, sigma, time.size)

upper = flux < 5 * sigma                    # not detected at 5 sigma
flux = np.where(upper, 5 * sigma, flux)     # a limit stores its limit
flux_err = np.where(upper, np.nan, sigma)

lc = wp.LightCurve(time=time, band=band, flux=flux, flux_err=flux_err,
                   upper_limit=upper, redshift=z, name="simulated TDE")
print(np.sum(~upper), "detections,", np.sum(upper), "upper limits")
```

```text
73 detections, 33 upper limits
```

**Fit and compare.** Fit as for real data ({doc}`inference`); the disruption time is free,
over the window set by the non-detections before the first detection.

```python
t_first = float(lc.where(upper_limit=False).time.min())
prior = wp.Prior({"t_exp": wp.default_t_exp_prior(lc),
                  "temperature_floor": wp.LogUniform(1e3, 1e5)})
model = wp.tde_analytical_model(bands, z, dl, t_exp_days=t_first,
                                free=["t_exp"], prior=prior)

res = wp.fit(lc, model, sampler="emcee_jax", prior=model.default_prior,
             until_converged=True, seed=0)
print(res.diagnostics())

truth["t_exp"] = t_exp
rec = wp.recovery_metrics(res, truth)
table = pd.DataFrame({p: rec[p] for p in truth}).T
table = table[["true", "median", "z_score"]].astype(float)
table["z_score"] = table["z_score"].round(1)
print(table.to_string(float_format="%.5g"))

wp.plot_ppc(res, lc, model=model, n_draws=200, show_params=False, figsize=(10, 4))
wp.plot_corner([res], truths=truth, ml_table=False,
               parameters=["l0", "t_0_turn", "vej", "temperature_floor", "t_exp"])
```

```text
Diagnostics of the emcee_jax fit of 'tde_analytical_jax': PASSED
  ...
                   true    median  z_score
l0                5e+54 4.563e+54     -1.8
t_0_turn             30    26.678     -1.5
mej                 0.7   0.86434      0.1
vej                2500    2713.8      1.6
kappa               0.3   0.31049        0
kappa_gamma         0.1    22.067        0
temperature_floor 14000     13591       -1
t_exp             60000     60000      0.4
```

Every |z| is below 2: the injected TDE is recovered. The posterior widths map what this
survey measures: `l0`, `t_0_turn`, `vej`, `temperature_floor` and `t_exp` tightly, and the
ejecta mass and opacities (`mej`, `kappa`, `kappa_gamma`) through their combination.

```{figure} /_static/figures/simulation_ppc.png
The fitted model over the simulated data and their 1σ error bars; triangles are upper limits.
The fit has no scatter term, so the bands are the model curve's own 68/95 % intervals: with
about 40 detections per band they are narrower than the line.
```

```{figure} /_static/figures/simulation_corner.png
:width: 80%

The well-constrained parameters (log10 axes), with the truth as black lines.
```

On a CPU, use `sampler="mcmc", nsteps=20000` in place of `sampler="emcee_jax",
until_converged=True`. To calibrate a survey strategy, loop over truths and seeds
({doc}`validation report <VALIDATION>`). Next: {doc}`comparison` to check that the true
model wins.
