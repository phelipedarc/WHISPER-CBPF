"""Build docs/tutorials/tde_otter.ipynb, the TDE tutorial of the documentation.

Adapted from the OTTER project tutorial. Build, then execute it once on a GPU and keep its
outputs (Read the Docs only renders it):
    python docs/_scripts/build_tde_tutorial.py
    CUDA_VISIBLE_DEVICES=0 JAX_ENABLE_X64=1 python docs/_scripts/execute_notebook.py \\
        docs/tutorials/tde_otter.ipynb
The run writes docs/tutorials/2018dyb_tde_analytical.npz: delete it afterwards.
"""
import os
import nbformat as nbf

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tutorials")
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# TDE tutorial: AT 2018dyb from the OTTER catalogue

**WHISPER** fits transient light curves with physical models written in JAX: the same model
runs on a CPU or a GPU, with any of a dozen samplers, from one function call.

| step | one line |
|---|---|
| light curve | `lc = wp.load_lightcurve("2018dyb.ecsv")` |
| model | `m = wp.tde_analytical_model(lc.bands, z, dl, free=["t_exp"], ...)` |
| fit | `res = wp.fit(lc, m, sampler="emcee_jax", prior=m.default_prior)` |
| check | `res.diagnostics()` |
| compare | `wp.compare(lc, ["tde_analytical", "arnett"], sampler="emcee_jax")` |

**Another object or model: edit the next cell only.** The outputs below are for AT 2018dyb,
on one RTX A6000 + 16 CPU cores (WHISPER-CBPF 0.3.0). The notebook needs the `[gpu]` and
`[models]` extras (see {doc}`../installation`); on a CPU-only machine, use `sampler="mcmc"`
instead of `"emcee_jax"`.

The light curves are in the repository. Download the three used here into a `data/` folder
next to the notebook:

```bash
URL=https://raw.githubusercontent.com/phelipedarc/WHISPER-CBPF/main/docs/tutorials/data
mkdir -p data; for n in 2018dyb 2020opy 2021lo; do curl -o data/$n.ecsv $URL/$n.ecsv; done
```
""")

code("""
TDE = "2018dyb"                            # any light curve in data/
MODEL = "tde_analytical"                   # any name of FACTORY (section 2)
COMPARE = ["tde_analytical", "arnett"]     # section 5: two or more model names
BATCH = ["2018dyb", "2020opy", "2021lo"]   # section 6
BATCH_MODEL = "tde_analytical"
""")

md("## 0. Setup")
code("""
import os
os.environ.setdefault("JAX_ENABLE_X64", "1")        # the physical models need float64
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # one GPU is enough
import time, warnings, contextlib, io
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from textwrap import fill
pd.set_option("display.float_format", "{:.6g}".format)
with contextlib.redirect_stderr(io.StringIO()):
    import redback                                  # silence its import banner
import whisper_cbpf as wp

DATA = "data"                                       # the folder with the .ecsv files
print("WHISPER", wp.__version__, "| float64:", wp.x64_enabled())
wp.check_gpu(strict=False)
""")

md("""
## 1. Data: OTTER → WHISPER light curve

The photometry comes from [OTTER](https://github.com/astro-otter/otter), the Open
mulTiwavelength Transient Event Repository. It was converted to a WHISPER light curve with
these rules: host-subtracted points only, discovery −25 d to +2 yr, λ ≤ 1000 nm, µJy → Jy,
flux < 3σ marked as an upper limit, Milky-Way dust removed (CCM89), binned to 1 day; unknown
filters dropped. The result is an ECSV table: `wp.load_lightcurve` reads it directly, with
its name, redshift and units from the header.
""")
code("""
lc = wp.load_lightcurve(os.path.join(DATA, f"{TDE}.ecsv"))
# your own arrays instead:
# lc = wp.LightCurve(time=t, band=b, flux=f, flux_err=e, redshift=z, name="my TDE")
print(lc.name, "z =", lc.redshift, "|", len(lc), "points")
print("bands:", ", ".join(lc.bands))
wp.plot_light_curve(lc);
""")
md("Light curves are astropy tables with physics-aware selections:")
code("""
det = lc.where(upper_limit=False)                        # detections only
counts = pd.Series(np.asarray(det["band"])).value_counts()
PLOT_BANDS = list(counts.index[:2])                      # the 2 best-sampled bands
early = lc.where(band=PLOT_BANDS, time_max=det.time.min() + 100)
print(len(lc), len(det), len(early), PLOT_BANDS)
print(wp.resolve_filter("zg"), wp.resolve_filter("B"),
      wp.resolve_filter("g", default_system="sdss"))
""")

md("""
## 2. Models

The physical transient models come from
[redback](https://github.com/nikhil-sarin/redback)
([Sarin et al. 2024, MNRAS 531, 1203](https://arxiv.org/abs/2308.12806)); `tde_mosfit` and
`tde_fallback` follow MOSFiT (Guillochon et al. 2018). Many are reimplemented in JAX inside
WHISPER (fast, GPU), and the original redback versions run on the CPU through
`wp.redback_model`: pick the one best suited to your problem.

Each model is a JAX function of its parameters. Bind it to a light curve: its bands, its
redshift (fixed) and a free explosion time `t_exp`. `wp.compare` does this by name; `build`
below does the same, so you can fit models one by one. Per-model options and prior changes
live in two dictionaries, used everywhere below.
""")
code("""
MODEL_KW = {                       # factory options per model
    # float32 viscous delay: ~4x faster on GPU, for light curves up to ~2 yr
    "tde_mosfit": dict(viscous_delay_32bit=True),
    "tde_fallback": dict(viscous_delay_32bit=True),
    "arnett": dict(max_phase_days=1000),          # room for forecasts past the data
}
MODEL_PRIORS = {                   # prior changes per model (section 3)
    # redback caps the temperature floor at 1e4 K; TDEs are hotter
    "tde_analytical": {"temperature_floor": wp.LogUniform(1e3, 1e5)},
    # opacity down to 1e-3 cm^2/g (redback's lower bound is 0.05)
    "arnett": {"kappa": wp.LogUniform(1e-3, 2.0)},
}
FACTORY = {
    "tde_mosfit": wp.tde_mosfit_model,
    "tde_fallback": wp.tde_fallback_model,
    "tde": lambda *a, **k: wp.tde_model(*a, rise="gaussian", **k),   # cooling envelope
    "tde_stream_stream": wp.tde_stream_stream_model,
    "tde_analytical": wp.tde_analytical_model,
    "arnett": lambda *a, **k: wp.supernova_model("arnett", *a, **k),
}

def make_model(name, bands, z=None, dl=None, times=None, **kw):
    \"\"\"Any of the six models, for these bands, with MODEL_KW applied.\"\"\"
    kw = {**MODEL_KW.get(name, {}), **kw}
    if name == "arnett":
        kw["times"] = times
    return FACTORY[name](list(bands), z, dl, name=name, **kw)

def build(name, lc, prior=None, **kw):
    \"\"\"`name` bound to `lc`: its bands and redshift; t_exp free in its default window\"\"\"
    z = float(lc.redshift)
    t0 = float(lc.where(upper_limit=False).time.min())   # reference epoch (float64)
    p = wp.Prior({"t_exp": wp.default_t_exp_prior(lc), **(prior or {})})
    dl = float(wp.luminosity_distance_cm(z))
    return make_model(name, lc.bands, z, dl, times=np.asarray(lc.time, float),
                      t_exp_days=t0, free=["t_exp"], prior=p, **kw)

def fit_prior(m):
    \"\"\"The model's prior + MODEL_PRIORS + the white-noise term sigma (section 4).\"\"\"
    return wp.Prior({**m.default_prior.distributions, **MODEL_PRIORS.get(m.name, {}),
                     "sigma": wp.LogUniform(1e-3, 2.0)})

for name in FACTORY:
    print(f"{name:18s}", " ".join(build(name, lc).parameters))
print(fill("also registered: " + ", ".join(wp.list_models()), 88))
""")
md("""
Any other redback model works the same way: `wp.redback_model(name, bands, redshift=z)`
wraps it (CPU samplers), and `wp.register_model` adds a model of your own
({doc}`../models`).
""")

md("## 3. Priors")
code("""
m = build(MODEL, lc)
for k, v in m.default_prior.distributions.items():   # redback priors + t_exp window
    print(f"{k:18s} {v}")
""")
md("""
Change any parameter, per model: a narrower range, a Gaussian, a fixed value, or remove it
(`pin`). Put the changes you always want in `MODEL_PRIORS`.
""")
code("""
arnett_custom = build("arnett", lc, prior={
    "mej": wp.LogUniform(0.5, 20),                       # M_sun
    "kappa": wp.TruncatedNormal(0.1, 0.03, 0.05, 0.2),
    "kappa_gamma": wp.Fixed(10.0)})
mosfit_custom = build("tde_mosfit", lc, prior={"bhmass": wp.LogUniform(1e5, 1e8)},
                      pin={"b": 1.0})
for k in ("mej", "kappa", "kappa_gamma"):
    print(f"{k:12s} {arnett_custom.default_prior.distributions[k]}")
print(" ".join(mosfit_custom.parameters), "<- 'b' pinned, removed")
""")
md("""
**Explosion time.** Default: uniform from 30 d before the last non-detection (or before the
first detection, if none precedes it) up to the first detection; compute it on the light
curve *with* its limits. A `t_exp` prior passed to `wp.fit(prior=...)` is used exactly as
given:
""")
code("""
window = wp.default_t_exp_prior(lc)
print("default    ", window)
print("60-d window", wp.default_t_exp_prior(lc, window=60))
print("narrow     ", lc.explosion_time_prior())
my_prior = wp.Prior({**fit_prior(m).distributions,
                     "t_exp": wp.Uniform(window.low - 10, window.high)})
""")
md("**Redshift unknown?** Free it with a bounded prior:")
code("""
m_z = make_model(MODEL, lc.bands, times=np.asarray(lc.time, float),
                 t_exp_days=float(det.time.min()), free=["t_exp", "redshift"],
                 redshift_prior=wp.Uniform(0.001, 0.3),
                 prior=wp.Prior({"t_exp": window}))
m_z.parameters[-2:]
""")

md("""
## 4. Fit

Noise model: the MOSFiT white-noise term σ (mag), added in quadrature to every error and
fitted with the rest (`likelihood="gaussian_scatter"`). `fit_prior` adds its prior and your
`MODEL_PRIORS` to the model's prior; pass the result to `wp.fit`.
""")
code("""
fit_kw = dict(likelihood="gaussian_scatter", space="magnitude")
prior = fit_prior(m)

t0 = time.time()
res = wp.fit(det, m, sampler="emcee_jax", prior=prior, until_converged=True, seed=0,
             **fit_kw)
t_emcee = time.time() - t0
print(f"emcee_jax (GPU): {t_emcee:.0f} s")
res.diagnostics()
""")
code("""
pd.DataFrame(res.summary).T[["median", "ci16", "ci84"]]
""")
md("Same call, another sampler. **nested** (dynesty, CPU) also gives the evidence ln Z:")
code("""
print(fill(", ".join(wp.list_samplers()), 88))
t0 = time.time()
res_nest = wp.fit(det, m, sampler="nested", prior=prior, nlive=500, n_jobs=16, seed=0,
                  **fit_kw)
lnz, lnz_err = res_nest.info["log_evidence"], res_nest.info["log_evidence_err"]
print(f"nested (16 CPU cores): {time.time() - t0:.0f} s | "
      f"ln Z = {lnz:.2f} ± {lnz_err:.2f}")
""")
code("""
wp.plot_corner([res, res_nest], labels=["emcee_jax (GPU)", "nested (CPU)"]);
""")
md("""
Two independent samplers, one keyword apart, one posterior. `emcee_jax` is the default
choice (GPU, a minute or two); `nested` (= `dynesty`) gives ln Z; `nuts_gpu` suits smooth,
well-constrained posteriors. All of them return the same result object.
""")
code("""
wp.plot_ppc(res, det, model=m, n_draws=200);
""")
md("Save, reload, and check that the sampler reached the likelihood peak:")
code("""
res.save(f"{TDE}_{MODEL}.npz", overwrite=True)
res = wp.load_result(f"{TDE}_{MODEL}.npz")
peak = res.likelihood_max_opt(det, m, prior=prior, **fit_kw)
print(f"best draw ln L = {res.max_log_likelihood:.2f}, "
      f"optimised peak = {peak.max_log_likelihood:.2f}")
""")

md("""
## 5. Compare models

`wp.compare` binds each model by name to the light curve (bands, redshift, explosion-time
window), fits them all with the same settings, finds each likelihood peak and ranks them by
BIC (by ln Z with nested sampling). σ belongs to the likelihood, so it is given once in
`prior=` and added to every model; per-model prior changes go in the same dict. Every TDE
model of the catalogue (`tde_mosfit`, `tde_fallback`, `tde`, `tde_stream_stream`) and every
supernova family is compared the same way.
""")
code("""
cmp_prior = {"sigma": wp.LogUniform(1e-3, 2.0),
             **{n: wp.Prior(p) for n, p in MODEL_PRIORS.items() if n in COMPARE}}
t0 = time.time()
cmp = wp.compare(det, COMPARE, sampler="emcee_jax", prior=cmp_prior,
                 until_converged=True, max_time_s=900, seed=0, **fit_kw)
print(f"compare, {len(COMPARE)} models: {time.time() - t0:.0f} s")
tab = cmp.table.set_index("model")[["n_params", "bic", "delta", "weight", "converged"]]
tab.insert(0, "fit_s", [cmp.timing[n]["fit_s"] for n in tab.index])
tab["sigma_mag"] = [cmp.results[n].samples["sigma"].median() for n in tab.index]
tab.round(2)
""")
md("""
Lower BIC is preferred; `weight` is the BIC weight and `sigma_mag` the extra scatter each
model needs to reach the data. `cmp.report("compare.html")` writes the whole comparison as
an HTML page ({doc}`../comparison`).
""")
code("""
wp.plot_models(cmp, det, bands=PLOT_BANDS);      # every model over the data + residuals
""")
md("""
Where would a new observation separate the models? Forecast the next 90 days:
""")
code("""
t_next = np.linspace(det.time.max(), det.time.max() + 90, 30)
fc = {n: wp.forecast(cmp.results[n], t_next, PLOT_BANDS, lc=det, model=build(n, lc))
      for n in tab.index}                     # build: MODEL_KW, room past the data
wp.plot_forecast(fc[cmp.winner], lc=det, window=90);
d = wp.discriminate(fc, t_next, PLOT_BANDS)   # D = model difference / combined spread
cols = ["model_a", "model_b", "time", "band", "mean_a", "mean_b", "D"]
d.sort_values("D", ascending=False)[cols].head().reset_index(drop=True)
""")

md("""
## 6. Scale up: many light curves, one GPU compile

`fit_batch` fits many objects with one compiled model: redshift is a parameter of the shared
model and is fixed per object through its own prior.
""")
code("""
full = [wp.load_lightcurve(os.path.join(DATA, f"{n}.ecsv")) for n in BATCH]
lcs = [l.where(upper_limit=False) for l in full]
windows = [wp.default_t_exp_prior(l) for l in full]       # from the curves with limits
span = wp.Uniform(min(w.low for w in windows), max(w.high for w in windows))
mb = make_model(BATCH_MODEL, sorted({b for l in lcs for b in l.bands}),
                times=np.concatenate([np.asarray(l.time, float) for l in lcs]),
                free=["t_exp", "redshift"], redshift_prior=wp.Uniform(1e-3, 1.0),
                prior=wp.Prior({"t_exp": span}))
priors = [wp.Prior({**fit_prior(mb).distributions, "t_exp": w,
                    "redshift": wp.Fixed(float(l.redshift))})
          for l, w in zip(lcs, windows)]
t0 = time.time()
batch = wp.fit_batch(lcs, mb, prior=priors, nsteps=20000, burnin=5000, thin=10, seed=0,
                     **fit_kw)
print(f"fit_batch, {len(lcs)} TDEs in one call: {time.time() - t0:.0f} s")
for n, r in zip(BATCH, batch):
    print(f"{n:8s} t_exp = {r.samples['t_exp'].median():.1f} MJD, "
          f"sigma = {r.samples['sigma'].median():.2f} mag")
""")
md("""
For a whole sample, spread the fits over several GPUs and CPU cores with `wp.run_jobs`
({doc}`../gpu_cpu`). How many fits fit in a night at the speed measured above:
""")
code("""
cap = wp.capacity(t_emcee, hours=12, n_gpus=4)   # at the emcee_jax speed above
print(f"{cap['alerts']} fits in 12 h on 4 GPUs ({cap['seconds_per_alert']:.0f} s each)")
""")

md("""
## Cheat sheet

| want | option |
|---|---|
| another object / model | edit the first cell (`TDE`, `MODEL`, `COMPARE`, `BATCH`); per-model options in `MODEL_KW`, `MODEL_PRIORS` |
| other data | `wp.load_lightcurve("x.csv")`, `"x.ecsv"`, `survey="ztf"` / `"lsst"` alerts, or `wp.LightCurve(time=..., ...)` ({doc}`../light_curves`) |
| sampler | `sampler=` `"emcee_jax"`, `"nested"`, `"nuts_gpu"`, `"mcmc"`, `"abc_gpu"`, `"snpe_gpu"`, … (`wp.list_samplers()`) |
| run until converged | `until_converged=True, max_time_s=600` (emcee_jax) |
| evidence ln Z | `sampler="nested"` → `res.info["log_evidence"]` |
| likelihood | `"gaussian_scatter"` (fitted σ), `"gaussian"`, `"upper_limits"` (flux space), `"mixture"` (outliers, CPU samplers); `space="flux"` / `"magnitude"` |
| priors | `wp.Uniform`, `LogUniform`, `Normal`, `TruncatedNormal`, `Fixed`; `pin={...}` removes a parameter |
| explosion time | `wp.default_t_exp_prior(lc, window=60)`, `lc.explosion_time_prior()`, `ABC_time_prior=True` |
| compare | `wp.compare(lc, names, sampler="emcee_jax", prior={"sigma": ...})`; `cmp.table`, `cmp.forecast`, `cmp.report` |
| other models | `wp.redback_model(name, bands, redshift=z)`, `wp.register_model(...)`, `wp.list_models()` |
| GPU speed-up | `viscous_delay_32bit=True` (tde_mosfit, tde_fallback; light curves up to ~2 yr) |
| batch | `wp.fit_batch(lcs, model, prior=[...])`; `wp.run_jobs([...], gpus=[0, 1])` |
| results | `res.samples`, `res.summary`, `res.diagnostics()`, `res.save()`, `wp.load_result()` |
| plots | `wp.plot_light_curve`, `plot_corner`, `plot_ppc`, `plot_forecast`, `plot_models`, `plot_model_comparison` |

Pass `prior=` explicitly to `emcee_jax` / `fit_batch`, so the explosion-time window is exactly
the one you chose.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3",
                                                                 "display_name": "Python 3"},
                                                  "language_info": {"name": "python"}})
nbf.write(nb, os.path.join(HERE, "tde_otter.ipynb"))
print("written", len(cells), "cells")
