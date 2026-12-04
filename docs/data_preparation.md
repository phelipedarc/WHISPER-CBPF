# Preparing your data

WHISPER fits the transient's own flux in the observer frame. A light curve holds, per point
(loading files is in {doc}`light_curves`):

| column | content |
|---|---|
| `time` | days, MJD (a `jd`/`hjd` column is converted); float64 |
| `band` | a label that names a filter (`ztfg`, `sdssr`, `bessellb`, an SVO ID) |
| `flux`, `flux_err` or `magnitude`, `magnitude_err` | F<sub>ν</sub> in **Jy**, or **AB** magnitudes |
| `upper_limit` | `True` for a non-detection; its flux or magnitude is the limit |

## 1. Units and magnitudes

`load_lightcurve` converts any astropy flux-density unit to Jy (F<sub>λ</sub> through each band's
effective wavelength). `add_mag()` and `add_flux()` add the other representation, and a fit
runs in either: `space="magnitude"` or `space="flux"`.

```python
import io
import whisper_cbpf as wp

csv = io.StringIO("mjd,filter,flux,flux_err\n60000.1,ZTF_g,52,4\n"
                  "60000.2,ZTF_r,61,5\n60003.0,ZTF_g,80,4\n60004.0,ZTF_r,9,5\n")
lc = wp.load_lightcurve(csv, flux_unit="uJy", redshift=0.05, name="demo")
mags = lc.add_mag()
mags["magnitude"].info.format = mags["magnitude_err"].info.format = ".3f"
print(mags["time", "band", "flux", "lambda_eff", "magnitude", "magnitude_err"][:2])
```

```text
  time  band   flux  lambda_eff magnitude magnitude_err
------- ---- ------- ---------- --------- -------------
60000.1 ztfg 5.2e-05     4866.0    19.610         0.084
60000.2 ztfr 6.1e-05     6215.0    19.437         0.089
```

## 2. Time and the explosion epoch

Keep MJD and run with `JAX_ENABLE_X64=1` (float32 resolves an MJD near 60000 to 0.008 d only).
`set_explosion_date(mjd)` counts days from a known explosion or merger, and
`set_time_reference(mjd, "first detection")` from any other epoch. A free explosion time
`t_exp` gets `wp.default_t_exp_prior`: uniform from 30 days before the last non-detection (or
the first detection) up to the first detection. Change the window and pass it as `prior=`:

```python
print(wp.default_t_exp_prior(lc, window=60))   # Uniform(59940.1, 60000.1)
```

## 3. Bands

Each label resolves to one filter. Bare `u g r i z y` are LSST unless you pass
`default_system=`; `band_aliases=` in `load_lightcurve` maps your own spellings; an SVO ID
names any other filter; `register_manual_band` takes an effective wavelength (Angstrom) and zero
point (Jy). Bessell, 2MASS and the other sncosmo filters come with the `[models]` extra.

```python
print(wp.resolve_filter("ZTF_g"), wp.resolve_filter("g", default_system="sdss"),
      wp.resolve_filter("B"), wp.resolve_filter("Swift/UVOT.UVW1"))
# ztfg sdssg bessellb Swift/UVOT.UVW1
wp.register_manual_band("myR", lambda_eff=6400.0, zero_point=3631.0)
```

## 4. Upper limits and signal-to-noise

Mark a non-detection with `upper_limit=True` and its limiting flux or magnitude; the fit uses the
censored likelihood, with the limits' significance from `lc.meta["upper_limit_sigma"]` (5 by
default and for the ZTF/LSST presets). Drop faint detections with `min_snr=` in
`load_lightcurve` or with `select_snr`:

```python
print(lc.snr.round(1).tolist(), lc.select_snr(3).n_points)   # [13.0, 12.2, 20.0, 1.8] 3
lc.meta["upper_limit_sigma"] = 3.0          # this light curve's limits are 3 sigma
```

## 5. Host galaxy and Milky-Way dust

**Host light.** The models describe the transient alone: fit difference-imaging or
host-subtracted photometry (the ZTF and LSST alert presets are difference imaging).

**Milky-Way dust.** Correct the fluxes before the fit, F = F<sub>obs</sub>
10<sup>0.4 A<sub>λ</sub></sup>, with A<sub>λ</sub> from CCM89 (R<sub>V</sub> = 3.1) at each
band's effective wavelength and E(B−V) from the SFD map (IRSA dust service). The `extinction`
package, installed with the `[models]` extra, gives A<sub>λ</sub>:

```python
import numpy as np
from extinction import ccm89

ebv = 0.05
mw = 10 ** (0.4 * ccm89(np.asarray(lc["lambda_eff"], float), 3.1 * ebv, 3.1))
lc["flux"], lc["flux_err"] = lc["flux"] * mw, lc["flux_err"] * mw
```

The JAX physical models can instead apply dust inside the model: pass `ebv_mw=` (and `ebv_host=`
for the host) to the model factory and fit the uncorrected fluxes.

## 6. Redshift and distance

A known redshift is fixed with `redshift=` (`luminosity_distance=` in Mpc is needed at z = 0).
An unknown one is recorded with a default prior, and a model fits it with `free=["redshift"]`:

```python
noz = wp.LightCurve(time=[60000.0], band=["ztfg"], flux=[2e-5], flux_err=[2e-6])
m = wp.tde_analytical_model(noz.bands, None, None, free=["redshift"],
                            redshift_prior=noz.redshift_prior)
print(noz.redshift_known, noz.redshift_prior["high"], m.parameters[-1])
# False 1.0 redshift
```

## 7. Worked example: OTTER photometry to an ECSV file

The TDEs of {doc}`tutorials/tde_otter` come from [OTTER](https://github.com/astro-otter/otter),
converted with these rules: host-subtracted points only; discovery −25 d to +2 yr;
λ ≤ 1000 nm; µJy → Jy; a detection below 3σ becomes a limit at 3σ; Milky-Way dust removed as in
§5; inverse-variance mean in 1-day bins per band; unknown filters dropped. On an OTTER table
(columns renamed):

```python
import pandas as pd

otter = pd.DataFrame({
    "mjd": [58280.0, 58301.2, 58301.7, 58302.5, 58305.1, 58306.0, 58309.3],
    "filter": ["g", "V", "V", "g", "g", "W1", "g"],
    "flux": [900.0, 540.0, 556.0, 2.0, 840.0, 120.0, 1180.0],      # uJy
    "flux_err": [270.0, 7.0, 7.0, 6.0, 9.0, 10.0, 10.0],
    "wave_nm": [477.0, 545.0, 545.0, 477.0, 477.0, 3400.0, 477.0],
    "corr_host": [True, True, True, True, True, True, False]})
disc, ebv, z = 58310.2, 0.228, 0.018
labels = {"g": "sdssg", "V": "bessellv"}                  # unknown filters are dropped

d = otter[otter.corr_host & (otter.wave_nm <= 1000)
          & otter.mjd.between(disc - 25, disc + 730)].copy()
d = d.assign(band=d["filter"].map(labels)).dropna(subset=["band"])
mw = 10 ** (0.4 * ccm89(d.wave_nm.to_numpy() * 10, 3.1 * ebv, 3.1))
d["flux"], d["flux_err"] = d.flux * 1e-6 * mw, d.flux_err * 1e-6 * mw
d["upper_limit"] = d.flux < 3 * d.flux_err
d.loc[d.upper_limit, "flux"] = 3 * d.flux_err
d["w"], d["day"] = d.flux_err ** -2, np.floor(d.mjd)        # 1-day bins
d["wf"], d["wt"] = d.w * d.flux, d.w * d.mjd
b = d.groupby(["band", "day", "upper_limit"], as_index=False)[["w", "wf", "wt"]].sum()
out = wp.LightCurve(time=b.wt / b.w, band=b.band, flux=b.wf / b.w,
                    flux_err=b.w ** -0.5, upper_limit=b.upper_limit, name="toy",
                    redshift=z, meta={"upper_limit_sigma": 3.0, "discovery_mjd": disc})
out.write("toy.ecsv", format="ascii.ecsv", overwrite=True)

toy = wp.load_lightcurve("toy.ecsv")
toy["flux"].info.format = toy["flux_err"].info.format = ".2e"
print(toy["time", "band", "flux", "flux_err", "upper_limit"])
```

```text
  time     band     flux   flux_err upper_limit
-------- -------- -------- -------- -----------
58301.45 bessellv 1.06e-03 9.55e-06       False
 58302.5    sdssg 3.92e-05 1.31e-05        True
 58305.1    sdssg 1.83e-03 1.96e-05       False
```

Three points were dropped (before the window, λ > 1000 nm, not host-subtracted), the two V points
of one night became one, and the faint g point a 3σ limit. The ECSV keeps the units, redshift and
`upper_limit_sigma`; `wp.load_lightcurve` restores them.
**Next:** {doc}`models` and {doc}`inference`.
