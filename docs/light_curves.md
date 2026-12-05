# Light curves

This page loads photometry into WHISPER and selects the points a fit should see. What the data
must contain (units, bands, limits, dust, redshift) is in {doc}`data_preparation`.

A `LightCurve` is an [astropy Table](https://docs.astropy.org/en/stable/table/) with one row per
observation (`time`, `band`, `magnitude` or `flux`, their errors, `upper_limit`), plus the
object's `name` and `redshift` in `meta`. Get the example files first:

```bash
URL=https://raw.githubusercontent.com/phelipedarc/WHISPER-CBPF/main
curl -O $URL/tests/data/at2017gfo.csv
curl -O $URL/docs/tutorials/data/2018dyb.ecsv
```

## 1. CSV and ECSV files

`wp.load_lightcurve` finds the columns by name (time, magnitude or flux, errors, band),
normalises the band labels and skips rows with non-finite values. AT2017gfo, the kilonova of
GW170817, is at z = 0.0098:

```python
import whisper_cbpf as wp

lc = wp.load_lightcurve("at2017gfo.csv", redshift=0.0098, magnitude_unit="mag")
print(lc.name, lc.n_points, "points", len(lc.bands), "bands")
print(lc["time", "band", "magnitude", "magnitude_err", "lambda_eff"][:2])
```

```text
at2017gfo 645 points 29 bands
   time    band magnitude magnitude_err lambda_eff
---------- ---- --------- ------------- ----------
57982.9814    i     17.48          0.02     7545.0
57982.9902    H     18.26          0.15    16620.0
```

Each band carries its effective wavelength (`lambda_eff`, Angstrom) and zero point (Jy). ECSV
files load the same way; their header supplies the name, redshift, units and limit significance.
`2018dyb.ecsv` is the tidal disruption event AT 2018dyb from the OTTER catalogue, in Jy:

```python
tde = wp.load_lightcurve("2018dyb.ecsv")
print(tde.name, tde.redshift, tde.n_points, "points", tde.meta["upper_limit_sigma"])
print(tde.bands)
```

```text
2018dyb 0.018 278 points 3.0
['bessellb', 'bessellv', 'sdssg', 'sdssi', 'sdssr', 'sdssu']
```

`lc.write("name.ecsv", format="ascii.ecsv")` stores any light curve the same way.

## 2. Survey alerts and your own arrays

ZTF and LSST alert photometry (ALeRCE, Fink, the alert packets) is read with `survey=`; the
non-detections become upper limits. Details in {doc}`LSST_ALERTS`.

```python
alerts = {"detections": [
    {"mjd": 60001.0, "fid": 1, "magpsf": 19.2, "sigmapsf": 0.08, "isdiffpos": 1},
    {"mjd": 60002.0, "fid": 2, "magpsf": 19.0, "sigmapsf": 0.06, "isdiffpos": 1}],
    "non_detections": [{"mjd": 59999.0, "fid": 1, "diffmaglim": 20.6}]}
ztf = wp.load_lightcurve(alerts, survey="ztf", redshift=0.05)
print(ztf.bands, ztf.upper_limit.tolist())
```

```text
['ztfg', 'ztfr'] [True, False, False]
```

From arrays: time in MJD, flux density in Jy (or `magnitude=` in AB), `upper_limit=True` for a
non-detection, whose flux is the limit:

```python
mine = wp.LightCurve(
    time=[60000.0, 60001.5, 60003.0, 60004.2],
    band=["ztfg", "ztfr", "ztfg", "ztfr"],
    flux=[5e-6, 2.1e-5, 3.4e-5, 2.9e-5],
    flux_err=[1.7e-6, 2e-6, 2e-6, 3e-6],
    upper_limit=[True, False, False, False],
    redshift=0.05, name="my_sn")
print(repr(mine))
```

```text
LightCurve(name='my_sn', n_points=4, bands=['ztfg', 'ztfr'], mode='flux_density', z=0.05)
```

## 3. Band names

`wp.resolve_filter` shows the filter behind a label. A bare letter (`u g r i z y`) is **LSST**
unless you say otherwise; the `g r i` of AT2017gfo are SDSS, so its fits pass
`default_system="sdss"`. The full rules are in {doc}`PHOTOMETRY`.

```python
print(wp.resolve_filter("zg"), wp.resolve_filter("g", default_system="sdss"),
      wp.resolve_filter("g"))
```

```text
ztfg sdssg lsstg
```

## 4. Select bands, times and points

Every selection returns a new light curve; the original is unchanged:

```python
g = lc.select_bands("g")
early = lc.where(band=["g", "r"], time_max=57990)
bright = lc.select_snr(10)
det = tde.where(upper_limit=False)
print(g.n_points, early.n_points, bright.n_points, det.n_points)
```

```text
53 135 434 277
```

`set_explosion_date` changes the clock to days since the explosion. Call it **before**
`select_time_window`, which filters whatever `time` holds at that moment:

```python
kn = lc.set_explosion_date(57982.529).select_time_window(0.0, 10.0)
print(kn.n_points, "points, last at day", kn.time.max().round(2))
```

```text
554 points, last at day 9.97
```

The same selections are arguments of `load_lightcurve` (`bands=`, `time_min=`, `time_max=`,
`min_snr=`, `explosion_date=`). To plot a light curve, each band offset for clarity (upper
limits as triangles):

```python
wp.plot_light_curve(tde, layout="offset")
```

```{figure} /_static/figures/light_curves_2018dyb.png
AT 2018dyb in six bands; the late `sdssu` points are taken 150 to 270 days after the peak. The
1σ error bars (median 0.005 mag, after 1-day binning) are smaller than the symbols.
```

**Next:** pick a model in {doc}`models`, or go straight to a fit in {doc}`inference`.
