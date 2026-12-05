# Quickstart

Load a light curve, fit a model, read the posterior and its convergence report, plot the
fit, and load a second object from ECSV. Runs on a laptop CPU in a few minutes.

## 1. Get the data

Two example files: the kilonova AT2017gfo (GW170817), a CSV in magnitudes, and the TDE
AT 2018dyb, an ECSV in flux densities with upper limits:

```bash
URL=https://raw.githubusercontent.com/phelipedarc/WHISPER-CBPF/main
curl -O $URL/tests/data/at2017gfo.csv
curl -O $URL/docs/tutorials/data/2018dyb.ecsv
```

## 2. Load and select

```python
import whisper_cbpf as wp

lc = wp.load_lightcurve("at2017gfo.csv", redshift=0.0098)
lc = lc.select_bands(["g"]).set_explosion_date(57982.529)
lc = lc.select_time_window(0.0, 10.0)
print(lc.n_points)
```

```text
53
```

`set_explosion_date` sets the time reference to the merger (day 0); `select_time_window`
then keeps days 0 to 10 in that reference.

## 3. Fit a model

`flare` is a fast rise with an exponential decay. Set a prior matched to the flux scale of
the source (sub-mJy here), and one for `sigma`, an extra scatter fitted with the model:

```python
prior = wp.Prior({
    "amplitude": wp.LogUniform(1e-5, 1e-1),   # Jy
    "rise_time": wp.LogUniform(0.01, 5.0),    # days
    "decay_time": wp.LogUniform(0.1, 20.0),   # days
    "sigma": wp.LogUniform(1e-3, 1.0),        # extra scatter [mag]
})

res = wp.fit(lc, "flare", sampler="mcmc", prior=prior,
             likelihood="gaussian_scatter", space="magnitude", seed=0)
```

`sampler="mcmc"` is emcee on the CPU (about 10 s); `space="magnitude"` evaluates the
likelihood in magnitudes. `likelihood="gaussian_scatter"` adds `sigma` in quadrature to each
point's error bar (Villar et al. 2017), so scatter that the flare shape does not follow widens
the posterior instead of being ignored. Every other sampler takes the same call (see
{doc}`samplers`).

## 4. The posterior

`res.summary` holds the median, the 68 % interval (`ci16`, `ci84`), mean and standard
deviation of each parameter; `res.samples` holds the draws as a DataFrame.

```python
import pandas as pd

print(pd.DataFrame(res.summary).T)
```

```text
              median      ci16      ci84      mean       std
amplitude   0.000527  0.000492  0.000564  0.000527  0.000037
rise_time   0.038830  0.015532  0.097920  0.054400  0.044504
decay_time  1.049601  1.019851  1.082678  1.051408  0.032360
sigma       0.248130  0.214897  0.288620  0.251599  0.038623
```

## 5. Convergence report

Every MCMC fit carries its diagnostics: split R-hat, bulk and tail ESS, chain length over
autocorrelation time, stuck walkers and prior-edge pile-up.

```python
print(res.diagnostics())
```

```text
Diagnostics of the mcmc fit of 'flare': PASSED
  check                                 value   result
  posterior draws                       6400     pass
  data points                           53       pass
  stuck walkers                         0        pass
  chain length / autocorrelation time   65.85    pass
  split R-hat across walkers (largest)  1.012    pass
  bulk ESS (smallest)                   942.6    pass
  tail ESS (smallest)                   2414     pass
  prior-edge pile-up                    0.02203  pass
```

(Shortened: the full table also prints each threshold.)

## 6. Plot the fit

```python
wp.plot_ppc(res, lc, model="flare", save="quickstart_ppc.png")
```

```{figure} /_static/figures/quickstart_ppc.png
Posterior predictive check over the g-band data and their 1σ error bars: the median curve and
the 68 and 95 % bands of a new observation (the model draws with the fitted `sigma` added).
```

## 7. A second object, from ECSV

`load_lightcurve` reads ECSV directly. The name, redshift, flux unit and upper-limit
significance stored in the file header are picked up:

```python
tde = wp.load_lightcurve("2018dyb.ecsv")
print(tde.name, tde.redshift, tde.data_mode, tde.n_points)
print(sorted(tde.bands))
print("upper limits:", int(tde.upper_limit.sum()))
```

```text
2018dyb 0.018 flux_density 278
['bessellb', 'bessellv', 'sdssg', 'sdssi', 'sdssr', 'sdssu']
upper limits: 1
```

From here the same `wp.fit` call applies, with a TDE model (see {doc}`model_catalogue`).

**Next:** load other formats in {doc}`light_curves`, prepare them in {doc}`data_preparation`,
and rank several models with {doc}`comparison`.
