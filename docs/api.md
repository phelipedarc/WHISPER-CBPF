# API reference

Everything below is reached as `wp.<name>` after `import whisper_cbpf as wp`. Each entry is the
function's own docstring. A longer guide to the same names, grouped by task, is
{doc}`API_REFERENCE`.

## Light curves and bands

```{eval-rst}
.. currentmodule:: whisper_cbpf

.. autoclass:: LightCurve
.. autofunction:: load_lightcurve
.. autofunction:: resolve_filter
.. autofunction:: default_t_exp_prior
```

## Models and priors

```{eval-rst}
.. currentmodule:: whisper_cbpf

.. autofunction:: list_models
.. autofunction:: get_model
.. autofunction:: register_model
.. autoclass:: Prior
.. autoclass:: Uniform
.. autoclass:: LogUniform
.. autoclass:: Normal
.. autoclass:: TruncatedNormal
.. autoclass:: Fixed
.. autofunction:: luminosity_distance_cm
.. autofunction:: redback_model
```

### Physical JAX models

These factories bind a model to your bands, redshift and distance. They need the `[gpu]` extra
(or `pip install jax` on a CPU).

```{eval-rst}
.. currentmodule:: whisper_cbpf

.. autofunction:: tde_mosfit_model
.. autofunction:: tde_fallback_model
.. autofunction:: tde_model
.. autofunction:: tde_stream_stream_model
.. autofunction:: tde_analytical_model
.. autofunction:: supernova_model
.. autofunction:: kilonova_model
.. autofunction:: kilonova_two_model
.. autofunction:: kilonova_three_model
```

## Fitting

```{eval-rst}
.. currentmodule:: whisper_cbpf

.. autofunction:: fit
.. autofunction:: list_samplers
.. autoclass:: SamplerResult
.. autofunction:: load_result
.. autofunction:: likelihood_max_opt
.. autofunction:: make_likelihood
.. autofunction:: list_likelihoods
```

## Comparing models and forecasting

```{eval-rst}
.. currentmodule:: whisper_cbpf

.. autofunction:: compare
.. autoclass:: Comparison
.. autofunction:: forecast
.. autofunction:: discriminate
.. autofunction:: report
```

## Plots

```{eval-rst}
.. currentmodule:: whisper_cbpf

.. autofunction:: plot_light_curve
.. autofunction:: plot_ppc
.. autofunction:: plot_corner
.. autofunction:: plot_forecast
.. autofunction:: plot_models
.. autofunction:: plot_model_comparison
```

## GPU, CPU and many objects

```{eval-rst}
.. currentmodule:: whisper_cbpf

.. autofunction:: check_gpu
.. autofunction:: x64_enabled
.. autofunction:: fit_batch
.. autofunction:: run_jobs
.. autoclass:: Job
.. autofunction:: capacity
.. autofunction:: profile
```
