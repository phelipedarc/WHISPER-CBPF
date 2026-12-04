# Citing

If WHISPER-CBPF helps your research, please cite the software and the work behind the
models and samplers you used.

## WHISPER-CBPF

GitHub's **Cite this repository** button gives the entry in BibTeX or APA from the
repository's `CITATION.cff`:

```text
Darc, P. WHISPER-CBPF: Bayesian model comparison of transient light curves
(version 0.3.0).
https://github.com/phelipedarc/WHISPER-CBPF
```

## redback: the physical models

:::{admonition} Please cite redback
:class: important
WHISPER's physical transient models (supernovae, kilonovae, TDEs) come from **redback**,
whether you run the JAX reimplementations in WHISPER or the original redback versions
through `wp.redback_model`.

- Paper: Sarin, N. et al. 2024, *Redback: a Bayesian inference software package for
  electromagnetic transients*, MNRAS 531, 1203,
  [arXiv:2308.12806](https://arxiv.org/abs/2308.12806)
- Repository: <https://github.com/nikhil-sarin/redback>

Also cite the paper of each model you use: redback's documentation lists it per model.
:::

## Models, samplers and data

| you used | cite |
|---|---|
| `tde_mosfit`, `tde_fallback` | MOSFiT (Guillochon et al. 2018, ApJS 236, 6) and Mockler, Guillochon & Ramirez-Ruiz (2019, ApJ 872, 151) |
| `sampler="nested"` | dynesty (Speagle 2020, MNRAS 493, 3132) |
| `sampler="mcmc"`, `"emcee_jax"` | emcee (Foreman-Mackey et al. 2013, PASP 125, 306) |
| `sampler="nuts_gpu"` | NumPyro (Phan, Pradhan & Jankowiak 2019, arXiv:1912.11554) |
| any JAX model or GPU sampler | JAX (Bradbury et al. 2018, <https://github.com/jax-ml/jax>) |
| OTTER light curves | the OTTER catalogue (see its documentation for the reference) |

The files adapted from redback, redback-jax and MOSFiT, and the paper behind each model,
are listed in the repository's `THIRD_PARTY_NOTICES.md`.
