# Model catalogue

WHISPER's physical transient models come from **redback** (Sarin et al. 2024, MNRAS 531, 1203;
[paper](https://arxiv.org/abs/2308.12806), [repository](https://github.com/nikhil-sarin/redback)).
Many are reimplemented in JAX inside WHISPER, so they run batched on a GPU and give gradients;
the original redback versions also run, on the CPU, through `wp.redback_model`. Pick whichever
suits your problem. Please cite redback, and the model's own paper, when you use one; the
repository's `THIRD_PARTY_NOTICES.md` gives the full provenance of every ported file.

**How to read the tables.** A *name* can be passed to `wp.fit` (registered models) or to
`wp.compare` (families, bound to the light curve's bands and redshift for you). A *factory* builds
the model for your bands, redshift `z` and luminosity distance `dl` (cm); see {doc}`models`.
"JAX" models run with every sampler, CPU or GPU; "CPU" models with the CPU samplers
(`mcmc`, `nested`, ABC). The JAX physical models need float64; their factories add the explosion
time as a parameter with `free=["t_exp"]` and the redshift with `free=["redshift"]`.

## Empirical shapes

| name or factory | parameters | device | origin |
|---|---|---|---|
| `bazin` | amplitude, t0, tau_rise, tau_fall | CPU | Bazin et al. 2009 |
| `flare` | amplitude, rise_time, decay_time | CPU | WHISPER |
| `gaussian_rise` | amplitude, t0, sigma_rise, tau_decay | CPU | WHISPER |
| `flare_jax` | log_amp, log_sigma, log_tau, t0 | JAX | WHISPER |

## Phenomenological, per band

Built by `wp.phenomenological_model(name, bands)`; amplitude-like parameters get one copy per band
(`aa_ztfg`, `aa_ztfr`, ...), the shape parameters are shared. Counts are for two bands.

| name | parameters (2 bands) | device | origin (redback name) |
|---|---|---|---|
| `bazin_sne` | 7: aa, bb per band; t0, tau_rise, tau_fall | JAX | `bazin_sne`; Bazin et al. 2009 |
| `villar_sne` | 9: aa, cc per band; t0, tau_rise, tau_fall, gamma, nu | JAX | `villar_sne`; Villar et al. 2019 |
| `smooth_exponential_powerlaw` | 6: a_1 per band; tpeak, alpha_1, alpha_2, smoothing_factor | JAX | same name |
| `exp_rise_powerlaw_decline` | 6: m_peak per band; t0, tau_rise, alpha, t_peak | JAX | same name |

## Kilonovae

All JAX except `two_component_kilonova`, which calls redback on the CPU. The first five rows
port redback's `one_component_kilonova_model`, `two_component_kilonova_model`,
`three_component_kilonova_model`, `metzger_kilonova_model` and
`metzger_magnetar_driven_kilonova_model`.

| name or factory | parameters | reference |
|---|---|---|
| `wp.kilonova_model` | mej, vej, kappa, temperature_floor | Villar et al. 2017 |
| `wp.kilonova_two_model` | mej, vej, temperature_floor, kappa for blue and red (8) | Villar et al. 2017 |
| `wp.kilonova_three_model` | the same for blue, purple and red (12) | Villar et al. 2017 |
| `metzger_kilonova` | mej, vej, beta, kappa | Metzger 2017 |
| `magnetar_boosted_kilonova` | mej, vej, beta, kappa, p0, bp, mass_ns, theta_pb, thermalisation_efficiency (9) | Metzger 2017; Metzger & Piro 2014 |
| `two_component_kilonova` | mej, vej, kappa, temperature_floor for 1 and 2, redshift (9) | Villar et al. 2017 |

## Supernova engines

All sixteen are factories `wp.supernova_model(name, bands, z, dl)` and names in `wp.compare`
(`wp.supernova_models()` lists them). Each is redback's model of the same name
(`general_magnetar_driven` is redback's `general_magnetar_driven_supernova`).

| name | parameters | origin; reference |
|---|---|---|
| `arnett` | f_nickel, mej, vej, kappa, kappa_gamma, temperature_floor (6) | Arnett 1982 |
| `type_1a` | the six of `arnett` (6) | Guillochon et al. 2018 |
| `type_1c` | the six of `arnett` and pp (7) | Guillochon et al. 2018 |
| `basic_magnetar_powered`, `slsn` | p0, bp, mass_ns, theta_pb, mej, vej, kappa, kappa_gamma, temperature_floor (9) | Nicholl et al. 2017 |
| `magnetar_nickel` | f_nickel and the nine above (10) | Guillochon et al. 2018 |
| `general_magnetar_slsn` | l0, tsd, nn, mej, vej, kappa, kappa_gamma, temperature_floor (8) | redback |
| `general_magnetar_driven` | l0, tau_sd, nn, f_nickel, mej, E_sn, kappa, kappa_gamma, temperature_floor (9) | Sarin et al. 2022; Omand & Sarin 2024 |
| `csm_interaction` | mej, csm_mass, vej, eta, rho, r0, kappa, temperature_floor (8) | Chatzopoulos et al. 2013; Villar et al. 2017 |
| `csm_shock_and_arnett` | mej, f_nickel, csm_mass, v_min, beta, kappa, shell_radius, shell_width_ratio, kappa_gamma, temperature_floor (10) | Margalit et al. 2022; Arnett 1982 |
| `shock_cooling` | log10_mass, log10_radius, log10_energy, nn, delta (5) | Piro 2021 |
| `shock_cooling_and_arnett` | the five above and the six of `arnett` (11) | Piro 2021; Arnett 1982 |
| `shocked_cocoon` | mej, vej, eta, tshock, shocked_fraction, cos_theta_cocoon, kappa (7) | Piro & Kollmeier 2018 |
| `sn_exponential_powerlaw` | lbol_0, alpha_1, alpha_2, tpeak_d, mej, vej, kappa, kappa_gamma, temperature_floor (9) | Guillochon et al. 2018 |
| `sn_fallback` | logl1, tr, mej, vej, kappa, kappa_gamma, temperature_floor (7) | redback |
| `sn_nickel_fallback` | logl1, tr, mej, f_nickel, vej, kappa, kappa_gamma, temperature_floor (8) | redback |

## Tidal disruption events

Each name works in `wp.compare`; the factory is `wp.<name>_model` (`wp.tde_model` for `tde`).
All JAX except `tide`, which calls the TiDE library (installed separately) on the CPU.

| name | parameters | origin; reference |
|---|---|---|
| `tde_analytical` | l0, t_0_turn, mej, vej, kappa, kappa_gamma, temperature_floor | redback `tde_analytical` |
| `tde` | peak_time, sigma_t, mbh_6, stellar_mass, eta, alpha, beta | redback `gaussianrise_cooling_envelope`; Sarin & Metzger 2024 |
| `tde_mosfit` | bhmass, starmass, b, efficiency, Tviscous, Rph0, lphoto | MOSFiT `tde`; Guillochon et al. 2018 |
| `tde_fallback` | mbh6, mstar, tvisc, bb, eta, rph0, lphoto | redback `tde_fallback`, MOSFiT engine; Mockler et al. 2019 |
| `tde_stream_stream` | mbh_6, mstar, sigma_t, peak_time | redback `stream_stream_tde`; Piran et al. 2015; Ryu et al. 2020 |
| `tide` | bh_M6, star_mstar, bh_eta, fout, fv | TiDE; Kovacs-Stermeczky & Vinko 2023 |

`tde_mosfit` and `tde_fallback` follow MOSFiT (Guillochon et al. 2018, ApJS 236, 6).

## AGN transients

| name | parameters | device | origin |
|---|---|---|---|
| `mck19` | v_kick, M_smbh, M_bh, r_bh, redshift | CPU | McKernan et al. 2019; implementation of Darc 2025 |

`mck19` is the optical flare of a binary-black-hole merger in an AGN disc (a kicked, shocked
hotspot). More **electromagnetic counterparts of binary-black-hole mergers in AGN discs** are the
next models to be added.

## Using any redback model

`wp.redback_model(name, bands, redshift=z)` wraps any photometric model of redback's catalogue as a
WHISPER model, with redback's own parameter names and prior. Here it is next to WHISPER's JAX port
of the same model:

```python
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
import whisper_cbpf as wp

bands, z = ["ztfg", "ztfr"], 0.05
rb = wp.redback_model("arnett", bands, redshift=z)        # redback itself, CPU
dl = float(wp.luminosity_distance_cm(z))
jx = wp.supernova_model("arnett", bands, z, dl)           # WHISPER's JAX port
print(rb.name, rb.parameters == jx.parameters)

params = {"f_nickel": 0.1, "mej": 2.0, "vej": 5000.0, "kappa": 0.1,
          "kappa_gamma": 0.1, "temperature_floor": 3000.0}
t = np.array([5.0, 10.0, 20.0, 40.0])                     # days since explosion
for m in (rb, jx):
    mag = -2.5 * np.log10(m.predict(params, t, ["ztfg"] * 4) / 3631)
    print(m.name, mag.round(3))
```

```text
arnett_redback True
arnett_redback [21.682 20.449 19.607 19.887]
arnett_jax [21.682 20.449 19.607 19.887]
```

```{figure} /_static/figures/model_catalogue_arnett.png
The same parameters through redback and through WHISPER's JAX port.
```

`wp.register_redback` does the same and registers the model, so it fits by name:

```python
ce = wp.register_redback("cooling_envelope", bands, redshift=z, overwrite=True)
print(ce.name, ce.parameters)
```

```text
cooling_envelope_redback ['mbh_6', 'stellar_mass', 'eta', 'alpha', 'beta']
```

redback models take times in days since their own t = 0: shift the light curve first with
`lc.set_explosion_date(mjd)`, then `wp.fit(lc, "cooling_envelope_redback", sampler="nested")`.

**Which version to choose.** The JAX version evaluates a whole ensemble of parameter sets in one
call on a GPU and supports gradient samplers (NUTS): use it for large samples, survey streams and
expensive models. The redback version opens the full redback catalogue (afterglows, other kilonova
and shock-cooling prescriptions, extinction wrappers, ...) to WHISPER's CPU samplers and model
comparison: use it for any model WHISPER has not ported.

**Next:** bind a model to your data and set its priors in {doc}`models`.
