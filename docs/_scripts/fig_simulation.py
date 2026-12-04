"""Figures and printed output of docs/simulation.md (the simulated TDE).

Run from the repository root, with float64 and one GPU (about one minute):

    JAX_ENABLE_X64=1 CUDA_VISIBLE_DEVICES=0 python docs/_scripts/fig_simulation.py

Writes docs/_static/figures/simulation_ppc.png and simulation_corner.png.
"""
import os

os.environ.setdefault("JAX_ENABLE_X64", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import whisper_cbpf as wp

OUT = os.path.join(os.path.dirname(__file__), "..", "_static", "figures")
os.makedirs(OUT, exist_ok=True)

# --- the page code, unchanged ------------------------------------------------
z = 0.1
dl = float(wp.luminosity_distance_cm(z))    # luminosity distance in cm
bands = ["ztfg", "ztfr"]
t_exp = 60000.0                             # true disruption time (MJD)
truth = {"l0": 5e54, "t_0_turn": 30.0, "mej": 0.7, "vej": 2500.0,
         "kappa": 0.3, "kappa_gamma": 0.1, "temperature_floor": 1.4e4}
sim = wp.tde_analytical_model(bands, z, dl, t_exp_days=t_exp)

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
# --- end of the page code ----------------------------------------------------
plt.gcf().savefig(os.path.join(OUT, "simulation_ppc.png"), dpi=130, bbox_inches="tight")
plt.close("all")

axes = wp.plot_corner([res], truths=truth, ml_table=False,
                      parameters=["l0", "t_0_turn", "vej", "temperature_floor", "t_exp"])
for ax in np.ravel(axes)[0].figure.axes:              # no "+6e4" offset text over the panels
    try:
        ax.ticklabel_format(useOffset=False)
    except AttributeError:
        pass
fig = np.ravel(axes)[0].figure
for ax in fig.axes:                                   # legend into the empty upper triangle
    if ax.get_label() == "corner key":
        ax.set_position([0.55, 0.6, 0.4, 0.35])
np.ravel(axes)[0].figure.savefig(os.path.join(OUT, "simulation_corner.png"), dpi=130,
                                 bbox_inches="tight")
plt.close("all")
