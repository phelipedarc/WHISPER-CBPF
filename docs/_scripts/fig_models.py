"""Figure of docs/models.md. Run from the repository root:

    JAX_ENABLE_X64=1 python docs/_scripts/fig_models.py

AT 2018dyb's g band with the tde_analytical model evaluated at the posterior medians of the
OTTER tutorial's emcee_jax fit (no fit is run here).
"""
import os
os.environ.setdefault("JAX_ENABLE_X64", "1")
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import whisper_cbpf as wp

OUT = "docs/_static/figures"

lc = wp.load_lightcurve("docs/tutorials/data/2018dyb.ecsv")
z = lc.redshift
dl = float(wp.luminosity_distance_cm(z))
t_first = float(lc.where(upper_limit=False).time.min())
m = wp.tde_analytical_model(lc.bands, z, dl, free=["t_exp"], t_exp_days=t_first,
                            prior=wp.Prior({"t_exp": wp.default_t_exp_prior(lc)}))
params = {"l0": 5.45e54, "t_0_turn": 33.0, "mej": 0.68, "vej": 2530.0, "kappa": 0.36,
          "kappa_gamma": 0.093, "temperature_floor": 1.4e4, "t_exp": 58290.8}

g = lc.select_bands("sdssg")
ax, = wp.plot_light_curve(g, layout="offset", offset=0, figsize=(7, 4.2),
                          title="AT 2018dyb, g band, with tde_analytical")
mjd = np.linspace(58291.0, 58420.0, 400)
flux = m.predict(params, mjd, ["sdssg"] * len(mjd))
ax.plot(mjd, -2.5 * np.log10(flux / 3631.0), color="k", lw=1.8, zorder=0)
ax.set_ylim(19.0, 14.0)
x_arrow = 58298.5
y_arrow = float(-2.5 * np.log10(m.predict(params, [x_arrow], ["sdssg"])[0] / 3631.0))
ax.annotate("model: tde_analytical", xy=(x_arrow, y_arrow), xytext=(58315.0, 18.3),
            arrowprops=dict(arrowstyle="->", lw=1.0))
fig = ax.figure
fig.savefig(f"{OUT}/models_tde_predict.png", dpi=130, bbox_inches="tight")
plt.close(fig)
