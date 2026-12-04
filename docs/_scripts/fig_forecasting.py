"""Run the examples of docs/forecasting.md and draw its figure.

AT 2018dyb (OTTER): compare tde_analytical and arnett by name (emcee_jax until converged),
forecast the 90 days after the last observation, and find where one new observation separates
the two models. Writes docs/_static/figures/forecasting_both.png. Run from the repository root:
    JAX_ENABLE_X64=1 python docs/_scripts/fig_forecasting.py
"""
import os
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "1")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import whisper_cbpf as wp
from whisper_cbpf.plotting import PLOT_STYLE

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "_static" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "docs" / "tutorials" / "data" / "2018dyb.ecsv"
pd.set_option("display.width", 120)

# --- page: 1. the comparison -----------------------------------------------------------------
lc = wp.load_lightcurve(str(DATA))
det = lc.where(upper_limit=False)
z = float(lc.redshift)
dl = float(wp.luminosity_distance_cm(z))
kw = dict(t_exp_days=float(det.time.min()), free=["t_exp"],
          prior=wp.Prior({"t_exp": wp.default_t_exp_prior(lc)}))
tde = wp.tde_analytical_model(lc.bands, z, dl, name="tde_analytical", **kw)
sn = wp.supernova_model("arnett", lc.bands, z, dl, name="arnett",
                        max_phase_days=1000, **kw)     # room for the forecast
prior = {
    "sigma": wp.LogUniform(1e-3, 2.0),
    "tde_analytical": wp.Prior({**tde.default_prior.distributions,
                                "temperature_floor": wp.LogUniform(1e3, 1e5)}),
    "arnett": wp.Prior({**sn.default_prior.distributions,
                        "kappa": wp.LogUniform(0.005, 1.0)}),
}
cmp = wp.compare(det, [tde, sn], sampler="emcee_jax", likelihood="gaussian_scatter",
                 space="magnitude", prior=prior, until_converged=True)
print(cmp.table[["model", "bic", "delta", "converged"]])

# --- page: 2. forecast -----------------------------------------------------------------------
t_last = float(det.time.max())
times = np.linspace(t_last, t_last + 90, 46)       # every 2 days
bands = ["sdssu", "sdssg"]

fc = cmp.forecast(times, bands, survey_depth=20.5)
fc_tde = fc[fc["model"] == "tde_analytical"]
cols = ["time", "band", "mean_mag", "sd_mag", "q2.5", "q97.5"]
print(fc_tde[cols].iloc[[0, 1, 90, 91]].round(2))      # first and last epoch
ax = wp.plot_forecast(fc_tde, lc=det, window=90)       # 90 days before and after
plt.close("all")
print("frac_too_faint max per model:", fc.groupby("model")["frac_too_faint"].max().to_dict())

# --- page: 3. discriminate -------------------------------------------------------------------
d = cmp.discriminate(times, bands, survey_depth=20.5)
cols = ["time", "band", "mean_a", "mean_b", "D", "observable"]
print(d.sort_values("D", ascending=False)[cols].head(3).round(2))
best = d.attrs["best"]          # the observable cell with the largest D
print(round(best["time"], 1), best["band"], round(best["D"], 1))
print("model_a/model_b:", d["model_a"].iloc[0], d["model_b"].iloc[0])

# figure: both models side by side, same axes
with matplotlib.rc_context(PLOT_STYLE):                # WHISPER's own plot style
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, name in zip(axes, ["tde_analytical", "arnett"]):
        wp.plot_forecast(fc[fc["model"] == name], ax=ax, lc=det, window=90)
        ax.set_title(name)
    axes[0].get_legend().remove()                       # one key is enough
    axes[1].set_ylabel("")
    fig.tight_layout()
fig.savefig(OUT / "forecasting_both.png", dpi=130, bbox_inches="tight")
plt.close("all")
print("wrote", OUT / "forecasting_both.png")
