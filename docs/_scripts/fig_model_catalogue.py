"""Figure of docs/model_catalogue.md: redback's arnett and WHISPER's JAX arnett, same parameters.

Run from the repository root, with float64 and the [gpu,models] extras (a few seconds on a CPU):

    JAX_ENABLE_X64=1 python docs/_scripts/fig_model_catalogue.py

Writes docs/_static/figures/model_catalogue_arnett.png.
"""
import os

os.environ.setdefault("JAX_ENABLE_X64", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import whisper_cbpf as wp

OUT = os.path.join(os.path.dirname(__file__), "..", "_static", "figures")
os.makedirs(OUT, exist_ok=True)

# --- the page code, unchanged ------------------------------------------------
bands, z = ["ztfg", "ztfr"], 0.05
rb = wp.redback_model("arnett", bands, redshift=z)        # redback itself, CPU
dl = float(wp.luminosity_distance_cm(z))
jx = wp.supernova_model("arnett", bands, z, dl)           # WHISPER's JAX port
params = {"f_nickel": 0.1, "mej": 2.0, "vej": 5000.0, "kappa": 0.1,
          "kappa_gamma": 0.1, "temperature_floor": 3000.0}

# --- the figure, in WHISPER's plot style and band colours -------------------
from whisper_cbpf.plotting import PLOT_STYLE, _band_colors

t = np.linspace(1.0, 80.0, 160)
colours = _band_colors(bands)
with matplotlib.rc_context(PLOT_STYLE):
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for band in bands:
        mag_rb = -2.5 * np.log10(rb.predict(params, t, [band] * t.size) / 3631.0)
        mag_jx = -2.5 * np.log10(jx.predict(params, t, [band] * t.size) / 3631.0)
        ax.plot(t, mag_rb, color=colours[band], lw=5.0, alpha=0.35,
                label=f"{band}, redback (CPU)")
        ax.plot(t, mag_jx, color=colours[band], lw=1.8, ls="--",
                label=f"{band}, WHISPER JAX")
    ax.invert_yaxis()
    ax.set_xlabel("days since explosion")
    ax.set_ylabel("apparent magnitude (AB)")
    ax.set_title(r"arnett at $z = 0.05$, same parameters")
    ax.legend(loc="lower center")
    fig.savefig(os.path.join(OUT, "model_catalogue_arnett.png"), dpi=150, bbox_inches="tight")
plt.close(fig)
