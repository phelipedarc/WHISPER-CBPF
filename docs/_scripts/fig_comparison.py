"""Run the examples of docs/comparison.md and draw its figures.

AT 2018dyb (OTTER): tde_analytical against arnett, both by name, emcee_jax until converged,
gaussian_scatter in magnitudes with a sigma prior for every model. Prints the outputs the page
shows and writes docs/_static/figures/comparison_{ranking,models}.png. Run from the repository
root (one GPU: a few minutes; the CPU works, slower):
    JAX_ENABLE_X64=1 python docs/_scripts/fig_comparison.py
"""
import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "1")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import whisper_cbpf as wp

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "_static" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "docs" / "tutorials" / "data" / "2018dyb.ecsv"
pd.set_option("display.width", 120)

# --- page: 1. models by name ----------------------------------------------------------------
lc = wp.load_lightcurve(str(DATA))
det = lc.where(upper_limit=False)           # magnitude-space fit: detections

prior = {
    "sigma": wp.LogUniform(1e-3, 2.0),       # likelihood scatter, every model
    "tde_analytical": wp.Prior({"temperature_floor": wp.LogUniform(1e3, 1e5)}),
    "arnett": wp.Prior({"kappa": wp.LogUniform(0.005, 1.0)}),
}
t_start = time.time()
cmp = wp.compare(det, ["tde_analytical", "arnett"], sampler="emcee_jax",
                 likelihood="gaussian_scatter", space="magnitude", prior=prior,
                 until_converged=True)
print(f"[compare took {time.time() - t_start:.0f} s]")
cols = ["model", "n_params", "bic", "delta", "weight", "grade", "converged"]
print(cmp.table[cols].round(2))
print(cmp.summary())
print(cmp.winner, list(cmp.results))
for name in cmp.results:
    print(cmp.results[name].diagnostics())

# --- page: 2. figures ------------------------------------------------------------------------
ax = wp.plot_model_comparison(cmp)
ax.figure.savefig(OUT / "comparison_ranking.png", dpi=130, bbox_inches="tight")
plt.close("all")
axes = wp.plot_models(cmp, det, bands=["bessellv", "sdssg"])
axes.flat[0].figure.savefig(OUT / "comparison_models.png", dpi=130, bbox_inches="tight")
plt.close("all")

# --- page: 3. report -------------------------------------------------------------------------
out = Path(tempfile.mkdtemp())
print("report:", cmp.report(out))
cmp.save(out / "cmp", overwrite=True)
print(sorted(p.name for p in (out / "cmp").iterdir())[:10])
