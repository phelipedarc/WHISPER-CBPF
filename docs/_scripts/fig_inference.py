"""Run the example of docs/inference.md and draw its figure.

Fits AT 2018dyb (OTTER) with tde_analytical on emcee_jax, prints what the page shows, and writes
docs/_static/figures/inference_ppc.png. Needs a GPU (or set CUDA_VISIBLE_DEVICES= for the CPU):
    JAX_ENABLE_X64=1 python docs/_scripts/fig_inference.py
"""
import os
os.environ.setdefault("JAX_ENABLE_X64", "1")
import tempfile
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

import whisper_cbpf as wp

DOCS = Path(__file__).resolve().parents[1]
DATA = DOCS / "tutorials" / "data" / "2018dyb.ecsv"
OUT = DOCS / "_static" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# 1. data
lc = wp.load_lightcurve(str(DATA))
det = lc.where(upper_limit=False)
print(lc.name, lc.redshift, len(det), lc.bands)

# 2. model
z = float(lc.redshift)
d_L = float(wp.luminosity_distance_cm(z))
t_exp_prior = wp.Prior({"t_exp": wp.default_t_exp_prior(lc)})
m = wp.tde_analytical_model(lc.bands, z, d_L, name="tde_analytical",
                            free=["t_exp"], t_exp_days=float(det.time.min()),
                            prior=t_exp_prior)

print(m.default_prior.distributions["temperature_floor"])

# 3. prior
prior = wp.Prior({**m.default_prior.distributions,
                  "temperature_floor": wp.LogUniform(1e3, 1e5),
                  "sigma": wp.LogUniform(1e-3, 2.0)})

# 4. fit
t = time.time()
res = wp.fit(det, m, sampler="emcee_jax", prior=prior,
             likelihood="gaussian_scatter", space="magnitude",
             until_converged=True, seed=0)
print(f"wall time: {time.time() - t:.0f} s")

# 5. read, check, save, reload
pd.set_option("display.float_format", "{:.6g}".format)
print(pd.DataFrame(res.summary).T[["median", "ci16", "ci84"]])
print(res.info["convergence_verdict"])
rep = res.diagnostics()
print("passed:", rep.passed)
for row in rep.rows:
    print(f"{row.check:<46} {row.value:>9.4g}  {'pass' if row.passed else 'FAIL'}")
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "2018dyb_tde_analytical.npz")
    res.save(path, overwrite=True)
    res = wp.load_result(path)

# figure
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    axes = wp.plot_ppc(res, det, model=m, n_draws=200)
np.ravel(axes)[0].figure.savefig(OUT / "inference_ppc.png", dpi=130, bbox_inches="tight")
print("wrote", OUT / "inference_ppc.png")
