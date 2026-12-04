"""Run the example of docs/samplers.md and draw its figure.

Fits AT 2018dyb (OTTER) with tde_analytical twice (emcee_jax on the GPU, nested on 48 CPU
cores, nlive=1500), prints what the page shows, and writes docs/_static/figures/samplers_corner.png.
Takes about 25 minutes (nested is most of it):
    JAX_ENABLE_X64=1 python docs/_scripts/fig_samplers.py
"""
import os
os.environ.setdefault("JAX_ENABLE_X64", "1")
import sys
import tempfile
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np

import whisper_cbpf as wp

DOCS = Path(__file__).resolve().parents[1]
DATA = DOCS / "tutorials" / "data" / "2018dyb.ecsv"
OUT = DOCS / "_static" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = Path(tempfile.gettempdir())   # fits are kept here; --plot-only redraws from them


def plot(res_emcee, res_nested):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        axes = wp.plot_corner([res_emcee, res_nested],
                              labels=["emcee_jax (GPU)", "nested (CPU)"])
        np.ravel(axes)[0].figure.savefig(OUT / "samplers_corner.png", dpi=130,
                                         bbox_inches="tight")
    print("wrote", OUT / "samplers_corner.png")


def main():
    if "--plot-only" in sys.argv:
        plot(wp.load_result(str(CACHE / "samplers_emcee.npz")),
             wp.load_result(str(CACHE / "samplers_nested.npz")))
        return
    lc = wp.load_lightcurve(str(DATA))
    det = lc.where(upper_limit=False)
    z = float(lc.redshift)
    d_L = float(wp.luminosity_distance_cm(z))
    t_exp_prior = wp.Prior({"t_exp": wp.default_t_exp_prior(lc)})
    m = wp.tde_analytical_model(lc.bands, z, d_L, name="tde_analytical",
                                free=["t_exp"], t_exp_days=float(det.time.min()),
                                prior=t_exp_prior)
    prior = wp.Prior({**m.default_prior.distributions,
                      "temperature_floor": wp.LogUniform(1e3, 1e5),
                      "sigma": wp.LogUniform(1e-3, 2.0)})
    fit_kw = dict(prior=prior, likelihood="gaussian_scatter", space="magnitude", seed=0)

    if "--reuse-emcee" in sys.argv:          # nested only, emcee from the cache
        res_emcee = wp.load_result(str(CACHE / "samplers_emcee.npz"))
    else:
        res_emcee = run_emcee(det, m, fit_kw)

    t = time.time()
    res_nested = wp.fit(det, m, sampler="nested", nlive=1500, n_jobs=48, **fit_kw)
    print("seconds:", round(time.time() - t))
    print(res_nested.info["log_evidence"], res_nested.info["log_evidence_err"])
    res_nested.save(str(CACHE / "samplers_nested.npz"), overwrite=True)

    plot(res_emcee, res_nested)


def run_emcee(det, m, fit_kw):
    t = time.time()
    res_emcee = wp.fit(det, m, sampler="emcee_jax", until_converged=True, **fit_kw)
    print("seconds:", round(time.time() - t))
    print(res_emcee.diagnostics().passed)
    res_emcee.save(str(CACHE / "samplers_emcee.npz"), overwrite=True)
    return res_emcee


# nested with n_jobs > 1 starts worker processes by spawning: a script needs this guard.
if __name__ == "__main__":
    main()
