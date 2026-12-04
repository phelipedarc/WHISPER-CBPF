"""Figures of docs/plotting.md: WHISPER's plots on AT 2018dyb (OTTER), tde_analytical and arnett.

Compares the two models with wp.compare and emcee_jax (GPU, about a minute each), one more tde_analytical posterior with
fit_batch for the corner overlay, then draws the three figures of the page into docs/_static/figures/plotting_*.png.
The fits are cached in the system temporary folder, so a second run only redraws. Run from anywhere:
    JAX_ENABLE_X64=1 python docs/_scripts/fig_plotting.py
"""
import logging
import os
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import whisper_cbpf as wp

DOCS = Path(__file__).resolve().parents[1]
OUT = DOCS / "_static" / "figures"
CACHE = Path(tempfile.gettempdir()) / "whisper_docs_fig_plotting"
DPI = 130
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(exist_ok=True)

lc = wp.load_lightcurve(DOCS / "tutorials" / "data" / "2018dyb.ecsv")
det = lc.where(upper_limit=False)
z = float(lc.redshift)
dl = float(wp.luminosity_distance_cm(z))
t_ref = float(det.time.min())
window = wp.default_t_exp_prior(lc)
fit_kw = dict(likelihood="gaussian_scatter", space="magnitude")

m = wp.tde_analytical_model(lc.bands, z, dl, name="tde_analytical", free=["t_exp"], t_exp_days=t_ref,
                            prior=wp.Prior({"t_exp": window,
                                            "temperature_floor": wp.LogUniform(1e3, 1e5)}))
m2 = wp.supernova_model("arnett", lc.bands, z, dl, name="arnett", free=["t_exp"], t_exp_days=t_ref,
                        times=np.asarray(lc.time, float), max_phase_days=1000,
                        prior=wp.Prior({"t_exp": window}))


def with_sigma(model):
    return wp.Prior({**model.default_prior.distributions, "sigma": wp.LogUniform(1e-3, 2.0)})


def cached(name, make):
    path = CACHE / f"{name}.npz"
    if path.exists():
        return wp.load_result(path)
    res = make()
    res.save(path, overwrite=True)
    return res


cmp = wp.compare(det, [m, m2], sampler="emcee_jax", until_converged=True, seed=0,
                 prior={"sigma": wp.LogUniform(1e-3, 2.0)},   # one sigma prior for both
                 evidence_check=False, cache_dir=CACHE / "compare_sigma", **fit_kw)
print(cmp.table[["model", "n_params", "bic", "delta", "weight", "grade", "converged"]])
res = cmp.results["tde_analytical"]
res_b = cached("tde_analytical_batch", lambda: wp.fit_batch(
    [det], m, prior=with_sigma(m), nsteps=20000, burnin=5000, thin=10, seed=1, **fit_kw)[0])


def save(name, ticks=None):
    if ticks:                                   # fewer time ticks: MJD labels are wide
        for ax in plt.gcf().axes:
            if ax.get_xlabel().startswith("time"):
                ax.xaxis.set_major_locator(MaxNLocator(ticks))
    plt.savefig(OUT / f"plotting_{name}.png", dpi=DPI, bbox_inches="tight")
    plt.close("all")


# 2. posterior predictive check, magnitudes and flux, with the parameter box
wp.plot_ppc(res, det, model=m, layout="offset", quantity="both")
save("ppc_both", ticks=4)

# 3. two posteriors of the same model overlaid
wp.plot_corner([res, res_b], labels=["emcee_jax", "fit_batch"],
               parameters=["l0", "t_0_turn", "mej", "vej", "sigma"])
save("corner")

# 5. every model of the comparison over the data, with residuals
wp.plot_models(cmp, det, bands=["sdssg", "sdssu"])
fig = plt.gcf()
top = fig.axes[0]
top.set_ylabel("magnitude (AB)")               # shorter: it shares its column with "residual"
handles, labels = top.get_legend_handles_labels()
top.get_legend().remove()
fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0), frameon=False,
           prop=top.title.get_fontproperties())
fig.align_ylabels()
save("models", ticks=4)
