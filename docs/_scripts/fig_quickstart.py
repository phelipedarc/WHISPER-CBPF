"""Figure and printed output of docs/quickstart.md: a flare fit to the AT2017gfo g band.

Writes docs/_static/figures/quickstart_ppc.png. Run from the repository root, on a CPU:
    JAX_ENABLE_X64=1 python docs/_scripts/fig_quickstart.py
It also prints the outputs shown on the page.
"""
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import whisper_cbpf as wp

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "_static" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# The code of the page, step by step.
lc = wp.load_lightcurve(ROOT / "tests" / "data" / "at2017gfo.csv", redshift=0.0098)
lc = lc.select_bands(["g"]).set_explosion_date(57982.529)
lc = lc.select_time_window(0.0, 10.0)
print(lc.n_points)

prior = wp.Prior({"amplitude":  wp.LogUniform(1e-5, 1e-1),
                  "rise_time":  wp.LogUniform(0.01, 5.0),
                  "decay_time": wp.LogUniform(0.1, 20.0),
                  "sigma":      wp.LogUniform(1e-3, 1.0)})
res = wp.fit(lc, "flare", sampler="mcmc", prior=prior, likelihood="gaussian_scatter",
             space="magnitude", seed=0)

import pandas as pd
print(pd.DataFrame(res.summary).T)
print(res.diagnostics())

axes = wp.plot_ppc(res, lc, model="flare", title="AT2017gfo, g band: flare fit",
                   figsize=(10, 4.5))
fig = np.ravel(axes)[0].figure
fig.savefig(OUT / "quickstart_ppc.png", dpi=130, bbox_inches="tight")
plt.close(fig)

