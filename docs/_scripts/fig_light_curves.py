"""Figures of docs/light_curves.md. Run from the repository root:

    JAX_ENABLE_X64=1 python docs/_scripts/fig_light_curves.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import whisper_cbpf as wp

OUT = "docs/_static/figures"

lc = wp.load_lightcurve("docs/tutorials/data/2018dyb.ecsv")
axes = wp.plot_light_curve(lc, layout="offset", title="AT 2018dyb (OTTER), z = 0.018")
fig = np.ravel(axes)[0].figure
fig.savefig(f"{OUT}/light_curves_2018dyb.png", dpi=130, bbox_inches="tight")
plt.close(fig)
