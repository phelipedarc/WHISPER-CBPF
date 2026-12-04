"""Build docs/tutorials/at2017gfo_kilonova.ipynb from examples/at2017gfo_quickstart.ipynb.

The data cell, the text and the last corner plot change. Execute it once and keep its outputs:
    python docs/_scripts/build_kilonova_tutorial.py
"""
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]
nb = nbformat.read(ROOT / "examples" / "at2017gfo_quickstart.ipynb", as_version=4)
for cell in nb.cells:
    cell.outputs = [] if cell.cell_type == "code" else None
    if cell.cell_type == "code":
        cell.execution_count = None
    else:
        del cell["outputs"]


def edit(old, new):
    hits = [c for c in nb.cells if old in c.source]
    assert len(hits) == 1, old
    hits[0].source = hits[0].source.replace(old, new)


edit("# Whisper — quick-start: AT2017GFO with a *custom* model", "# Kilonova tutorial: AT2017gfo with a custom model")
DATA_CELL = """csv = next(p for p in [Path("at2017gfo.csv"), Path("../../tests/data/at2017gfo.csv")]
           if p.exists())

lc = wp.load_lightcurve(csv, redshift=0.0098)
print(lc)
print("n_bands:", len(lc.bands), "| data_mode:", lc.data_mode,
      "| redshift_known:", lc.redshift_known)"""
hits = [c for c in nb.cells if c.cell_type == "code" and "at2017gfo.csv" in c.source]
assert len(hits) == 1
hits[0].source = DATA_CELL
edit("in NGC 4993 at redshift **z ≈ 0.0098**.",
     "in NGC 4993 at redshift **z ≈ 0.0098**. Download the light curve,\n"
     "[at2017gfo.csv](https://raw.githubusercontent.com/phelipedarc/WHISPER-CBPF/main/"
     "tests/data/at2017gfo.csv), next to the notebook.")
edit('res = wp.fit_ABC(r, "stretched_exp", n_simulations=60000, quantile=0.01, n_jobs=1, seed=0)',
     'res = wp.fit_ABC(r, "stretched_exp", n_simulations=60000, quantile=0.01,\n'
     '                 n_jobs=1, seed=0)')
edit("""res_flare = wp.fit_ABC(r, "flare", prior=flare_prior, n_simulations=60000, quantile=0.01,
                       n_jobs=1, seed=0)""",
     """res_flare = wp.fit_ABC(r, "flare", prior=flare_prior, n_simulations=60000,
                       quantile=0.01, n_jobs=1, seed=0)""")
edit('''import corner
corner.corner(res_snpe.samples[res_snpe.parameters].to_numpy(),
              labels=res_snpe.parameters, show_titles=True)
plt.show()''', '''wp.plot_corner([res, res_snpe], labels=["ABC", "SNPE"])
plt.show()''')
edit("- Full docs: `docs/TUTORIAL.md`, `docs/API_REFERENCE.md`.",
     "- Full docs: {doc}`../inference`, {doc}`../samplers`, {doc}`../api`.")
edit("""Whisper runs standalone — its data handling, samplers, likelihoods and plots are its own. Physical
models + priors can *optionally* be plugged in from the external **redback** package, but nothing here
needs it.""",
     """WHISPER's data handling, samplers, likelihoods and plots are its own. Its physical transient
models come from [redback](https://github.com/nikhil-sarin/redback)
([Sarin et al. 2024, MNRAS 531, 1203](https://arxiv.org/abs/2308.12806)); this tutorial uses
a model of your own instead, so it needs neither redback nor a GPU.""")
edit("normalizes band\nnames", "normalises band\nnames")
edit("Register it once and it\nworks with **every** sampler.",
     "Register it once and it\nworks with every sampler.")
CELL_FIT_PLOT = """# posterior predictive check: median curve, 68 and 95 % bands, magnitude and flux
wp.plot_ppc(res, r, model="stretched_exp", quantity="both")
plt.show()"""
hits = [c for c in nb.cells if c.cell_type == "code" and "get_model(\"stretched_exp\")" in c.source]
assert len(hits) == 1
hits[0].source = CELL_FIT_PLOT
edit("SNPE**. See `docs/API_REFERENCE.md`.", "SNPE**. See {doc}`../api`.")
edit("""- Rank several models in one call with `wp.compare`, which also finds each fit's likelihood
  peak and checks its convergence (`notebooks/08_metrics_and_comparison.ipynb`).
- Start from an LSST or ZTF alert: `notebooks/11_lsst_alert_quickstart.ipynb`.""",
     """- Rank several models in one call with `wp.compare`, which also finds each fit's likelihood
  peak and reports its convergence: {doc}`../comparison`.
- Start from a ZTF or LSST alert, an ECSV table or your own arrays: {doc}`../light_curves`.""")
edit("- Bring physical models + priors from the optional redback `[models]` extra.",
     "- Use WHISPER's physical models (JAX, CPU or GPU) or any redback model through\n"
     "  `wp.redback_model` (the `[models]` extra): {doc}`../models`, {doc}`tde_otter`.")
edit("A Whisper model is just", "A WHISPER model is just")
edit("question Whisper is built for", "question WHISPER is built for")
edit('print("samplers:", wp.list_samplers())\nprint("built-in models:", wp.list_models())',
     'from textwrap import fill\nprint(fill("samplers: " + ", ".join(wp.list_samplers()), 88))\n'
     'print(fill("built-in models: " + ", ".join(wp.list_models()), 88))')
edit('print("models now:", wp.list_models())',
     'print(fill("models now: " + ", ".join(wp.list_models()), 88))')
edit("Report layout: apparent magnitude **and** flux density, all bands overlaid.",
     "Offset layout: the eight best-known optical and near-infrared bands (the light curve has\n"
     "29), each shifted by a constant so none overlaps, coloured blue to red by wavelength.\n"
     "`layout=\"report\"` shows magnitude and flux density with the bands overlaid.")
edit('wp.plot_light_curve(lc, layout="report")',
     'main = ["u", "g", "r", "i", "z", "J", "H", "Ks"]\n'
     'wp.plot_light_curve(lc.select_bands(main), layout="offset")')
edit("`[sbi]` extra (`pip install 'whisper-cbpf[sbi]'`)", "`[sbi]` extra (see {doc}`../installation`)")
edit("### Plot the fit (best-fit + posterior draws)",
     "### Plot the fit\n\n`wp.plot_ppc` draws the posterior predictive: the median curve with its 68 and 95 %\n"
     "bands over the data, in magnitude and flux density, and each parameter's median with its\n"
     "68 % interval.")
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
out = ROOT / "docs" / "tutorials" / "at2017gfo_kilonova.ipynb"
nbformat.write(nb, out)
print("written", out)
