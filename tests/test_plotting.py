import inspect
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

from whisper_cbpf import load_lightcurve, plot_light_curve  # noqa: E402


def test_report_layout(at2017gfo_csv):
    lc = load_lightcurve(at2017gfo_csv, band_lookup=True)
    axes = plot_light_curve(lc, layout="report")
    fig = np.ravel(axes)[0].figure
    assert len(fig.axes) >= 2   # magnitude + flux panels
    assert axes.shape == (2,)
    plt.close(fig)


def test_grid_flux(at2017gfo_csv):
    lc = load_lightcurve(at2017gfo_csv, band_lookup=True)
    axes = plot_light_curve(lc, layout="grid", quantity="flux",
                            bands=["g-band", "r-band", "i-band"])
    assert axes.shape == (1, 3)
    plt.close(np.ravel(axes)[0].figure)


def test_absolute_mag_requires_redshift(at2017gfo_csv):
    lc = load_lightcurve(at2017gfo_csv, band_lookup=True)
    with pytest.raises(ValueError):
        plot_light_curve(lc, layout="grid", quantity="absolute_mag", bands=["g-band"])


def test_absolute_mag_with_redshift(at2017gfo_csv):
    lc = load_lightcurve(at2017gfo_csv, redshift=0.0099, band_lookup=True)
    axes = plot_light_curve(lc, layout="grid", quantity="absolute_mag",
                            bands=["g-band", "r-band"])
    assert axes.shape == (1, 2)
    plt.close(np.ravel(axes)[0].figure)


def test_upper_limit_markers(tmp_path):
    p = tmp_path / "ul.csv"
    p.write_text(
        "time,magnitude,e_magnitude,band,upper_limit\n"
        "1,19.0,0.05,g,False\n"   # detection -> circle
        "2,20.5,0.40,g,False\n"   # SNR < 3  -> up-triangle
        "3,21.0,0.30,g,True\n"    # upper limit -> down-triangle
    )
    lc = load_lightcurve(p)
    assert lc.upper_limit.sum() == 1
    plot_light_curve(lc, layout="report")
    plt.close("all")


# --- plot_corner -------------------------------------------------------------------------------

def _post(rng, names, shift=0.0, n=200):
    import pandas as pd
    return pd.DataFrame({k: rng.normal(0.0 + shift, 1.0, n) for k in names})


def test_plot_corner_overlays_and_legend():
    import numpy as np
    import whisper_cbpf as wp
    rng = np.random.default_rng(0)
    names = ["a", "b", "c"]
    posts = [_post(rng, names, s) for s in (0.0, 0.3, -0.3)]
    axes = wp.plot_corner(posts, labels=["x", "y", "z"], truths={"a": 0, "b": 0, "c": 0},
                          title="t")
    fig = np.ravel(axes)[0].figure
    assert axes.shape == (3, 3)
    assert (axes[2, 0].get_xlabel(), axes[2, 0].get_ylabel()) == ("a", "c")   # row-major, like corner
    assert len(fig.get_axes()) == 10         # 3x3 corner + the key (legend and table) beside it
    key = fig.get_axes()[-1]
    assert [t.get_text() for t in key.get_legend().get_texts()] == ["x", "y", "z"]
    plt.close(fig)


def test_plot_corner_common_params_log_and_errors():
    import numpy as np
    import pandas as pd
    import whisper_cbpf as wp
    rng = np.random.default_rng(0)
    p1 = pd.DataFrame({"a": rng.uniform(1, 9, 100), "b": rng.normal(0, 1, 100)})
    p2 = pd.DataFrame({"a": rng.uniform(1, 9, 100), "c": rng.normal(0, 1, 100)})
    axes = wp.plot_corner([p1, p2], log_params=["a"])   # common param = ["a"], log axis
    assert axes.shape == (1, 1)
    plt.close(np.ravel(axes)[0].figure)
    # array input requires matching parameter names; empty input is an error
    arr = rng.normal(0, 1, (50, 2))
    axes2 = wp.plot_corner([arr], parameters=["a", "b"])
    assert axes2.shape == (2, 2)
    plt.close(np.ravel(axes2)[0].figure)
    with pytest.raises(ValueError):
        wp.plot_corner([])


def _ppc_setup():
    import numpy as np
    from whisper_cbpf import LightCurve, Prior, Uniform, fit_ABC, get_model
    m = get_model("gaussian_rise")
    truth = {"amplitude": 5.0, "t0": 8.0, "sigma_rise": 3.0, "tau_decay": 15.0}
    t = np.linspace(0.1, 30, 40)
    times = np.concatenate([t, t])
    bands = np.array(["g"] * 40 + ["r"] * 40)
    flux = m.predict(truth, times, bands)
    lc = LightCurve(time=times, band=bands, flux=flux + np.random.default_rng(0).normal(0, 0.1, 80),
                    flux_err=np.full_like(flux, 0.1), name="syn")
    prior = Prior({k: Uniform(0.5 * v, 1.5 * v) for k, v in truth.items()})
    res = fit_ABC(lc, "gaussian_rise", prior=prior, n_simulations=2000, quantile=0.05, n_jobs=1, seed=0)
    return lc, res


def test_plot_ppc_single_flux_grid_by_band():
    from whisper_cbpf import plot_ppc
    lc, res = _ppc_setup()
    axes = plot_ppc(res, lc, quantity="flux")           # single fit -> panel per band
    fig = np.ravel(axes)[0].figure
    assert len(fig.axes) >= 2                            # g + r panels
    assert axes.ndim == 2
    plt.close(fig)


def test_plot_ppc_multi_method_magnitude():
    from whisper_cbpf import plot_ppc
    lc, res = _ppc_setup()
    axes = plot_ppc({"a": res, "b": res}, lc, quantity="apparent_mag")   # per-method grid, mag axis
    fig = np.ravel(axes)[0].figure
    assert len(fig.axes) >= 2
    # magnitude panels are inverted (brighter=up): ylim descends
    ax = fig.axes[0]
    assert ax.get_ylim()[0] > ax.get_ylim()[1]
    plt.close(fig)


def test_plot_ppc_panel_by_band_override():
    from whisper_cbpf import plot_ppc
    lc, res = _ppc_setup()
    axes = plot_ppc({"a": res, "b": res}, lc, panel_by="band", quantity="flux")
    fig = np.ravel(axes)[0].figure
    assert len(fig.axes) >= 2
    plt.close(fig)


def _time_axis_label(axes):
    """The time-axis text: the figure's supxlabel (grid layouts), else the bottom panel's xlabel."""
    return np.ravel(axes)[0].figure.get_supxlabel() or np.ravel(axes)[-1].get_xlabel()


def test_light_curve_time_axis_names_the_day_0_the_curve_declares(at2017gfo_csv):
    """Regression: every shifted curve read "days since explosion", including the
    demos' curves whose day 0 is the first detection."""
    lc = load_lightcurve(at2017gfo_csv, band_lookup=True).select_bands(["g-band", "r-band"])
    t_fd = float(lc.time.min())
    for curve, want in [
            (lc, "time [MJD]"),
            (lc.set_explosion_date(57982.529), "days since explosion (MJD 57982.529)"),
            (lc.set_time_reference(t_fd, "first detection"),
             f"days since first detection (MJD {t_fd:.3f})")]:
        for layout in ("report", "grid"):
            axes = plot_light_curve(curve, layout=layout)
            assert _time_axis_label(axes) == want
            plt.close(np.ravel(axes)[0].figure)


def test_ppc_time_axis_names_the_day_0_the_curve_declares():
    from whisper_cbpf import LightCurve, plot_ppc
    lc, res = _ppc_setup()
    t_ref = 60000.0             # the same curve recorded in MJD and shifted back, so the fit applies
    mjd = LightCurve(time=lc.time + t_ref, band=lc.band, flux=lc.flux, flux_err=lc.flux_err,
                     name=lc.name)
    axes = plot_ppc(res, mjd.set_time_reference(t_ref, "first detection"), quantity="flux")
    assert _time_axis_label(axes) == "days since first detection (MJD 60000.000)"
    plt.close(np.ravel(axes)[0].figure)


def test_binding_a_redback_model_leaves_the_session_plot_settings_alone(tmp_path):
    """Regression (bugs.md §4): importing redback turns ``text.usetex`` on for the whole session, so
    on a machine without LaTeX every later plot raised "latex could not be found".

    A fresh interpreter, because redback is imported once per process: after any earlier test has
    imported it, binding a model here could not show the side effect.
    """
    pytest.importorskip("redback")
    import os
    import subprocess
    import sys

    import whisper_cbpf

    root = str(Path(whisper_cbpf.__file__).parents[1])      # the package under test, not an install
    code = "\n".join([
        "import sys",
        f"sys.path.insert(0, {root!r})",
        "import matplotlib",
        "keys = ('text.usetex', 'font.family', 'text.latex.preamble')",
        "before = {k: matplotlib.rcParams[k] for k in keys}",
        "import whisper_cbpf as wp",
        "wp.register_redback('arnett', redshift=0.05)",
        "assert 'redback' in sys.modules",
        "after = {k: matplotlib.rcParams[k] for k in keys}",
        "assert after == before, (before, after)",
    ])
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(tmp_path)},
                         cwd=str(tmp_path), timeout=600)
    assert run.returncode == 0, run.stderr[-2000:]


def test_plot_calibration_multi_and_per_band():
    from whisper_cbpf import plot_calibration
    lc, res = _ppc_setup()
    ax = plot_calibration({"a": res}, lc, n_draws=200)           # overall curve + diagonal
    assert ax.get_xlabel() == "nominal credible level"
    plt.close(ax.figure)
    ax2 = plot_calibration(res, lc, per_band=True, n_draws=200)  # one line per band + overall
    plt.close(ax2.figure)


# --- one figure, drawn once in a notebook ------------------------------------------------------
# Returning the Figure drew every plot twice in Jupyter: once by IPython's displayhook as Out[n], and
# again by the inline backend's post-execute flush of every open pyplot figure.

_PLOT_FUNCTIONS = ["plot_light_curve", "plot_ppc", "plot_calibration", "plot_corner",
                   "plot_forecast", "plot_models", "plot_model_comparison", "plot_widths"]


def _table():
    """A comparison table in the shape wp.compare's has (the columns the ranking plot reads)."""
    import pandas as pd
    return pd.DataFrame({"model": ["arnett", "magnetar", "csm"], "delta": [0.0, 3.1, float("nan")],
                         "weight": [0.83, 0.17, float("nan")], "grade": ["", "positive", ""],
                         "status": ["ok", "ok", "left out"], "left_out_reason": ["", "", "k >= n"]})


def _call_plot(name, csv):
    import whisper_cbpf as wp
    from whisper_cbpf import plotting
    from whisper_cbpf.forecast import forecast
    if name == "plot_light_curve":
        return wp.plot_light_curve(load_lightcurve(csv, band_lookup=True))
    if name == "plot_corner":
        return wp.plot_corner([_post(np.random.default_rng(0), ["a", "b"])])
    if name == "plot_model_comparison":
        return plotting.plot_model_comparison(_table())
    lc, res = _ppc_setup()
    if name == "plot_ppc":
        return wp.plot_ppc(res, lc, quantity="flux")
    if name == "plot_forecast":
        return plotting.plot_forecast(forecast(res, np.linspace(30, 40, 6), ["g", "r"], lc=lc))
    if name == "plot_models":
        return plotting.plot_models({"a": res}, lc)
    if name == "plot_widths":
        return plotting.plot_widths(res)
    return wp.plot_calibration(res, lc, n_draws=200)


@pytest.mark.parametrize("name", _PLOT_FUNCTIONS)
def test_plot_returns_axes_of_one_open_figure_and_never_shows(name, at2017gfo_csv, monkeypatch):
    shows = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: shows.append(1))
    before = set(plt.get_fignums())
    out = _call_plot(name, at2017gfo_csv)
    new = set(plt.get_fignums()) - before
    assert len(new) == 1                       # one figure, left open in pyplot
    assert not shows                           # the library never calls plt.show()

    axes = np.ravel(out)
    assert all(isinstance(ax, Axes) for ax in axes)
    assert {ax.figure.number for ax in axes} == new

    # The IPython half needs IPython; the guards above run without it (CI installs only [dev]).
    pytest.importorskip("IPython")
    from types import SimpleNamespace

    from IPython.core.formatters import DisplayFormatter
    from IPython.core.pylabtools import select_figure_formats

    shell = SimpleNamespace(display_formatter=DisplayFormatter())
    select_figure_formats(shell, {"png"})      # the PNG formatter `%matplotlib inline` registers
    data, _ = shell.display_formatter.format(out)
    assert "image/png" not in data             # so Out[n] is text; the flush draws the one image
    plt.close("all")


def test_bare_call_in_a_notebook_draws_one_image(at2017gfo_csv, tmp_path, monkeypatch):
    """Each plot function as the bare last line of a cell, run by a real kernel: exactly one PNG."""
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    import whisper_cbpf

    monkeypatch.setenv("JUPYTER_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("IPYTHONDIR", str(tmp_path / "ipython"))
    root = str(Path(whisper_cbpf.__file__).parents[1])      # the package under test, not an install
    setup = "\n".join([
        "%matplotlib inline",
        "import sys",
        f"sys.path.insert(0, {root!r})",
        "import numpy as np",
        "import whisper_cbpf as wp",
        "from whisper_cbpf.forecast import forecast",
        "from whisper_cbpf.plotting import (plot_forecast, plot_model_comparison, plot_models,",
        "                                   plot_widths)",
        inspect.getsource(_post),
        inspect.getsource(_ppc_setup),
        inspect.getsource(_table),
        f"lc = wp.load_lightcurve({str(at2017gfo_csv)!r}, band_lookup=True)",
        "syn, res = _ppc_setup()",
        "fc = forecast(res, np.linspace(30, 40, 6), ['g', 'r'], lc=syn)",
    ])
    calls = {
        "plot_light_curve": "wp.plot_light_curve(lc)",
        "plot_ppc": "wp.plot_ppc(res, syn, quantity='flux')",
        "plot_calibration": "wp.plot_calibration(res, syn, n_draws=200)",
        "plot_corner": "wp.plot_corner([_post(np.random.default_rng(0), ['a', 'b'])])",
        "plot_forecast": "plot_forecast(fc)",
        "plot_models": "plot_models({'a': res}, syn)",
        "plot_model_comparison": "plot_model_comparison(_table())",
        "plot_widths": "plot_widths(res)",
    }
    nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(setup)]
                                  + [nbformat.v4.new_code_cell(c) for c in calls.values()])
    nbclient.NotebookClient(nb, timeout=600, kernel_name="python3",
                            resources={"metadata": {"path": str(tmp_path)}}).execute()

    images = {name: sum("image/png" in out.get("data", {}) for out in cell.outputs)
              for name, cell in zip(calls, nb.cells[1:])}
    assert images == dict.fromkeys(calls, 1)


# --- the plot kit: forecasts, models over the data, the ranking, posterior widths, intervals ----------

def _mjd_curve(lc, t_ref=60000.0):
    """The synthetic curve recorded in MJD and shifted back, so the fit's clock applies."""
    from whisper_cbpf import LightCurve
    mjd = LightCurve(time=lc.time + t_ref, band=lc.band, flux=lc.flux, flux_err=lc.flux_err,
                     name="syn")
    return mjd.set_time_reference(t_ref, "first detection")


def _fills(ax):
    from matplotlib.collections import PolyCollection
    return [c for c in ax.collections if isinstance(c, PolyCollection)]


def test_plot_forecast_shades_68_and_95_per_band_on_the_curve_clock():
    from whisper_cbpf.forecast import forecast
    from whisper_cbpf.plotting import plot_forecast
    lc, res = _ppc_setup()
    fc = forecast(res, np.linspace(30.0, 40.0, 6), ["g", "r"], lc=_mjd_curve(lc), survey_depth=2.0)
    ax = plot_forecast(fc)
    assert ax.get_xlabel() == "days since first detection (MJD 60000.000)"
    assert ax.get_ylabel() == "apparent magnitude (AB)" and ax.yaxis_inverted()
    assert len(_fills(ax)) == 4                                   # 68 % and 95 %, two bands
    depth_lines = [ln for ln in ax.get_lines() if ln.get_linestyle() == "--"]
    assert len(depth_lines) == 2 and set(depth_lines[0].get_ydata()) == {2.0}
    labels = ax.get_legend_handles_labels()[1] + [t.get_text() for t in ax.get_legend().get_texts()]
    assert {"68 % interval", "95 % interval", "5-sigma depth", "most draws too faint"} <= set(labels)
    median = [ln for ln in ax.get_lines() if ln.get_label() == "g"][0]
    np.testing.assert_allclose(median.get_ydata(), fc.loc[fc["band"] == "g", "q50"])
    plt.close(ax.figure)


def test_plot_forecast_single_epoch_uses_error_bars_and_keeps_a_given_axis_inverted():
    from whisper_cbpf.forecast import forecast
    from whisper_cbpf.plotting import plot_forecast
    lc, res = _ppc_setup()
    fig, ax = plt.subplots()
    ax.invert_yaxis()
    out = plot_forecast(forecast(res, [31.0], "g"), ax=ax)
    assert out is ax and ax.yaxis_inverted() and not _fills(ax)
    assert ax.get_xlabel() == "time (the fit's clock)"
    plt.close(fig)
    import pandas as pd
    with pytest.raises(ValueError, match=r"no \['mean_mag'\] column"):
        plot_forecast(pd.DataFrame({"time": [1.0], "band": ["g"]}))
    # a Comparison.forecast table (a 'model' column): one model at a time, and the error says how
    one = forecast(res, [31.0, 32.0], "g")
    both = pd.concat([one.assign(model="a"), one.assign(model="b")], ignore_index=True)
    with pytest.raises(ValueError, match=r"forecasts of 2 models.*fc\['model'\] == 'a'"):
        plot_forecast(both)
    ax = plot_forecast(both[both["model"] == "b"])
    assert ax.get_title().startswith("Forecast: b")
    plt.close(ax.figure)


def test_plot_models_draws_every_model_with_residuals_that_are_data_minus_median():
    from whisper_cbpf.forecast import _draw_magnitudes, _draws, _model_of
    from whisper_cbpf.plotting import plot_models
    lc, res = _ppc_setup()
    axes = plot_models({"a": res, "b": res}, lc)
    assert axes.shape == (2, 2)
    assert [ax.get_title() for ax in axes[0]] == ["g", "r"]
    assert axes[1, 0].get_ylabel() == "residual [mag]"
    assert all(ax.yaxis_inverted() for ax in axes[0])
    labels = axes[0, 0].get_legend_handles_labels()[1]
    assert {"a", "b", "data"} <= set(labels)
    # residuals recomputed: data minus the median of the same draws at the detections
    full = lc.add_mag()
    g = np.asarray(full.band) == "g"
    m = _model_of(res, None)
    theta, _ = _draws(res, m, 200, 0)
    mags, dark, _ = _draw_magnitudes(m, theta, np.asarray(full.time)[g], np.asarray(full.band)[g])
    want = np.asarray(full.magnitude)[g] - np.median(mags, axis=0)
    np.testing.assert_allclose(axes[1, 0].lines[0].get_ydata(), want, atol=1e-9)
    assert np.ravel(axes)[0].figure.get_supxlabel() == "time [MJD]"
    plt.close(np.ravel(axes)[0].figure)


def test_plot_models_ranks_a_comparison_names_weights_and_left_out_fits():
    from types import SimpleNamespace

    import pandas as pd

    from whisper_cbpf.plotting import plot_models
    from whisper_cbpf.samplers.base import SamplerResult
    lc, res = _ppc_setup()
    empty = SamplerResult(sampler="abc", model="gaussian_rise", parameters=list(res.parameters),
                          samples=res.samples.iloc[:0], summary={}, best_params={}, n_data=80,
                          n_params=4, runtime_s=0.0)
    comp = SimpleNamespace(results={"m1": res, "m2": res, "m3": empty},
                           table=pd.DataFrame({"model": ["m1", "m2", "m3"], "delta": [1.7, 0.0, np.nan],
                                               "weight": [0.3, 0.7, np.nan]}))
    axes = plot_models(comp, lc, bands=["g"])
    leg = axes[0, 0].get_legend()
    texts = [t.get_text() for t in leg.get_texts()]
    assert texts[:2] == ["m2 (weight 0.70)", "m1 (weight 0.30)"]          # rank order
    assert leg.get_title().get_text() == "left out: m3 (no posterior draws)"
    plt.close(np.ravel(axes)[0].figure)
    fig, ax = plt.subplots()
    assert plot_models({"a": res}, lc, ax=ax, bands=["r"]) is ax             # one band, no residuals
    with pytest.raises(ValueError, match="with ax= plot_models draws one band"):
        plot_models({"a": res}, lc, ax=ax)
    plt.close("all")


def test_plot_models_draws_upper_limits_without_residuals():
    from whisper_cbpf import LightCurve
    from whisper_cbpf.plotting import plot_models
    _, res = _ppc_setup()
    t = np.array([2.0, 5.0, 8.0, 12.0, 20.0, 25.0])
    lc = LightCurve(time=t, band=["g"] * 6, magnitude=[9.5, 8.0, 7.4, 7.3, 7.9, 12.0],
                    magnitude_err=[0.1, 0.1, 0.1, 0.1, 0.1, np.nan],
                    upper_limit=[False] * 5 + [True], name="few points")
    axes = plot_models({"a": res}, lc)
    assert axes.shape == (2, 1)
    assert "upper limit" in axes[0, 0].get_legend_handles_labels()[1]
    assert len(axes[1, 0].lines[0].get_xdata()) == 5                 # detections only
    plt.close(np.ravel(axes)[0].figure)


def test_plot_models_evaluates_a_comparison_with_its_own_model_objects():
    """wp.compare binds families as Model objects it never registers by name, so a result's
    ``.model`` alone does not find them; the Comparison's ``.models`` does."""
    import dataclasses
    from types import SimpleNamespace

    import pandas as pd

    import whisper_cbpf as wp
    from whisper_cbpf.plotting import plot_models
    lc, res = _ppc_setup()
    unregistered = dataclasses.replace(res, model="bound_by_compare_only")
    comp = SimpleNamespace(results={"fam": unregistered},
                           models={"fam": wp.get_model("gaussian_rise")},
                           table=pd.DataFrame({"model": ["fam"], "delta": [0.0], "weight": [1.0]}))
    axes = plot_models(comp, lc)
    assert axes.shape == (2, 2)
    plt.close(np.ravel(axes)[0].figure)
    with pytest.raises(ValueError, match="not registered in this session.*comparison.forecast"):
        plot_models({"fam": unregistered}, lc)


def test_plot_model_comparison_ranks_and_follows_the_weights():
    from whisper_cbpf.plotting import plot_model_comparison
    table = _table()
    table.attrs["criterion"] = "BIC"
    ax = plot_model_comparison(table)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["arnett", "magnetar", "csm"]
    assert [round(p.get_height(), 2) for p in ax.patches] == [0.83, 0.17]   # vertical bars
    assert ax.get_ylabel().startswith("BIC weight")
    texts = [t.get_text() for t in ax.texts]
    assert "$\\Delta$BIC = 3.1\npositive" in texts and "left out: k >= n" in texts
    assert ax.get_title().startswith("Ranking by BIC")
    plt.close(ax.figure)
    # the winner's grade is its preference over the runner-up, not a grade of a gap to itself
    won = _table().assign(grade=["positive", "positive", ""])
    won.attrs.update(criterion="BIC", winner="arnett")
    ax = plot_model_comparison(won)
    texts = [t.get_text() for t in ax.texts]
    assert "best\npositive over the next" in texts and "$\\Delta$BIC = 0.0\npositive" not in texts
    plt.close(ax.figure)
    earlier = table.assign(weight=[0.4, 0.6, np.nan], delta=[0.8, 0.0, np.nan])
    a, b = plot_model_comparison(table, history={"+3 d": earlier, "+6 d": table})
    assert [t.get_text() for t in b.get_xticklabels()] == ["+3 d", "+6 d"]
    line = [ln for ln in b.get_lines() if ln.get_label() == "arnett"][0]
    np.testing.assert_allclose(line.get_ydata(), [0.4, 0.83])
    plt.close(a.figure)
    _, b = plot_model_comparison(table, history=[("+3 d", earlier)])       # the latest is appended
    assert [t.get_text() for t in b.get_xticklabels()] == ["+3 d", "latest"]
    plt.close("all")
    with pytest.raises(ValueError, match=r"no \['weight'\] column"):
        plot_model_comparison(table.drop(columns=["weight"]))
    with pytest.raises(TypeError, match="takes a Comparison"):
        plot_model_comparison(object())


def _width_fit():
    import pandas as pd

    from whisper_cbpf.priors import Fixed, LogUniform, Prior, Uniform
    from whisper_cbpf.results import prior_record
    from whisper_cbpf.samplers.base import SamplerResult
    rng = np.random.default_rng(0)
    prior = Prior({"a": Uniform(0.0, 1.0), "m": LogUniform(1e-3, 1.0), "z": Fixed(0.1)})
    samples = pd.DataFrame({"a": rng.uniform(0.0, 1.0, 20000),
                            "m": 10 ** rng.normal(-2.0, 0.1, 20000), "z": np.full(20000, 0.1)})
    res = SamplerResult(sampler="hand", model="not_registered", parameters=["a", "m", "z"],
                        samples=samples, summary={}, best_params={}, n_data=10, n_params=2,
                        runtime_s=0.0, provenance={"model": {"prior": prior_record(prior)}})
    return res, prior, samples


def test_plot_widths_numbers_are_posterior_over_prior_68_widths_in_the_prior_coordinate():
    from whisper_cbpf.plotting import plot_widths, posterior_width_ratios
    res, prior, s = _width_fit()
    want_a = np.subtract(*np.percentile(s["a"], [84, 16])) / 0.68
    want_m = np.subtract(*np.log10(np.percentile(s["m"], [84, 16]))) / (0.68 * 3.0)
    got = posterior_width_ratios(res)                        # the prior recorded with the fit
    assert set(got) == {"a", "m"}                            # a Fixed parameter has no width
    assert got["a"] == pytest.approx(want_a, rel=1e-12) and got["a"] == pytest.approx(1.0, abs=0.02)
    assert got["m"] == pytest.approx(want_m, rel=1e-12) and got["m"] == pytest.approx(0.098, abs=0.005)
    assert posterior_width_ratios(res, prior) == got
    ax = plot_widths(res)
    assert [t.get_text() for t in ax.get_yticklabels()] == ["a", "m (log10)"]
    np.testing.assert_allclose([p.get_width() for p in ax.patches], [got["a"], got["m"]])
    assert ax.get_xlabel() == "posterior 68 % width / prior 68 % width"
    plt.close(ax.figure)


def test_plot_widths_reads_the_same_numbers_and_threshold_as_the_facts_file():
    facts = pytest.importorskip("whisper_cbpf.facts")
    from whisper_cbpf.plotting import plot_widths, posterior_width_ratios
    lc, res = _ppc_setup()
    ratios = posterior_width_ratios(res)
    rec = facts.result_facts(res, lc)["parameters"]
    for name, value in ratios.items():
        assert value == pytest.approx(rec[name]["width_ratio"], rel=1e-12)
    ax = plot_widths(res)
    cut = facts.DEFAULT_THRESHOLDS["prior_dominated_ratio"]
    dashed = [ln for ln in ax.get_lines() if ln.get_linestyle() == "--"]
    assert len(dashed) == 1 and dashed[0].get_xdata()[0] == pytest.approx(cut)
    plt.close(ax.figure)


def test_plot_models_leaves_pre_event_rows_out_of_the_residuals():
    import warnings

    import whisper_cbpf as wp
    from whisper_cbpf.plotting import plot_models
    t = np.array([-2.0, -0.5, 1.0, 3.0, 6.0, 10.0, 15.0, 20.0])
    flux = wp.get_model("flare").predict({"amplitude": 5.0, "rise_time": 3.0, "decay_time": 15.0}, t)
    lc = wp.LightCurve(time=t + 60000.0, band=["r"] * 8, flux=flux + 0.05,
                       flux_err=np.full(8, 0.1)).set_explosion_date(60000.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = wp.fit(lc, "flare", sampler="abc", n_simulations=500, quantile=0.1, seed=0)
    if res.info.get("excluded_pre_event") is None:
        pytest.skip("this installation has no pre-event rule")
    axes = plot_models(res, lc)
    top, bottom = axes[0, 0], axes[1, 0]
    assert "pre-event (not fitted)" in top.get_legend_handles_labels()[1]
    assert len(bottom.lines[0].get_xdata()) == 6                       # the six fitted rows
    curve = [ln for ln in top.get_lines() if ln.get_label() == "flare"][0]
    x, y = curve.get_xdata(), np.asarray(curve.get_ydata(), float)
    assert np.all(np.isnan(y[x <= 0.0])) and np.isfinite(y[x > 0.5]).all()   # nothing before day 0
    plt.close(np.ravel(axes)[0].figure)


def test_plot_widths_needs_a_prior_and_two_draws():
    from whisper_cbpf.plotting import plot_widths
    res, prior, _ = _width_fit()
    res.provenance = {}
    with pytest.raises(ValueError, match="prior is unknown.*pass prior="):
        plot_widths(res)
    res.samples = res.samples.iloc[:1]
    with pytest.raises(ValueError, match="not enough data: 1 posterior draw"):
        plot_widths(res, prior)


def test_plot_ppc_shades_68_and_95_by_default():
    from whisper_cbpf import plot_ppc
    lc, res = _ppc_setup()
    axes = plot_ppc(res, lc, bands=["g"])
    assert len(_fills(axes[0, 0])) == 2
    assert {"68 %", "95 %"} <= set(_key_texts(np.ravel(axes)[0].figure))
    plt.close(np.ravel(axes)[0].figure)
    axes = plot_ppc(res, lc, bands=["g"], intervals=(95,))
    assert len(_fills(axes[0, 0])) == 1
    plt.close(np.ravel(axes)[0].figure)
    with pytest.raises(ValueError, match="strictly between 0 and 100"):
        plot_ppc(res, lc, intervals=(0.68,  100))


def test_plot_corner_puts_log_uniform_parameters_on_log_axes():
    import whisper_cbpf as wp
    res, _, s = _width_fit()
    axes = wp.plot_corner([res], parameters=["a", "m"])
    assert axes[1, 0].get_ylabel() == r"$\log_{10}\,$m" and axes[1, 0].get_xlabel() == "a"
    plt.close(np.ravel(axes)[0].figure)
    axes = wp.plot_corner([s[["a", "m"]]])                  # a bare table has no prior: linear
    assert axes[1, 0].get_ylabel() == "m"
    plt.close(np.ravel(axes)[0].figure)
    axes = wp.plot_corner([res], parameters=["a", "m"], log_params=None)
    assert axes[1, 0].get_ylabel() == "m"
    plt.close(np.ravel(axes)[0].figure)
    with pytest.raises(ValueError, match="log_params is 'auto', None or a list"):
        wp.plot_corner([res], log_params="m")


def test_the_plot_kit_docstring_examples_run():
    import doctest
    import io
    import warnings

    from whisper_cbpf import plotting
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS)
    names = ["plot_forecast", "plot_models", "plot_model_comparison", "plot_widths",
             "posterior_width_ratios", "plot_ppc", "plot_corner"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in names:
            for test in doctest.DocTestFinder().find(getattr(plotting, name), name,
                                                     globs=dict(vars(plotting))):
                runner.run(test, out=io.StringIO().write)
    plt.close("all")
    assert runner.tries >= len(names) and runner.failures == 0



def _key_texts(fig):
    """Every line of text in the figure's side keys and parameter boxes (offset boxes)."""
    from matplotlib.offsetbox import AnchoredOffsetbox, TextArea

    out = []

    def walk(box):
        if isinstance(box, TextArea):
            out.extend(box.get_text().split("\n"))
        for child in getattr(box, "get_children", lambda: [])():
            walk(child)

    def axes_of(f):
        yield from f.axes
        for sf in getattr(f, "subfigs", []):
            yield from axes_of(sf)

    for ax in axes_of(fig):
        for art in ax.artists:
            if isinstance(art, AnchoredOffsetbox):
                walk(art)
    return out


def test_plot_ppc_offset_layout_and_both_quantities():
    from whisper_cbpf import plot_ppc
    lc, res = _ppc_setup()
    axes = plot_ppc(res, lc, layout="offset", quantity="both", offset=1.0)
    assert axes.shape == (1, 2)
    mag, flux = axes[0]
    assert mag.yaxis_inverted() and not flux.yaxis_inverted()
    keys = _key_texts(mag.figure)
    assert "g" in keys and "r + 1" in keys                    # magnitudes: redder band shifted down
    assert flux.get_ylabel() == r"scaled $F_\nu$ [Jy]" and flux.get_yscale() == "log"
    plt.close(mag.figure)
    grid = plot_ppc(res, lc, quantity="both")
    assert grid.shape[0] == 2                                 # magnitude block, flux block
    plt.close(np.ravel(grid)[0].figure)
    with pytest.raises(ValueError, match="Unknown layout"):
        plot_ppc(res, lc, layout="nope")


def test_plot_ppc_parameter_box_gives_median_and_68_interval():
    from whisper_cbpf import plot_ppc
    from whisper_cbpf.plotting import _fmt_value
    lc, res = _ppc_setup()
    axes = plot_ppc(res, lc, layout="offset")
    lines = _key_texts(np.ravel(axes)[0].figure)
    assert "median, 68 % interval" in lines
    x = res.samples["amplitude"].to_numpy(float)
    med, lo, hi = np.percentile(x, [50, 16, 84])
    assert any(line == rf"$\mathrm{{amplitude}} = {_fmt_value(med, lo, hi)}$" for line in lines)
    plt.close("all")
    axes = plot_ppc({"a": res, "b": res}, lc)                 # several fits: no box by default
    assert "median, 68 % interval" not in _key_texts(np.ravel(axes)[0].figure)
    plt.close("all")


def test_value_format_rounds_to_two_significant_figures_of_the_error():
    from whisper_cbpf.plotting import _fmt_value
    assert _fmt_value(7.18512, 7.0851, 7.2411) == "7.185^{+0.056}_{-0.100}"
    assert _fmt_value(1.0, 0.9, 1.1) == r"1.00 \pm 0.10"
    assert _fmt_value(58279.4512, 58278.65, 58280.29) == "58279.45^{+0.84}_{-0.80}"   # MJD: no 10^n
    assert _fmt_value(2.5e45, 2.0e45, 3.1e45) == r"(2.50^{+0.60}_{-0.50})\times10^{45}"
    assert _fmt_value(float("nan"), 0, 1) == "--"


def test_bands_are_ordered_and_coloured_by_wavelength():
    from matplotlib.colors import to_rgb
    from whisper_cbpf.plotting import _band_colors, _band_order
    assert _band_order(["sdssi", "bessellv", "sdssu", "ztfg", "uvw2", "mystery"]) == \
        ["uvw2", "sdssu", "ztfg", "bessellv", "sdssi", "mystery"]
    col = _band_colors(["ztfg", "ztfr"])
    r, g, b = to_rgb(col["ztfg"])
    assert g > r                                          # g is green ...
    r, g, b = to_rgb(col["ztfr"])
    assert r > g and r > b                                # ... and r is red-orange
    assert _band_colors(["ztfg", "ztfr", "sdssi"])["ztfg"] == col["ztfg"]   # same band, same colour
    near = _band_colors(["sdssg", "ztfg"])                # 100 A apart: kept distinct
    assert near["sdssg"] != near["ztfg"]


def test_plot_corner_writes_each_posteriors_99_interval_above_the_histograms():
    import pandas as pd
    from whisper_cbpf import plot_corner
    from whisper_cbpf.plotting import _fmt_value
    rng = np.random.default_rng(1)
    a = pd.DataFrame({"x": rng.normal(0, 1, 4000), "y": rng.normal(2, 0.5, 4000)})
    b = pd.DataFrame({"x": rng.normal(1, 1, 4000), "y": rng.normal(2, 0.5, 4000)})
    axes = plot_corner([a, b], labels=["A", "B"])
    titles = [t.get_text() for t in axes[0, 0].texts]
    want = [f"${_fmt_value(*np.percentile(f['x'], [50, 0.5, 99.5]))}$" for f in (a, b)]
    assert titles == want
    for j in range(2):                                    # no histogram is cut at the top
        top = max(np.max(p.get_xy()[:, 1]) for p in axes[j, j].patches)
        assert axes[j, j].get_ylim()[1] >= top
    plt.close("all")
    axes = plot_corner([a], show_titles=False)
    assert not axes[0, 0].texts
    plt.close("all")


def test_plot_light_curve_offset_layout_and_style_stays_local(at2017gfo_csv):
    import matplotlib
    from whisper_cbpf import load_lightcurve, plot_light_curve
    before = dict(matplotlib.rcParams)
    lc = load_lightcurve(at2017gfo_csv, band_lookup=True, redshift=0.0098)
    ax, = plot_light_curve(lc, layout="offset", quantity="flux")
    assert ax.get_ylabel().startswith(r"scaled $F_\nu$") and ax.get_yscale() == "log"
    assert ax.figure.dpi == 150
    plt.close("all")
    after = dict(matplotlib.rcParams)
    assert {k: v for k, v in after.items() if before.get(k) != v} == {}   # session untouched



def test_plot_corner_takes_many_posteriors_each_with_its_own_colour_and_style():
    import pandas as pd
    from matplotlib.colors import to_hex
    from whisper_cbpf import plot_corner
    rng = np.random.default_rng(2)
    frames = [pd.DataFrame({"a": rng.normal(i, 1, 600), "b": rng.normal(0, 1, 600)}) for i in range(7)]
    axes = plot_corner(frames)                              # 5+ posteriors used to crash
    fig = np.ravel(axes)[0].figure
    handles = fig.get_axes()[-1].get_legend().legend_handles
    pairs = {(to_hex(h.get_color()), str(h.get_linestyle())) for h in handles}
    assert len(pairs) == 7                                  # posteriors 1 and 6 no longer look alike
    plt.close(fig)


def test_saving_a_figure_defaults_to_300_dpi(tmp_path):
    from PIL import Image
    from whisper_cbpf import LightCurve, plot_light_curve
    lc = LightCurve(time=[1.0, 2.0, 4.0], band=["ztfg"] * 3, magnitude=[19.0, 18.8, 19.2],
                    magnitude_err=[0.1] * 3)
    ax, = plot_light_curve(lc, layout="offset")
    plt.savefig(tmp_path / "a.png")
    ax.figure.savefig(tmp_path / "b.png", dpi=72)           # an explicit dpi still wins
    plt.close("all")
    assert round(Image.open(tmp_path / "a.png").info["dpi"][0]) == 300
    assert round(Image.open(tmp_path / "b.png").info["dpi"][0]) == 72


def test_ppc_colors_override_a_single_fit_by_band():
    from matplotlib.colors import to_hex
    from whisper_cbpf import plot_ppc
    lc, res = _ppc_setup()
    label = res.sampler
    axes = plot_ppc(res, lc, colors={label: "#000000"}, panel_by="band")
    assert to_hex(axes[0, 0].lines[0].get_color()) == "#000000"
    plt.close("all")
    axes = plot_ppc(res, lc, colors={"g": "#123456"}, panel_by="band", bands=["g"])
    assert to_hex(axes[0, 0].lines[0].get_color()) == "#123456"
    plt.close("all")


def test_parameter_box_keeps_log10_and_unit_with_a_custom_symbol():
    import pandas as pd
    from types import SimpleNamespace
    from whisper_cbpf.plotting import _param_lines
    from whisper_cbpf.priors import LogUniform, Prior
    rng = np.random.default_rng(3)
    res = SimpleNamespace(samples=pd.DataFrame({"mej": 10 ** rng.normal(-2, 0.1, 2000)}),
                          provenance={"model": {"prior": {"parameters": {
                              "mej": {"type": "LogUniform", "low": 1e-4, "high": 1.0}}}}})
    plain, = _param_lines(res)
    custom, = _param_lines(res, overrides={"mej": r"$M_{\rm sh}$"})
    assert plain.startswith(r"$\log_{10}(M_{\rm ej}/M_\odot) = ")
    assert custom.startswith(r"$\log_{10}(M_{\rm sh}/M_\odot) = ")
    assert plain.split(" = ")[1] == custom.split(" = ")[1]


def test_value_format_edge_cases_from_review():
    from whisper_cbpf.plotting import _fmt_value
    assert _fmt_value(2e-4, 2e-4 - 0.3, 2e-4 + 0.3) == r"0.00 \pm 0.30"     # small median, big error
    assert _fmt_value(-0.001, -0.501, 0.499) == r"0.00 \pm 0.50"            # no negative zero
    assert _fmt_value(99999.6, 94999.6, 104999.6) == r"(1.000 \pm 0.050)\times10^{5}"
    assert _fmt_value(9.96, 9.86, 10.06) == r"9.96 \pm 0.10"                 # float noise
    assert _fmt_value(-0.00042, -0.00052, -0.00030) == r"(-4.2^{+1.2}_{-1.0})\times10^{-4}"
    assert _fmt_value(1.0, 1.0, 1.0) == "1"                                   # a point mass



def test_plot_model_comparison_colours_bars_by_the_number_of_parameters():
    from whisper_cbpf.plotting import plot_model_comparison
    table = _table().assign(n_params=[5, 9, 7])
    table.attrs["criterion"] = "BIC"
    ax = plot_model_comparison(table)
    fig = ax.figure
    assert len(fig.axes) == 2                                # the panel and its colour bar
    assert "free parameters" in fig.axes[1].get_ylabel()
    c5, c9 = (tuple(p.get_facecolor()) for p in ax.patches)
    assert c5 != c9 and sum(c5[:3]) > sum(c9[:3])            # more parameters, darker
    plt.close("all")


def test_plot_forecast_keeps_the_next_window_and_shows_the_recent_data():
    from whisper_cbpf.forecast import forecast
    from whisper_cbpf.plotting import plot_forecast
    lc, res = _ppc_setup()
    fc = forecast(res, np.linspace(31.0, 200.0, 40), ["g"], lc=lc)
    ax = plot_forecast(fc, lc=lc, window=90)
    median = [ln for ln in ax.get_lines() if ln.get_label() == "g"][0]
    t = np.asarray(median.get_xdata(), float)
    assert t.max() <= float(np.max(lc.time)) + 90 + 1e-9        # 90 days after the last point
    assert ax.get_xlim()[0] < float(np.max(lc.time))             # the data before it are shown
    assert "last observation" in [x.get_text() for x in ax.get_legend().get_texts()]
    plt.close("all")
    with pytest.raises(ValueError, match="no forecast time lies"):
        plot_forecast(forecast(res, [500.0, 510.0], ["g"], lc=lc), lc=lc, window=90)


def test_flux_offsets_are_factors_on_a_log_axis():
    from whisper_cbpf import plot_ppc
    from whisper_cbpf.plotting import _offset_label
    lc, res = _ppc_setup()
    axes = plot_ppc(res, lc, layout="offset", quantity="flux", offset=0.5)
    ax = axes[0, 0]
    assert ax.get_yscale() == "log"
    assert _offset_label("r", -0.5, "flux") in _key_texts(ax.figure)
    plt.close("all")


def test_several_fits_by_band_get_a_difference_panel():
    from whisper_cbpf import plot_ppc
    lc, res = _ppc_setup()
    axes = plot_ppc({"a": res, "b": res}, lc, panel_by="band")
    fig = np.ravel(axes)[0].figure
    n_panels = sum(ax.get_visible() for ax in np.ravel(axes))
    shown = [ax for ax in fig.axes if ax.get_visible() and ax.get_label() != "<colorbar>"]
    assert len(shown) >= 2 * n_panels                          # one difference panel per band
    plt.close("all")
    axes = plot_ppc({"a": res, "b": res}, lc, panel_by="band", difference=False)
    fig = np.ravel(axes)[0].figure
    assert len([ax for ax in fig.axes if ax.get_visible()]) == sum(
        ax.get_visible() for ax in np.ravel(axes)) + 1          # the panels and the key column
    plt.close("all")


def test_corner_table_gives_each_posteriors_max_likelihood_draw():
    import pandas as pd
    from whisper_cbpf import plot_corner
    from whisper_cbpf.plotting import _fmt_plain
    rng = np.random.default_rng(4)
    frames = []
    for i in range(2):
        f = pd.DataFrame({p: rng.normal(i, 1, 800) for p in "abcdef"})
        f["log_likelihood"] = -((f["a"] - i) ** 2)
        frames.append(f)
    axes = plot_corner(frames, labels=["A", "B"], parameters=list("abcdef"))
    fig = np.ravel(axes)[0].figure
    tables = [t for ax in fig.axes for t in ax.tables]
    assert len(tables) == 1
    cells = {(r, c): cell.get_text().get_text() for (r, c), cell in tables[0].get_celld().items()}
    best = frames[1].iloc[int(np.argmax(frames[1]["log_likelihood"]))]
    assert cells[(1, 1)] == _fmt_plain(best["a"])               # row "a", column "B"
    assert cells[(0, 0)] == "A" and cells[(0, 1)] == "B"
    plt.close("all")


def test_styled_keeps_interactive_mode_set_inside_a_plot():
    """A backend loaded by the first figure (Jupyter's inline one) switches interactive mode on.
    The style context must not undo that on exit, or no later figure displays in a notebook."""
    import matplotlib

    from whisper_cbpf.plotting import _styled

    @_styled
    def first_plot():
        matplotlib.interactive(True)          # what loading the inline backend does
        return matplotlib.rcParams["font.family"]

    was = matplotlib.is_interactive()
    family_before = list(matplotlib.rcParams["font.family"])
    try:
        matplotlib.interactive(False)
        first_plot()
        assert matplotlib.is_interactive()
        assert list(matplotlib.rcParams["font.family"]) == family_before   # style stays local
    finally:
        matplotlib.interactive(was)


def test_near_infrared_bands_get_their_own_colours():
    """z, J, H and Ks used to clip to one dark red (the scale stopped at 9000 A); each now has its
    own colour, and neighbours from i to Ks stay apart in OKLab."""
    import matplotlib.colors as mc

    from whisper_cbpf.plotting import _band_colors

    bands = ["i", "z", "J", "H", "Ks"]
    hexes = [mc.to_hex(_band_colors(["u", "g", "r", *bands])[b]) for b in bands]
    assert len(set(hexes)) == len(hexes)

    def oklab(h):
        rgb = np.array(mc.to_rgb(h))
        lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        lms = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                        [0.2119034982, 0.6806995451, 0.1073969566],
                        [0.0883024619, 0.2817188376, 0.6299787005]]) @ lin
        m = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                      [1.9779984951, -2.4285922050, 0.4505937099],
                      [0.0259040371, 0.7827717662, -0.8086757660]])
        return m @ np.cbrt(lms)

    for a, b in zip(hexes[:-1], hexes[1:]):
        assert 100 * np.linalg.norm(oklab(a) - oklab(b)) >= 15.0


def test_optical_band_colours_unchanged_by_the_infrared_knots():
    """Extending the colour scale to 22000 A leaves the optical colours where they were."""
    import matplotlib.colors as mc

    from whisper_cbpf.plotting import _band_colors

    before = {   # main before the change, per band set (close bands are spread over the set)
        ("ztfg", "ztfr", "ztfi"): {"ztfg": "#2c8c35", "ztfr": "#e76133"},
        ("sdssg", "ztfg", "ztfr", "sdssr"): {"sdssg": "#1e87bc", "ztfg": "#5d8d20",
                                             "ztfr": "#d43f2c", "sdssr": "#e17227"},
        ("bessellux", "bessellb", "bessellv", "bessellr"): {"bessellb": "#0f9a9b",
                                                             "bessellv": "#c58f01",
                                                             "bessellr": "#e96533"},
        ("uvot::w2", "uvot::m2", "uvot::w1", "uvot::u", "uvot::b", "uvot::v"): {
            "uvot::m2": "#3955b7", "uvot::w1": "#257fca", "uvot::b": "#c58f01"}}
    for s, want in before.items():
        got = _band_colors(list(s))
        for b, h in want.items():
            assert np.abs(np.subtract(mc.to_rgb(got[b]), mc.to_rgb(h))).max() < 6 / 255, b


def test_corner_of_one_result_plots_only_its_parameters():
    """A single ABC result also carries its acceptance ``distance``; that is not a parameter."""
    import pandas as pd

    from whisper_cbpf.plotting import plot_corner
    from whisper_cbpf.samplers.base import SamplerResult

    rng = np.random.default_rng(1)
    samples = pd.DataFrame({"tau": rng.uniform(1, 3, 500), "beta": rng.uniform(0.5, 2, 500),
                            "distance": rng.uniform(0, 1e-5, 500)})
    res = SamplerResult(sampler="abc", model="hand", parameters=["tau", "beta"], samples=samples,
                        summary={}, best_params={"tau": 2.0, "beta": 1.0}, n_data=10, n_params=2,
                        runtime_s=0.0)
    axes = plot_corner([res], log_params=None)
    fig = np.ravel(axes)[0].figure
    labels = {ax.get_xlabel() for ax in fig.axes} | {ax.get_ylabel() for ax in fig.axes}
    assert not any("distance" in lab for lab in labels)
    assert r"$\tau\ [\mathrm{d}]$" in labels
    plt.close("all")


def _with_scatter(res, sigma, space, same_draw=False):
    """``res`` with a constant fitted-scatter column ``sigma`` recorded in ``space``."""
    import dataclasses
    s = res.samples.copy()
    if same_draw:                                  # every draw the same model: only noise spreads
        s = s.iloc[[0] * len(s)].reset_index(drop=True)
    s["sigma"] = sigma
    info = {**res.info, "scatter_param": "sigma",
            "predictive_metrics": {**res.info.get("predictive_metrics", {}), "space": space}}
    return dataclasses.replace(res, samples=s, info=info)


def test_ppc_bands_add_the_fitted_scatter_in_magnitudes():
    from whisper_cbpf.plotting import _fit_scatter, _ppc_draws
    lc, res = _ppc_setup()
    r = _with_scatter(res, 0.2, "magnitude", same_draw=True)
    assert _fit_scatter(r, lc, None) == ("sigma", "magnitude")
    tg = np.array([8.0, 20.0])
    stack = _ppc_draws(r, None, tg, ["g"], 400, 0, _fit_scatter(r, lc, None))["g"]
    mag = -2.5 * np.log10(stack)
    assert stack.shape == (16 * min(400, len(r.samples)), 2)   # 16 noise replicates per draw
    assert np.allclose(mag.std(axis=0), 0.2, rtol=0.06)       # one draw: the spread is sigma


def test_ppc_bands_add_the_fitted_scatter_in_flux_and_say_so():
    from whisper_cbpf import plot_ppc
    from whisper_cbpf.plotting import _fit_scatter, _ppc_draws, _ppc_quantiles
    lc, res = _ppc_setup()
    r = _with_scatter(res, 0.3, "flux")
    tg = np.linspace(1.0, 29.0, 30)
    model_only = _ppc_quantiles(_ppc_draws(r, None, tg, ["g"], 200, 0)["g"], "flux", [68.0])[1][0]
    pred = _ppc_quantiles(_ppc_draws(r, None, tg, ["g"], 200, 0, _fit_scatter(r, lc, None))["g"],
                          "flux", [68.0])[1][0]
    w_model, w_pred = model_only[1] - model_only[0], pred[1] - pred[0]
    assert np.all(w_pred > w_model)
    assert np.all(w_pred > 2 * 0.3 * 0.9)                      # at least the noise's 16-84 width
    axes = plot_ppc(r, lc, bands=["g"])
    assert r"68 % (model $\oplus\,\sigma$)" in _key_texts(np.ravel(axes)[0].figure)
    plt.close(np.ravel(axes)[0].figure)
    axes = plot_ppc(r, lc, bands=["g"], predictive="model")
    assert {"68 %", "95 %"} <= set(_key_texts(np.ravel(axes)[0].figure))
    plt.close(np.ravel(axes)[0].figure)


def test_ppc_observed_bands_need_a_scatter_term():
    from whisper_cbpf import plot_ppc
    lc, res = _ppc_setup()
    with pytest.raises(ValueError, match="needs a fitted scatter term"):
        plot_ppc(res, lc, predictive="observed")
    with pytest.raises(ValueError, match="predictive must be"):
        plot_ppc(res, lc, predictive="noise")


def test_error_bars_are_dark_and_capped_so_they_show_over_the_bands():
    from matplotlib.colors import to_rgb
    from whisper_cbpf import plot_ppc
    lc, res = _ppc_setup()
    ax = plot_ppc(res, lc, bands=["g"], quantity="flux")[0, 0]
    bars = [c for c in ax.containers if c.has_yerr]
    assert bars
    caps, (stems,) = bars[0].lines[1], bars[0].lines[2]
    assert np.allclose(stems.get_colors()[0][:3], to_rgb("0.12"))
    assert len(caps) == 2                                       # upper and lower caps
    plt.close(ax.figure)


def test_ppc_key_names_only_the_fits_whose_bands_include_scatter():
    from whisper_cbpf import plot_ppc
    lc, res = _ppc_setup()
    r = _with_scatter(res, 0.3, "flux")
    for kw in (dict(panel_by="band"), dict(panel_by="method"), dict(layout="offset")):
        axes = plot_ppc({"nosig": res, "sig": r}, lc, bands=["g"], **kw)
        texts = _key_texts(np.ravel(axes)[0].figure)
        assert r"68 % ($\oplus\,\sigma$: sig)" in texts, kw
        assert not any("model $\\oplus" in t for t in texts), kw
        plt.close(np.ravel(axes)[0].figure)


def test_flux_noise_below_zero_keeps_the_band_and_the_difference_scale():
    """Flux-space scatter can put replicates at <= 0 Jy: the magnitude edge runs off the axis,
    the log-flux band keeps its bright edge, and the difference panel keeps a sane range."""
    from whisper_cbpf import plot_ppc
    from whisper_cbpf.plotting import _fit_scatter, _ppc_draws, _ppc_quantiles
    lc, res = _ppc_setup()
    r, r2 = _with_scatter(res, 0.3, "flux"), _with_scatter(res, 0.25, "flux")
    tg = np.array([0.1, 15.0])
    med, ((lo, hi),) = _ppc_quantiles(_ppc_draws(r, None, tg, ["g"], 100, 0,
                                                 _fit_scatter(r, lc, None))["g"],
                                      "apparent_mag", [95.0])
    assert np.isnan(hi[0]) and np.isfinite(lo[0]) and lo[0] < med[0]   # no flux: no faint mag
    assert np.all(np.isfinite([lo[1], hi[1]])) and lo[1] < med[1] < hi[1]
    axes = plot_ppc({"a": r, "b": r2}, lc, bands=["g"], panel_by="band")
    fig = np.ravel(axes)[0].figure
    dax = fig.axes[1]                                   # the difference panel under band g
    assert max(abs(v) for v in dax.get_ylim()) < 10.0
    main = fig.axes[0]
    assert max(main.get_ylim()) - min(main.get_ylim()) < 15.0      # the off-axis edge stays off
    plt.close(fig)
    ax = plot_ppc(r, lc, layout="offset", quantity="flux")[0, 0]
    fills = _fills(ax)
    xs = np.concatenate([p.vertices[:, 0] for f in fills for p in f.get_paths()])
    assert xs.min() < 0.5                               # the band starts with the data (t = 0.1)
    plt.close(ax.figure)
