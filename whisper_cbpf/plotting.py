"""Light-curve report plots.

``plot_light_curve`` renders a transient's photometry with consistent, explainable styling:

* each band gets a distinct color;
* **detections** (SNR >= 3) are circles with a black edge;
* **low-SNR** points (SNR < 3) are up-triangles;
* **upper limits** are down-triangles;
* magnitude axes are inverted (brighter = up).

Three layouts:

* ``layout='report'`` -- one figure, two stacked panels (apparent magnitude vs time and flux density
  vs time), all selected bands overlaid.
* ``layout='grid'`` -- one panel per band, with the y-axis chosen by ``quantity``
  (``'apparent_mag'`` | ``'absolute_mag'`` (needs redshift) | ``'flux'``).
* ``layout='offset'`` -- one panel, every band shifted by a constant (``offset=``) so each band
  reads on its own.

Every plot of this module is drawn in one publication style (:data:`PLOT_STYLE`, applied only
while the figure is built, so the session's own matplotlib settings are left alone): serif text
with matching math, large labels, inward ticks on all sides, thick lines, markers with black edges,
and 300 dpi when saved. Bands are ordered and coloured blue to red by effective wavelength.
"""
from __future__ import annotations

import functools
import math
import shutil
import warnings

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.cm

_MARKER = {"det": "o", "lowsnr": "^", "ul": "v"}
_SNR_LOW = 3.0

#: The matplotlib settings every plot of this module is drawn with (a ``matplotlib.rc_context``
#: around each call, so the session's own settings are untouched). Edit this dict to change the
#: look of every WHISPER figure, e.g. ``PLOT_STYLE["font.size"] = 11``.
PLOT_STYLE = {
    "font.family": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "figure.titlesize": 17,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
    "legend.title_fontsize": 13,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "0.35",
    "legend.fancybox": False,
    "axes.linewidth": 1.2,
    "axes.unicode_minus": True,
    "lines.linewidth": 2.6,
    "lines.markersize": 6.0,
    "lines.markeredgecolor": "black",
    "lines.markeredgewidth": 0.9,
    "errorbar.capsize": 0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.size": 6.0,
    "ytick.major.size": 6.0,
    "xtick.minor.size": 3.0,
    "ytick.minor.size": 3.0,
    "xtick.major.width": 1.1,
    "ytick.major.width": 1.1,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
}
_SAVE_DPI = 300


_SCALE_STACK = []
_PRINT_REF_WIDTH = 8.6          # inches; a figure this wide keeps PLOT_STYLE's sizes as they are
_SCALED_KEYS = ("font.size", "axes.labelsize", "axes.titlesize", "figure.titlesize",
                "xtick.labelsize", "ytick.labelsize", "legend.fontsize", "legend.title_fontsize",
                "lines.linewidth", "lines.markersize", "lines.markeredgewidth", "axes.linewidth",
                "xtick.major.size", "ytick.major.size", "xtick.minor.size", "ytick.minor.size",
                "xtick.major.width", "ytick.major.width")


def _styled(fn):
    """Run a plot function inside :data:`PLOT_STYLE` (and with a working ``usetex`` setting)."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        import contextlib
        _safe_usetex()
        interactive = matplotlib.is_interactive()
        try:
            with matplotlib.rc_context(PLOT_STYLE), contextlib.ExitStack() as stack:
                _SCALE_STACK.append(stack)
                try:
                    return fn(*args, **kwargs)
                finally:
                    _SCALE_STACK.pop()
                    interactive = matplotlib.is_interactive()
        finally:
            # rc_context restores every setting it saw on entry, "interactive" included. A
            # backend loaded by the first figure (Jupyter's inline one) switches interactive
            # mode on; undoing that would stop every later figure from displaying.
            matplotlib.interactive(interactive)
    return wrapper


def _scale_for_width(width, cap=1.8):
    """Grow text, lines and markers with the figure width (by sqrt(width / 8.6 in), at most
    ``cap``), so a wide multi-panel figure shrunk onto a journal page keeps readable text. Applies
    to what is drawn after the call, until the plot function returns."""
    f = min(cap, max(1.0, math.sqrt(float(width) / _PRINT_REF_WIDTH)))
    if f > 1.0 and _SCALE_STACK:
        rc = matplotlib.rcParams
        _SCALE_STACK[-1].enter_context(matplotlib.rc_context(
            {k: float(rc[k]) * f for k in _SCALED_KEYS}))
    return f


class _SaveAt:
    """``fig.savefig`` with this module's 300 dpi as its default (``plt.savefig`` uses it too)."""

    def __init__(self, fig):
        self.fig = fig

    def __call__(self, *args, **kwargs):
        kwargs.setdefault("dpi", _SAVE_DPI)
        return type(self.fig).savefig(self.fig, *args, **kwargs)


def _finish(fig, save=None):
    """Give the figure the 300 dpi save default and write ``save`` if asked."""
    fig.savefig = _SaveAt(fig)
    if save is not None:
        fig.savefig(save, bbox_inches="tight")
    return fig


def _safe_usetex():
    """Disable matplotlib's LaTeX text rendering when no ``latex`` executable is available.

    Some optional backends (notably **redback**) enable ``text.usetex`` globally on import, which then
    makes every subsequent plot crash with ``RuntimeError: ... latex could not be found`` on systems
    without a TeX install. Called at the start of each plot function, this resets the flag only when
    LaTeX is genuinely missing — a user with a working TeX keeps ``usetex=True`` untouched.
    """
    if matplotlib.rcParams.get("text.usetex") and shutil.which("latex") is None:
        matplotlib.rcParams["text.usetex"] = False


#: Band colour by effective wavelength [Angstrom]: UV violet, u blue, g green, V gold, r orange,
#: i red, z plum, then the near infrared: J ochre, H brown, K near-black (interpolated between
#: these knots, clipped outside). Dark enough to read on white, so no band is a pale yellow line,
#: and the same band keeps its colour in every figure. Neighbours from i to Ks stay apart for
#: colour-blind readers (adjacent OKLab Delta E >= 13).
_BAND_KNOTS = [(2000.0, "#4b2a91"), (3600.0, "#2a78d6"), (4400.0, "#0f9a9a"), (4800.0, "#2e8b2e"),
               (5500.0, "#c49000"), (6250.0, "#eb6834"), (7600.0, "#c62828"), (9000.0, "#7a2a7a"),
               (12500.0, "#b07a2a"), (16500.0, "#6b5444"), (22000.0, "#1f1f1f")]
#: Width [Angstrom] that the close-band spreading in :func:`_band_colors` is measured against.
_SPREAD_SCALE = 7000.0


#: Approximate effective wavelengths [Angstrom] by filter letter, for ordering bands that are not
#: in the shipped filter library (order only; never used for photometry).
_LETTER_WAVELENGTH = {"uvw2": 2030, "w2": 2030, "uvm2": 2230, "m2": 2230, "uvw1": 2600, "w1": 2600,
                      "fuv": 1530, "nuv": 2300, "u": 3600, "b": 4400, "g": 4800, "c": 5300,
                      "v": 5500, "r": 6300, "o": 6800, "w": 6100, "i": 7700, "z": 8900, "y": 9800,
                      "j": 12400, "h": 16500, "k": 21600, "ks": 21500}


@functools.lru_cache(maxsize=512)
def _band_wavelength(band):
    """Effective wavelength [Angstrom] of a band: the shipped filter curve, else an approximate
    value from its filter letter (``bessellb`` -> B, ``ztfg`` -> g), NaN if neither applies.

    Nothing is downloaded; the value only orders and colours the bands.
    """
    try:
        from .synphot.labels import resolve_filter
        from .synphot.filterset import filter_set_for, shipped_filter_names
        name = resolve_filter(str(band))
        if name in set(shipped_filter_names()):
            fs = filter_set_for([name])
            w = np.asarray(fs.weights[0], float)
            return float((np.asarray(fs.nodes[0], float) * w).sum() / w.sum())
    except Exception:                       # unknown label, no library: try the letter below
        pass
    low = str(band).lower().replace("-", "").replace("_", "").replace("::", "")
    for key in sorted(_LETTER_WAVELENGTH, key=len, reverse=True):
        if low == key or low.endswith(key) and (len(key) > 1 or not low[-2:-1].isalpha()
                                                or low[:-1] in _LETTER_PREFIXES):
            return float(_LETTER_WAVELENGTH[key])
    return float("nan")


#: Survey/system prefixes whose last letter is the filter (``sdssg``, ``ztfr``, ``bessellv``).
_LETTER_PREFIXES = {"sdss", "ztf", "bessell", "lsst", "ps1", "panstarrs", "atlas", "decam", "des",
                    "uvot", "swift", "gaia", "cousins", "johnson", "2mass", "megacam", "hsc",
                    "csp", "goto", "blackgem", "wfst", "kait", "lco", "sloan", "standard"}


def _band_order(bands):
    """``bands`` sorted blue to red by effective wavelength; unknown bands last, by name."""
    bands = [str(b) for b in dict.fromkeys(bands)]
    lam = {b: _band_wavelength(b) for b in bands}
    return sorted(bands, key=lambda b: (not np.isfinite(lam[b]),
                                        lam[b] if np.isfinite(lam[b]) else 0.0, b))


def _band_colors(bands):
    """One colour per band from its effective wavelength (:data:`_BAND_KNOTS`). Bands closer than
    250 Angstrom (``sdssg`` and ``ztfg``) would share a colour, so then the set is spread evenly
    over its own wavelength range instead; bands of unknown wavelength get greys."""
    from matplotlib.colors import LinearSegmentedColormap

    ordered = _band_order(bands)
    lo, hi = _BAND_KNOTS[0][0], _BAND_KNOTS[-1][0]
    cmap = LinearSegmentedColormap.from_list(
        "whisper_bands", [((w - lo) / (hi - lo), c) for w, c in _BAND_KNOTS], N=2048)
    lam = {b: _band_wavelength(b) for b in ordered}
    known = [b for b in ordered if np.isfinite(lam[b])]
    unknown = [b for b in ordered if not np.isfinite(lam[b])]
    pos = {b: float(np.clip((lam[b] - lo) / (hi - lo), 0.0, 1.0)) for b in known}
    if len(known) > 1 and min(lam[y] - lam[x] for x, y in zip(known[:-1], known[1:])) < 250.0:
        a, z = pos[known[0]], pos[known[-1]]
        k = _SPREAD_SCALE / (hi - lo)                 # the steps below are fractions of 7000 A
        if z - a < 0.15 * k * (len(known) - 1):      # too narrow to tell them apart: widen it
            mid = 0.5 * (a + z)
            half = min(0.5 * k, 0.075 * k * (len(known) - 1))
            a, z = max(0.0, mid - half), min(1.0, mid + half)
        pos = {b: a + (z - a) * i / (len(known) - 1) for i, b in enumerate(known)}
    out = {b: cmap(pos[b]) for b in known}
    greys = ["0.25", "0.45", "0.6", "0.35", "0.55"]
    out.update({b: greys[i % len(greys)] for i, b in enumerate(unknown)})
    return out


def _flux_unit(flux):
    """``(scale, label)`` putting flux densities [Jy] in uJy, mJy or Jy, whichever reads best."""
    f = np.asarray(flux, float)
    f = f[np.isfinite(f)]
    peak = float(np.max(np.abs(f))) if f.size else 1.0
    if peak < 1e-3:
        return 1e6, r"$F_\nu$ [$\mu$Jy]"
    if peak < 1.0:
        return 1e3, r"$F_\nu$ [mJy]"
    return 1.0, r"$F_\nu$ [Jy]"


def _nice_step(x):
    """The smallest of 1, 2, 2.5, 5 x 10^n at or above ``x`` (> 0)."""
    if not np.isfinite(x) or x <= 0:
        return 1.0
    e = math.floor(math.log10(x))
    for m in (1.0, 2.0, 2.5, 5.0, 10.0):
        if m * 10 ** e >= x * (1 - 1e-9):
            return m * 10 ** e
    return 10.0 ** (e + 1)


def _offsets(curves, quantity, step="auto"):
    """``{band: offset}`` that stacks bands blue (top) to red (bottom).

    ``curves`` maps each band, blue to red, to its values on a common time grid (NaN where
    undefined): magnitudes, or ``log10`` of the flux density for ``quantity="flux"``.

    * Magnitudes: band k is shifted by ``+k * step`` mag (fainter, down).
    * Flux: band k is multiplied by ``10**(-k * step)`` (``step`` in dex), drawn on a log axis, so
      a shift reads the same at every brightness; the offset returned is the exponent ``-k * step``.

    ``step="auto"`` takes the smallest round step (0.5 mag, 0.25 dex) that keeps every band's curve
    on its own side of its neighbours, with a margin (0.5 mag = 0.2 dex). A number is used as it is;
    a dict ``{band: offset}`` is returned unchanged (missing bands 0).
    """
    bands = list(curves)
    if isinstance(step, dict):
        return {b: float(step.get(b, 0.0)) for b in bands}
    n = len(bands)
    if n == 0:
        return {}
    mag = quantity != "flux"
    if step == "auto":
        need = 0.0
        for a, b in zip(bands[:-1], bands[1:]):
            ya, yb = np.asarray(curves[a], float), np.asarray(curves[b], float)
            ok = np.isfinite(ya) & np.isfinite(yb)
            if ok.any():
                # magnitudes: redder band b must stay fainter (larger) than a; log flux: lower
                need = max(need, float(np.max(ya[ok] - yb[ok] if mag else yb[ok] - ya[ok])))
        if mag:
            step = max(0.5, math.ceil((need + 0.5) / 0.5) * 0.5)
        else:
            step = max(0.25, math.ceil((need + 0.2) / 0.25) * 0.25)
    step = float(step or 0.0)
    return {b: (k * step if mag else -k * step) for k, b in enumerate(bands)}


def _shift(y, off, quantity):
    """Apply a band's offset: ``m + off`` in magnitudes, ``F * 10**off`` in flux."""
    y = np.asarray(y, float)
    return y + off if quantity != "flux" else y * 10.0 ** off


def _offset_label(band, off, quantity):
    """Key text of an offset band: ``"g"``, ``"r + 1.5"`` (mag), ``"r × 10^-0.5"`` (flux)."""
    if off == 0:
        return str(band)
    if quantity == "flux":
        return rf"{band} $\times\,10^{{{off:g}}}$"
    sign = "+" if off > 0 else "\u2212"
    return f"{band} {sign} {abs(off):g}"


def _log_view(y):
    """``log10`` of the positive values, NaN elsewhere (the curves the flux offsets compare)."""
    y = np.asarray(y, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(y > 0, np.log10(np.where(y > 0, y, 1.0)), np.nan)


def _log_limits(values, errors, pad=0.08):
    """Log-axis limits covering the positive detections and their upper error bars."""
    v = np.asarray(values, float)
    e = np.zeros_like(v) if errors is None else np.nan_to_num(np.asarray(errors, float))
    ok = np.isfinite(v) & (v > 0)
    if not ok.any():
        return None
    lo, hi = np.log10(np.min(v[ok])), np.log10(np.max(v[ok] + e[ok]))
    d = (hi - lo) or 1.0
    return 10.0 ** (lo - pad * d), 10.0 ** (hi + pad * d)


# --- parameter names and values in LaTeX ---------------------------------------------------------

#: LaTeX symbol and unit of the parameters of WHISPER's TDE and supernova models, used for corner
#: axes and the parameter box. ``(symbol, unit)`` in mathtext, ``unit`` None for a pure number. A
#: name not listed is shown as it is; pass ``param_labels={name: "$...$"}`` to override any label.
PARAM_TEX = {
    "t_exp": (r"t_{\rm exp}", r"\mathrm{d}"),
    "redshift": (r"z", None),
    "sigma": (r"\sigma_{\rm sys}", None),
    "mej": (r"M_{\rm ej}", r"M_\odot"),
    "vej": (r"v_{\rm ej}", r"\mathrm{km\,s^{-1}}"),
    "kappa": (r"\kappa", r"\mathrm{cm^{2}\,g^{-1}}"),
    "kappa_gamma": (r"\kappa_{\gamma}", r"\mathrm{cm^{2}\,g^{-1}}"),
    "temperature_floor": (r"T_{\rm floor}", r"\mathrm{K}"),
    "f_nickel": (r"f_{\rm Ni}", None),
    "l0": (r"L_{0}", r"\mathrm{erg\,s^{-1}}"),
    "t_0_turn": (r"t_{\rm turn}", r"\mathrm{d}"),
    "bhmass": (r"M_{\rm BH}", r"M_\odot"),
    "starmass": (r"M_{\star}", r"M_\odot"),
    "b": (r"b", None),
    "efficiency": (r"\epsilon", None),
    "Tviscous": (r"T_{\rm visc}", r"\mathrm{d}"),
    "Rph0": (r"R_{\rm ph,0}", None),
    "lphoto": (r"l_{\rm ph}", None),
    "mbh6": (r"M_{\rm BH}", r"10^{6}\,M_\odot"),
    "mbh_6": (r"M_{\rm BH}", r"10^{6}\,M_\odot"),
    "mstar": (r"M_{\star}", r"M_\odot"),
    "stellar_mass": (r"M_{\star}", r"M_\odot"),
    "tvisc": (r"t_{\rm visc}", r"\mathrm{d}"),
    "bb": (r"\beta", None),
    "eta": (r"\eta", None),
    "rph0": (r"R_{\rm ph,0}", None),
    "sigma_t": (r"\sigma_{t}", r"\mathrm{d}"),
    "peak_time": (r"t_{\rm peak}", r"\mathrm{d}"),
    "alpha": (r"\alpha", None),
    "beta": (r"\beta", None),
    "tau": (r"\tau", r"\mathrm{d}"),
    "tau_rise": (r"\tau_{\rm rise}", r"\mathrm{d}"),
    "tau_fall": (r"\tau_{\rm fall}", r"\mathrm{d}"),
    "tau_decay": (r"\tau_{\rm decay}", r"\mathrm{d}"),
    "sigma_rise": (r"\sigma_{\rm rise}", r"\mathrm{d}"),
    "rise_time": (r"t_{\rm rise}", r"\mathrm{d}"),
    "decay_time": (r"t_{\rm decay}", r"\mathrm{d}"),
}


def _param_label(name, log=False, overrides=None):
    """Axis label of a parameter: its LaTeX symbol and unit, ``log10(symbol / unit)`` on a log
    axis. Unknown names read as they are (``$\\log_{10}\\,$name`` on a log axis)."""
    if overrides and name in overrides:
        return overrides[name]
    if name not in PARAM_TEX:
        return (r"$\log_{10}\,$" + name) if log else name
    sym, unit = PARAM_TEX[name]
    if log:
        return rf"$\log_{{10}}({sym}/{unit})$" if unit else rf"$\log_{{10}}\,{sym}$"
    return rf"${sym}\ [{unit}]$" if unit else rf"${sym}$"


def _param_symbol(name, overrides=None):
    """The bare LaTeX symbol of a parameter (no ``$``, no unit, no log)."""
    if overrides and name in overrides:
        return overrides[name].strip().strip("$")
    return PARAM_TEX[name][0] if name in PARAM_TEX else r"\mathrm{" + name.replace("_", r"\_") + "}"


def _sig2(x):
    """``x`` (> 0) rounded to two significant figures, free of float noise (0.0999.. -> 0.1)."""
    return float(f"{float(f'{x:.12g}'):.2g}")


def _fmt_value(med, lo, hi):
    """``med^{+(hi-med)}_{-(med-lo)}`` in mathtext (no ``$``), rounded to two significant figures
    of the smaller error; ``(..)\\times10^{n}`` when the numbers are >= 1e4 or < 1e-3 (but an epoch
    known to many digits, such as an MJD, stays plain); ``\\pm`` when the two errors round alike."""
    med, lo, hi = float(med), float(lo), float(hi)
    if not np.isfinite(med):
        return "--"
    up, dn = max(hi - med, 0.0), max(med - lo, 0.0)
    errs = [e for e in (up, dn) if np.isfinite(e) and e > 0]
    err = min(errs) if errs else 0.0
    scale = max([abs(med)] + errs)                     # the size of what is written
    expo = 0
    if scale > 0 and (scale < 1e-3 or (scale >= 1e4 and not 0 < err < 1e-3 * abs(med))):
        expo = int(math.floor(math.log10(scale)))

    def render(expo):
        s = 10.0 ** expo
        m, u, d = med / s, up / s, dn / s
        if err <= 0:                                   # a point mass: no error to quote
            return f"{m:.4g}", m
        e2 = _sig2(err / s)
        dec = max(1 - int(math.floor(math.log10(e2))), 0)
        if dec > 8:                                    # error below 1e-8 of the value
            return rf"{m:.9g} \pm {_sig2(err / s):.1e}", m
        fm, fu, fd = (f"{v:.{dec}f}" for v in (m, u, d))
        if float(fm) == 0.0:
            fm = fm.lstrip("-")                        # no "-0.00"
        core = rf"{fm} \pm {fu}" if fu == fd else rf"{fm}^{{+{fu}}}_{{-{fd}}}"
        return core, float(fm)

    core, shown = render(expo)
    if expo and abs(shown) >= 10.0:                    # 9.996 rounded to 10.00: one power up
        expo += 1
        core, _ = render(expo)
    return rf"({core})\times10^{{{expo}}}" if expo else core


def _summary(x, interval):
    """``(median, lo, hi)`` of the finite values of ``x`` for a central ``interval`` %."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not x.size:
        return np.nan, np.nan, np.nan
    q = np.percentile(x, [50.0, 50.0 - interval / 2.0, 50.0 + interval / 2.0])
    return float(q[0]), float(q[1]), float(q[2])


def _free_columns(result, model=None):
    """The fitted (varying) parameter columns of a result, in the model's order, ``sigma`` last."""
    samples = result.samples
    names = None
    try:
        from .forecast import _model_of
        names = list(_model_of(result, model).parameters)
    except Exception:
        names = None
    cols = [c for c in (names or list(samples.columns)) if c in samples.columns]
    if "sigma" in samples.columns and "sigma" not in cols:
        cols.append("sigma")
    keep = []
    for c in cols:
        v = np.asarray(samples[c], float)
        v = v[np.isfinite(v)]
        if v.size > 1 and np.ptp(v) > 0:
            keep.append(c)
    return keep


def _param_lines(result, model=None, interval=68.0, overrides=None, log_params="auto"):
    """One mathtext line ``$symbol = value$`` per fitted parameter (log10 for LogUniform priors)."""
    cols = _free_columns(result, model)
    if isinstance(log_params, str) and log_params == "auto":
        logs = _log_uniform_names(_fit_prior(result))
    else:
        logs = set(log_params or [])
    lines = []
    for c in cols:
        x = np.asarray(result.samples[c], float)
        lg = c in logs
        if lg:
            with np.errstate(divide="ignore", invalid="ignore"):
                x = np.log10(x)
        value = _fmt_value(*_summary(x, interval))
        sym = _param_symbol(c, overrides)            # an override replaces the symbol only
        unit = PARAM_TEX[c][1] if c in PARAM_TEX else None
        if lg:
            lhs = rf"\log_{{10}}({sym}/{unit})" if unit else rf"\log_{{10}}\,{sym}"
            lines.append(rf"${lhs} = {value}$")
        elif unit:
            lines.append(rf"${sym} = {value}\,{unit}$")
        else:
            lines.append(rf"${sym} = {value}$")
    return lines


def _side_panel(ax, entries, box_lines=None, box_title=None, title=None, x=1.03):
    """A legend-like key and an optional text box, stacked, outside the right edge of ``ax``.

    ``entries`` is a list of ``(handle_spec, label)``: ``handle_spec`` a dict with ``color`` and
    optional ``line`` (bool), ``marker`` (str), ``patch_alpha`` (a shaded swatch). Built from
    offset boxes so the two never overlap and the layout engine makes room for them.
    """
    from matplotlib.lines import Line2D
    from matplotlib.offsetbox import (AnchoredOffsetbox, DrawingArea, HPacker, TextArea, VPacker)
    from matplotlib.patches import Rectangle

    fs = matplotlib.rcParams["legend.fontsize"]
    rows = []
    if title:
        rows.append(TextArea(title, textprops=dict(size=fs, weight="bold")))
    for spec, label in entries:
        da = DrawingArea(30, 14, 0, 0)
        c = spec.get("color", "0.2")
        if spec.get("patch_alpha") is not None:
            da.add_artist(Rectangle((2, 2), 26, 10, facecolor=c, alpha=spec["patch_alpha"],
                                    edgecolor="none"))
        if spec.get("line", False):
            da.add_artist(Line2D([1, 29], [7, 7], color=c,
                                 lw=spec.get("lw", matplotlib.rcParams["lines.linewidth"]),
                                 ls=spec.get("ls", "-")))
        if spec.get("marker"):
            da.add_artist(Line2D([15], [7], ls="none", marker=spec["marker"], ms=7,
                                 mfc=spec.get("mfc", c), mec="black", mew=0.9))
        rows.append(HPacker(children=[da, TextArea(label, textprops=dict(size=fs))],
                            align="center", pad=0, sep=6))
    blocks = []
    if rows:
        blocks.append(_framed(VPacker(children=rows, align="left", pad=0, sep=4)))
    if box_lines:
        text = ([box_title] if box_title else []) + list(box_lines)
        blocks.append(_framed(TextArea("\n".join(text),
                                       textprops=dict(size=fs, linespacing=1.75))))
    if not blocks:
        return None
    def place(pack):
        box = AnchoredOffsetbox(loc="upper left", child=pack, bbox_to_anchor=(x, 1.0),
                                bbox_transform=ax.transAxes, frameon=False, borderpad=0.0,
                                pad=0.0)
        ax.add_artist(box)
        return box

    box = place(VPacker(children=blocks, align="left", pad=0, sep=10))
    if len(blocks) > 1:                      # too tall to stack beside this panel: side by side
        fig = ax.get_figure(root=True)
        renderer = fig.canvas.get_renderer()
        tall = box.get_window_extent(renderer).height
        room = ax.get_position().height * fig.get_figheight() * fig.dpi
        if tall > 0.98 * room:
            box.remove()
            box = place(HPacker(children=blocks, align="top", pad=0, sep=10))
    return box


def _framed(child):
    """An offset box drawn with the legend's frame style."""
    from matplotlib.offsetbox import PaddedBox

    rc = matplotlib.rcParams
    return PaddedBox(child, pad=6, draw_frame=True,
                     patch_attrs=dict(facecolor="white", edgecolor=rc["legend.edgecolor"],
                                      linewidth=0.9, boxstyle="square,pad=0"))


def _categories(lc):
    """Classify each point as 'det', 'lowsnr', or 'ul'."""
    n = lc.n_points
    ul = lc.upper_limit if lc.upper_limit is not None else np.zeros(n, dtype=bool)
    try:
        snr = lc.snr
    except ValueError:
        snr = np.full(n, np.inf)
    return np.where(ul, "ul", np.where(snr < _SNR_LOW, "lowsnr", "det")).astype(object)


def _time_label(lc):
    """Time-axis label naming the day 0 the curve declares (``LightCurve.set_time_reference``).

    Any shifted curve used to read "days since explosion", including one whose day 0 is the first
    detection. A curve with only ``explosion_mjd`` (saved before ``time_reference`` existed) still
    reads as the explosion.
    """
    ref = lc.meta.get("time_reference")
    if ref is None and "explosion_mjd" in lc.meta:
        ref = "explosion"
    if ref is None:
        return "time [MJD]"
    mjd = lc.meta.get("time_reference_mjd", lc.meta.get("explosion_mjd"))
    return f"days since {ref}" + ("" if mjd is None else f" (MJD {mjd:.3f})")


#: Error bars: near-black, so they read over the band colours and the shaded credible bands.
_ERR_COLOR = "0.12"


def _scatter(ax, time, y, yerr, cat, color, label=None):
    """Plot one band's points, split by marker category (black-edged markers, dark error bars).

    The bar is drawn under its marker; one shorter than the marker's radius is inside the symbol.
    """
    labeled = False
    for c in ("det", "lowsnr", "ul"):
        m = cat == c
        if not m.any():
            continue
        lab = label if (label and not labeled) else None
        rc = matplotlib.rcParams
        style = dict(color=color, marker=_MARKER[c], linestyle="none", markeredgecolor="black",
                     markeredgewidth=rc["lines.markeredgewidth"],
                     markersize=rc["lines.markersize"] * (1.0 if c == "det" else 1.07), label=lab,
                     zorder=5)
        if c == "ul" or yerr is None:
            ax.plot(time[m], y[m], **style)
        else:
            ax.errorbar(time[m], y[m], yerr=yerr[m], ecolor=_ERR_COLOR,
                        elinewidth=0.5 * rc["lines.linewidth"], capsize=0.4 * rc["lines.markersize"],
                        capthick=0.5 * rc["lines.linewidth"], **style)
        labeled = labeled or (lab is not None)


def _marker_key(cat):
    """Side-panel entries explaining the low-SNR and upper-limit markers present in ``cat``."""
    out = []
    if (cat == "lowsnr").any():
        out.append(({"marker": "^", "mfc": "0.6"}, f"S/N < {_SNR_LOW:g}"))
    if (cat == "ul").any():
        out.append(({"marker": "v", "mfc": "0.6"}, "upper limit"))
    return out


def _quantity(full, quantity):
    """Return (y, yerr, ylabel, invert_axis) for the requested quantity (flux in uJy/mJy/Jy)."""
    q = quantity.lower()
    if q in ("flux", "flux_density"):
        scale, label = _flux_unit(full.flux)
        err = None if full.flux_err is None else np.asarray(full.flux_err, float) * scale
        return np.asarray(full.flux, float) * scale, err, label, False
    if q in ("absolute_mag", "absolute", "abs_mag"):
        if full.redshift is None:
            raise ValueError("quantity='absolute_mag' requires the light curve's redshift.")
        from astropy.cosmology import Planck18
        mu = float(Planck18.distmod(full.redshift).value)
        return full.magnitude - mu, full.magnitude_err, "absolute magnitude (AB)", True
    return full.magnitude, full.magnitude_err, "apparent magnitude (AB)", True


def _data_curves(t, y, ok, bands, band_of, tgrid):
    """Each band's points interpolated on ``tgrid`` inside its own time span (for offsets)."""
    out = {}
    for b in bands:
        m = (band_of == b) & ok & np.isfinite(y)
        yb = np.full(tgrid.size, np.nan)
        if m.sum() >= 1:
            o = np.argsort(t[m])
            tb, vb = t[m][o], np.asarray(y, float)[m][o]
            inside = (tgrid >= tb[0]) & (tgrid <= tb[-1])
            yb[inside] = np.interp(tgrid[inside], tb, vb)
            if m.sum() == 1:
                yb[np.argmin(np.abs(tgrid - tb[0]))] = vb[0]
        out[b] = yb
    return out


@_styled
def plot_light_curve(lc, *, layout="report", quantity="apparent_mag", bands=None,
                     ncols=3, figsize=None, title=None, save=None, offset="auto"):
    """Report plot of a light curve. Returns the ``Axes`` array.

    See the module docstring for layouts, the ``quantity`` options, and the marker conventions.
    ``layout='report'`` returns the 2 panels (magnitude, flux); ``layout='grid'`` returns the
    ``nrows x ncols`` grid (unused cells hidden); ``layout='offset'`` returns one panel. The figure
    is ``np.ravel(axes)[0].figure``; it is left open in pyplot, so it appears exactly once in a
    notebook and ``plt.show()`` / ``plt.savefig`` still work.

    Parameters
    ----------
    lc : LightCurve
    layout : {"report", "grid", "offset"}, default "report"
    quantity : str, default "apparent_mag"
        What the grid and offset layouts show (see the module docstring). Flux densities are
        drawn in uJy, mJy or Jy, whichever suits the data.
    bands : str or list of str, optional
        Plot only these bands.
    ncols : int, default 3
        Columns of the grid layout.
    figsize : tuple, optional
    title : str, optional
        Default: the light curve's name.
    save : str or Path, optional
        Also write the figure there (300 dpi).
    offset : "auto", float or dict, default "auto"
        ``layout='offset'`` only: the shift between consecutive bands, blue at the top. Magnitudes:
        band k is drawn at ``m + k * offset``. Flux: band k is multiplied by
        ``10**(-k * offset)`` (``offset`` in dex) on a logarithmic axis, so every band keeps its
        shape. ``"auto"`` takes the smallest round step that keeps the bands apart; ``0`` overlays
        them; a dict ``{band: offset}`` sets each one (mag, or the exponent of ten).

    Returns
    -------
    numpy.ndarray of matplotlib.axes.Axes

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> import whisper_cbpf as wp
    >>> lc = wp.LightCurve(time=[1.0, 2.0, 4.0, 6.0], band=["ztfg", "ztfr", "ztfg", "ztfr"],
    ...                    magnitude=[19.0, 18.8, 19.2, 19.1], magnitude_err=[0.1] * 4)
    >>> axes = wp.plot_light_curve(lc)
    >>> len(axes), axes[0].get_ylabel()
    (2, 'apparent magnitude (AB)')
    >>> ax, = wp.plot_light_curve(lc, layout="offset", offset=1.0)
    >>> plt.close("all")
    """
    if bands is not None:
        lc = lc.select_bands(bands)
    full = lc.add_flux().add_mag()      # ensure both magnitude and flux are available
    band_list = _band_order(full.bands)
    colors = _band_colors(band_list)
    cat = _categories(full)
    t = np.asarray(full.time, float)
    band_of = np.asarray(full.band).astype(str)

    if layout == "report":
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=figsize or (8.6, 8.4),
                                 layout="constrained")
        ax_m, ax_f = axes
        fscale, flabel = _flux_unit(full.flux)
        merr = None if full.magnitude_err is None else np.asarray(full.magnitude_err, float)
        ferr = None if full.flux_err is None else np.asarray(full.flux_err, float) * fscale
        for b in band_list:
            m = band_of == b
            _scatter(ax_m, t[m], np.asarray(full.magnitude, float)[m],
                     None if merr is None else merr[m], cat[m], colors[b], label=b)
            _scatter(ax_f, t[m], np.asarray(full.flux, float)[m] * fscale,
                     None if ferr is None else ferr[m], cat[m], colors[b])
        ax_m.invert_yaxis()
        ax_m.set_ylabel("apparent magnitude (AB)")
        ax_f.set_ylabel(flabel)
        ax_f.set_xlabel(_time_label(full))
        _side_panel(ax_m, [({"marker": "o", "color": colors[b]}, b) for b in band_list]
                    + _marker_key(cat))

    elif layout == "grid":
        y, yerr, ylabel, invert = _quantity(full, quantity)
        nb = len(band_list)
        ncols = min(ncols, nb) or 1
        nrows = int(np.ceil(nb / ncols))
        size = figsize or (4.4 * ncols, 3.3 * nrows)
        _scale_for_width(size[0])
        fig, axes = plt.subplots(nrows, ncols, sharex=True, layout="constrained",
                                 figsize=size, squeeze=False)
        axflat = axes.ravel()
        for ax, b in zip(axflat, band_list):
            m = band_of == b
            _scatter(ax, t[m], np.asarray(y, float)[m], None if yerr is None else
                     np.asarray(yerr, float)[m], cat[m], colors[b])
            if invert:
                ax.invert_yaxis()
            ax.set_title(b)
        for ax in axflat[nb:]:
            ax.set_visible(False)
        fig.supxlabel(_time_label(full), fontsize=matplotlib.rcParams["axes.labelsize"])
        fig.supylabel(ylabel, fontsize=matplotlib.rcParams["axes.labelsize"])

    elif layout == "offset":
        y, yerr, ylabel, invert = _quantity(full, quantity)
        y = np.asarray(y, float)
        yerr = None if yerr is None else np.asarray(yerr, float)
        span = float(np.ptp(t)) or 1.0
        tgrid = np.linspace(t.min(), t.max(), 400)
        kind = "mag" if invert else "flux"
        view = y if invert else _log_view(y)               # flux offsets act on log10 F
        offs = _offsets(_data_curves(t, view, cat == "det", band_list, band_of, tgrid), kind,
                        offset)
        _scale_for_width((figsize or (8.6, 6.4))[0])
        fig, ax = plt.subplots(figsize=figsize or (8.6, 6.4), layout="constrained")
        entries, lim_v, lim_e = [], [], []
        for b in band_list:
            m = band_of == b
            yb = _shift(y[m], offs[b], kind)
            eb = None if yerr is None else (yerr[m] if invert else yerr[m] * 10.0 ** offs[b])
            if not invert:                                 # a log axis has no room for F <= 0
                yb = np.where(yb > 0, yb, np.nan)
            _scatter(ax, t[m], yb, eb, cat[m], colors[b])
            dm = cat[m] != "ul"                            # detections and low-S/N points
            lim_v.append(yb[dm])
            lim_e.append(np.zeros(dm.sum()) if eb is None else eb[dm])
            entries.append(({"marker": "o", "color": colors[b]},
                            _offset_label(b, offs[b], kind)))
        if invert:
            ax.invert_yaxis()
        else:
            ax.set_yscale("log")
            lim = _log_limits(np.concatenate(lim_v), np.concatenate(lim_e))
            if lim is not None:
                ax.set_ylim(*lim)
        ax.set_xlim(t.min() - 0.03 * span, t.max() + 0.03 * span)
        if invert:
            ax.set_ylabel(ylabel + (" + offset" if any(offs.values()) else ""))
        else:
            ax.set_ylabel(("scaled " if any(offs.values()) else "") + ylabel)
        ax.set_xlabel(_time_label(full))
        _side_panel(ax, entries + _marker_key(cat))
        axes = np.asarray([ax], dtype=object)

    else:
        raise ValueError(f"Unknown layout {layout!r} (use 'report', 'grid' or 'offset').")

    fig.suptitle(title or (full.name or "light curve"))
    _finish(fig, save)
    return axes


# --- posterior-predictive check --------------------------------------------------------------------

from .io.photometry import AB_ZEROPOINT_JY as _AB_ZP_JY


def _flux_to_quantity(flux, quantity):
    """Map model flux density [Jy] to the plotted quantity."""
    if quantity in ("flux", "flux_density"):
        return np.asarray(flux, float)
    return -2.5 * np.log10(np.clip(np.asarray(flux, float), 1e-300, None) / _AB_ZP_JY)   # AB mag


def _check_intervals(intervals):
    """Central credible levels in percent, widest first; each strictly between 0 and 100."""
    levels = sorted({float(i) for i in np.atleast_1d(intervals)}, reverse=True)
    bad = [i for i in levels if not 0.0 < i < 100.0]
    if bad or not levels:
        raise ValueError(f"intervals are central credible levels in percent, each strictly between "
                         f"0 and 100, e.g. (68, 95); got {intervals!r}.")
    return levels


#: Noise replicates per posterior draw when the bands include the fitted scatter.
_NOISE_REPLICATES = 16


def _fit_scatter(result, lc, model):
    """``(column, space)`` of the fit's free extra-scatter term sigma, or ``(None, None)``.

    The column is the one the fit recorded (``info['scatter_param']``), else the single posterior
    column that is neither a model parameter nor a diagnostic, as in
    :func:`whisper_cbpf.metrics.predictive_metrics`; the space (``'magnitude'`` or ``'flux'``) is the
    one the fit was scored in, else the one its likelihood resolves for ``lc``.
    """
    from .forecast import _model_of
    from .likelihood._numpy import resolve_space
    from .metrics._numpy import _resolve_scatter

    info = getattr(result, "info", None) or {}
    samples = getattr(result, "samples", None)
    if samples is None:
        return None, None
    m = _model_of(result, model)
    col, _ = _resolve_scatter(list(samples.columns), m, None, info.get("scatter_param", "auto"))
    if col is None:
        return None, None
    block = info.get("predictive_metrics") if isinstance(info.get("predictive_metrics"), dict) else {}
    space = block.get("space") or resolve_space(lc, info.get("space", "auto"))
    return col, space


def _ppc_draws(result, model, tgrid, band_list, n_draws, seed, scatter=(None, None)):
    """Flux density [Jy] of ``n_draws`` posterior draws per band over ``tgrid``:
    ``{band: array (n, len(tgrid))}``.

    Without ``scatter`` each row is a model curve (``n = n_draws``). With ``scatter=(column, space)``
    each draw is repeated :data:`_NOISE_REPLICATES` times with Gaussian noise of that draw's own
    sigma added in the fit's space (magnitudes or flux), so the quantiles are those of a new
    observation (posterior-predictive, model plus fitted scatter; Villar et al. 2017, Hogg, Bovy &
    Lang 2010). A replicate's noise is the same at every grid time, which keeps the band edges
    smooth; the quantiles at each time are unaffected.
    """
    from .forecast import _model_of

    m = _model_of(result, model)                # names model= when the fit's model is unknown here
    samples = result.samples
    cols = [c for c in m.parameters if c in samples.columns]
    draws = samples[cols].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(draws), size=min(n_draws, len(draws)), replace=len(draws) < n_draws)
    col, space = scatter
    if col is not None:
        sig = np.abs(samples[col].to_numpy(dtype=float)[idx])
        z = rng.standard_normal((len(idx), _NOISE_REPLICATES)) * sig[:, None]
    out = {}
    for b in band_list:
        gb = np.array([b] * len(tgrid))
        stack = np.empty((len(idx), len(tgrid)), dtype=float)
        for i, j in enumerate(idx):
            p = {c: float(draws[j, k]) for k, c in enumerate(cols)}
            stack[i] = np.asarray(m.predict(p, tgrid, gb), float)
        if col is not None:
            if space == "magnitude":           # m + sigma z  <=>  f * 10**(-0.4 sigma z)
                stack = (stack[:, None, :] * 10.0 ** (-0.4 * z[:, :, None]))
            else:
                stack = stack[:, None, :] + z[:, :, None]
            stack = stack.reshape(-1, len(tgrid))
        out[b] = stack
    return out


def _ppc_quantiles(stack, quantity, intervals, scale=1.0):
    """``(median, [(lo, hi) per interval])`` of a flux stack [Jy] in ``quantity`` (flux times
    ``scale``, or AB magnitude), the intervals in the order given."""
    # Quantiles are taken in flux and then mapped (the magnitude map is monotone, so they stay
    # quantiles). A flux quantile <= 0 (flux-space noise below zero) has no magnitude: it is NaN,
    # a band edge fainter than any magnitude, which draw_band runs off the axis.
    pct = [50.0] + [p for i in intervals for p in (50.0 - i / 2.0, 50.0 + i / 2.0)]
    q = np.nanpercentile(np.asarray(stack, float), pct, axis=0)
    if quantity in ("flux", "flux_density"):
        q = q * scale
        return q[0], [(q[1 + 2 * k], q[2 + 2 * k]) for k in range(len(intervals))]
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.where(q > 0, -2.5 * np.log10(np.where(q > 0, q, 1.0) / _AB_ZP_JY), np.nan)
    # the faint flux quantile is the larger magnitude: (bright, faint) keeps lo <= hi
    return m[0], [(m[2 + 2 * k], m[1 + 2 * k]) for k in range(len(intervals))]


def _ppc_curves(result, model, tgrid, band_list, quantity, n_draws, seed, intervals=(95.0,)):
    """Posterior-predictive curves per band over ``tgrid``: ``(median, [(lo, hi) per interval])``,
    the intervals in the order given."""
    draws = _ppc_draws(result, model, tgrid, band_list, n_draws, seed)
    return {b: _ppc_quantiles(s, quantity, intervals) for b, s in draws.items()}


def _data_limits(values, errors, invert, pad=0.08):
    """Axis limits covering the detections and their error bars, with a margin."""
    v = np.asarray(values, float)
    e = np.zeros_like(v) if errors is None else np.nan_to_num(np.asarray(errors, float))
    ok = np.isfinite(v)
    if not ok.any():
        return None
    lo, hi = float(np.min(v[ok] - e[ok])), float(np.max(v[ok] + e[ok]))
    d = (hi - lo) or 1.0
    lo, hi = lo - pad * d, hi + pad * d
    return (hi, lo) if invert else (lo, hi)


def _interval_key(levels, alphas, with_scatter=False):
    """Side-panel swatches for the shaded credible bands. ``with_scatter``: ``True`` when every
    fit's bands include its fitted scatter, or the list of the fits whose bands do (others are
    model only)."""
    if with_scatter is True:
        tail = r" (model $\oplus\,\sigma$)"
    elif with_scatter:
        tail = r" ($\oplus\,\sigma$: " + ", ".join(map(str, with_scatter)) + ")"
    else:
        tail = ""
    return [({"color": "0.35", "patch_alpha": min(1.0, a + 0.12)}, f"{lvl:g} %{tail}")
            for lvl, a in zip(levels, alphas)]


@_styled
def plot_ppc(results, lc, model=None, *, quantity="apparent_mag", layout="grid", panel_by="auto",
             n_draws=200, bands=None, tmin=None, tmax=None, ncols=None, colors=None, figsize=None,
             title=None, seed=0, save=None, intervals=(68, 95), offset="auto", show_params="auto",
             param_interval=68, param_labels=None, difference="auto", predictive="auto"):
    """Posterior-predictive check: the fitted model over the data, in magnitudes and/or flux.

    For each fit, draws ``n_draws`` posterior samples, evaluates the model on a smooth time grid, and
    shades the **68 % and 95 % bands** (the 16-84 and 2.5-97.5 percentiles; ``intervals=``) around
    the median curve, over the observed photometry and its 1-sigma error bars. When the fit has a
    free extra-scatter term :math:`\\sigma` (e.g. ``likelihood="gaussian_scatter"``) the bands are
    **posterior-predictive**: each draw's own :math:`\\sigma` is added as Gaussian noise in the
    space the fit was scored in, so about 68 % of the points should sit inside the 68 % band once
    their own error bars are allowed for. Without one, or with ``predictive="model"``, the bands
    are the model curve's own credible bands. Two layouts:

    * ``layout='grid'`` (default) — a grid of panels: ``panel_by='method'`` gives one panel per fit
      with all bands overlaid (band-coloured), ``panel_by='band'`` one panel per band with all fits
      overlaid (fit-coloured; band-coloured for a single fit). ``'auto'`` picks ``'method'`` when
      several fits are given, else ``'band'``.
    * ``layout='offset'`` — one panel per fit with every band shifted by a constant (``offset=``),
      bluest at the top, so each band's fit reads on its own.

    ``quantity='both'`` draws the magnitude and the flux-density version side by side (offset
    layout) or as two blocks of panels, magnitudes on top (grid layout). With a single fit a box beside the plot gives each
    fitted parameter as ``median`` with its ``param_interval`` % credible interval, in LaTeX
    (log10 for a LogUniform prior, as in :func:`plot_corner`).

    Parameters
    ----------
    results : SamplerResult | dict[str, SamplerResult] | list[SamplerResult]
        One or more fits. A dict keys the panels/legend by label; a list uses each result's sampler name.
    lc : LightCurve
        The observed data (its ``time`` / ``band`` grid and the plotted photometry).
    model : str | Model, optional
        Forward model; defaults to each result's ``.model``.
    quantity : str
        ``'apparent_mag'`` (default, inverted axis), ``'flux'`` (flux density in uJy, mJy or Jy,
        whichever suits the data) or ``'both'``.
    layout : str
        ``'grid'`` (default) or ``'offset'``.
    panel_by : str
        ``'auto'`` | ``'method'`` | ``'band'`` (grid layout).
    n_draws : int
        Posterior draws per fit used to build the predictive band.
    bands : list, optional
        Restrict to these bands (default: all bands in ``lc``, ordered blue to red).
    tmin, tmax : float, optional
        Time-axis limits (data units); the predictive grid spans this range.
    ncols : int, optional
        Grid columns (default: near-square).
    colors : dict, optional
        Override colours — by band (bands overlaid) or by fit label (``panel_by='band'``).
    intervals : sequence of float, default (68, 95)
        Central credible levels, in percent, shaded around the median (darker for the narrower).
    offset : "auto", float or dict, default "auto"
        Offset layout: the shift between consecutive bands, as in :func:`plot_light_curve`
        (magnitudes added; flux multiplied by ``10**(-k * offset)`` on a log axis). ``"auto"``
        takes the step from the data, so both figures shift a band alike.
    show_params : "auto" or bool, default "auto"
        The parameter box; ``"auto"`` shows it for a single fit.
    param_interval : float, default 68
        Credible level, in percent, of the errors in the parameter box.
    param_labels : dict, optional
        ``{parameter: "$LaTeX$"}`` replacing the symbols of :data:`PARAM_TEX`.
    difference : "auto" or bool, default "auto"
        Several fits in the grid layout by band: a panel under each band with every fit's median
        and credible bands minus the first fit's median, so the fits' differences and band widths
        are visible at their own scale. ``"auto"``: on for several fits.
    predictive : {"auto", "model", "observed"}, default "auto"
        What the bands show. ``"observed"``: the distribution of a new observation, the model
        draws plus the fitted scatter :math:`\\sigma` (needs a scatter column in the posterior).
        ``"model"``: the model curve only. ``"auto"``: ``"observed"`` for a fit with a scatter
        term, else ``"model"``. The key says which (``model ⊕ σ``).
    figsize, title, seed, save
        Presentation (``title`` defaults to the light curve's name; ``save`` writes 300 dpi) and the
        seed of the draws.

    Returns the 2-D ``nrows x ncols`` ``Axes`` array (unused cells hidden); with
    ``quantity='both'`` in the grid layout, a ``(2, nrows, ncols)`` array (magnitudes first). The
    figure is ``np.ravel(axes)[0].figure``; it is left open in pyplot, so it appears exactly once
    in a notebook.

    Examples
    --------
    >>> import numpy as np
    >>> import whisper_cbpf as wp
    >>> from whisper_cbpf.models.flare import flare_flux
    >>> t = np.linspace(0.5, 30.0, 40)
    >>> flux = flare_flux({"amplitude": 5.0, "rise_time": 3.0, "decay_time": 15.0}, t, None)
    >>> lc = wp.LightCurve(time=t, band=["r"] * 40, flux=flux, flux_err=np.full(40, 0.1))
    >>> res = wp.fit(lc, "flare", sampler="abc", n_simulations=2000, quantile=0.05, seed=0)
    >>> axes = wp.plot_ppc(res, lc)                       # 68 % and 95 % bands, magnitudes
    >>> len(axes[0, 0].collections) >= 2
    True
    >>> axes = wp.plot_ppc(res, lc, layout="offset", quantity="both")
    >>> axes.shape
    (1, 2)
    """
    q = quantity.lower()
    if q in ("flux", "flux_density"):
        quantities = ["flux"]
    elif q == "both":
        quantities = ["apparent_mag", "flux"]
    else:
        quantities = ["apparent_mag"]
    if layout not in ("grid", "offset"):
        raise ValueError(f"Unknown layout {layout!r} (use 'grid' or 'offset').")
    levels = _check_intervals(intervals)

    if hasattr(results, "samples"):                            # a single SamplerResult
        fits = {getattr(results, "sampler", "fit"): results}
    elif isinstance(results, dict):
        fits = dict(results)
    else:
        fits = {getattr(r, "sampler", f"fit{i}"): r for i, r in enumerate(results)}
    if panel_by == "auto":
        panel_by = "method" if len(fits) > 1 else "band"
    if layout == "offset":
        panel_by = "method"

    full = lc.add_flux().add_mag() if bands is None else \
        lc.select_bands(bands).add_flux().add_mag()
    band_list = _band_order(list(bands) if bands is not None else full.bands)
    t = np.asarray(full.time, float)
    obs_band = np.asarray(full.band).astype(str)
    cat = _categories(full)
    det = cat != "ul"
    fscale, flabel = _flux_unit(np.asarray(full.flux, float)[det] if det.any() else full.flux)
    obs = {"apparent_mag": (np.asarray(full.magnitude, float),
                            None if full.magnitude_err is None else
                            np.asarray(full.magnitude_err, float)),
           "flux": (np.asarray(full.flux, float) * fscale,
                    None if full.flux_err is None else np.asarray(full.flux_err, float) * fscale)}
    ylabels = {"apparent_mag": "apparent magnitude (AB)", "flux": flabel}
    lo_t = float(np.min(t)) if tmin is None else float(tmin)
    hi_t = float(np.max(t)) if tmax is None else float(tmax)
    tgrid = np.linspace(max(lo_t, 1e-3) if lo_t >= 0 else lo_t, hi_t, 300)

    if predictive not in ("auto", "model", "observed"):
        raise ValueError(f"predictive must be 'auto', 'model' or 'observed'; got {predictive!r}")
    scatter = {lbl: ((None, None) if predictive == "model" else _fit_scatter(r, full, model))
               for lbl, r in fits.items()}
    if predictive == "observed":
        missing = [lbl for lbl, (c, _) in scatter.items() if c is None]
        if missing:
            raise ValueError(f"predictive='observed' needs a fitted scatter term; {missing} have "
                             f"none. Fit with likelihood='gaussian_scatter', or use "
                             f"predictive='model'.")
    have = [lbl for lbl, (c, _) in scatter.items() if c is not None]
    with_scatter = True if len(have) == len(scatter) else have    # all, or the fits that do
    draws = {lbl: _ppc_draws(r, model, tgrid, band_list, n_draws, seed, scatter[lbl])
             for lbl, r in fits.items()}
    curves = {qn: {lbl: {b: _ppc_quantiles(s, qn, levels, fscale) for b, s in d.items()}
                   for lbl, d in draws.items()} for qn in quantities}
    # widest first, lightest; each narrower level is drawn over it, darker
    alphas = [0.14 + 0.16 * k for k in range(len(levels))]
    band_col = _band_colors(band_list)
    fit_col = {lbl: CORNER_PALETTE[i % len(CORNER_PALETTE)] for i, lbl in enumerate(fits)}
    if colors is not None:                     # keys name bands or fits; each overrides its own
        band_col.update({k: v for k, v in colors.items() if k in band_col})
        fit_col.update({k: v for k, v in colors.items() if k in fit_col})
    single = len(fits) == 1
    if difference == "auto":
        difference = not single
    compare = bool(difference) and layout == "grid" and panel_by == "band" and not single
    if compare:                                  # several fits: shade more, so the bands show
        alphas = [min(0.6, 1.6 * a) for a in alphas]
    if show_params == "auto":
        show_params = single
    box = None
    if show_params:
        lbl0, r0 = next(iter(fits.items()))
        try:
            box = _param_lines(r0, model, float(param_interval), param_labels)
        except Exception:                  # no recorded model: the box is optional
            box = None
    box_title = f"median, {float(param_interval):g} % interval" if box else None

    def draw_band(ax, tg, med, lohi, color, ys, yerr, catb, tb, off, data_color=None, ls="-",
                  kind="mag", edge=False):
        def sh(v):
            v = _shift(v, off, kind)
            return v if kind != "flux" or not log_flux else np.where(v > 0, v, np.nan)

        def faint_edge(v):
            # a band edge with no flux (the noise reaches zero flux there) runs off the faint end
            # of the axis, so the band keeps its bright edge instead of vanishing
            v = sh(v)
            if kind != "flux":
                return np.where(np.isfinite(v), v, np.nanmax(sh(med)) + 50.0)
            if log_flux:
                pos = sh(med)[np.isfinite(sh(med))]
                return np.where(np.isfinite(v), v, 1e-6 * pos.min() if pos.size else np.nan)
            return v
        for (lo, hi), a in zip(lohi, alphas):
            ax.fill_between(tg, faint_edge(lo), faint_edge(hi), color=color, alpha=a, lw=0,
                            zorder=1)
        if edge and lohi:                       # outline the widest band so its width shows
            lo, hi = lohi[0]
            for v in (lo, hi):
                ax.plot(tg, sh(v), color=color, ls=ls, lw=0.35 * matplotlib.rcParams[
                    "lines.linewidth"], alpha=0.9, zorder=2)
        # a thinner median than the global line width, so a narrow band still shows around it
        ax.plot(tg, sh(med), color=color, ls=ls, lw=0.65 * matplotlib.rcParams["lines.linewidth"],
                zorder=3)
        if ys is not None:
            e = None if yerr is None else (yerr if kind != "flux" else yerr * 10.0 ** off)
            _scatter(ax, tb, sh(ys), e, catb, data_color or color)

    log_flux = layout == "offset"                  # flux offsets are factors, on a log axis
    fig_title = title or (full.name or lc.name or "light curve")
    pad = 0.03 * ((tgrid[-1] - tgrid[0]) or 1.0)
    xlim = (tgrid[0] - pad, tgrid[-1] + pad)             # no point cut in half by the frame

    if layout == "offset":
        nq = len(quantities)
        size = figsize or (7.0 * nq + 2.6, 5.8 * len(fits))
        _scale_for_width(size[0])
        fig, axes = plt.subplots(len(fits), nq, squeeze=False, sharex=True, layout="constrained",
                                 figsize=size)
        for col, qn in enumerate(quantities):
            invert = qn != "flux"
            ys, ye = obs[qn]
            kind = "mag" if invert else "flux"
            # from the data, as in plot_light_curve, so both figures shift a band alike; flux
            # bands are scaled by powers of ten on a log axis
            offs = _offsets(_data_curves(t, ys if invert else _log_view(ys), cat == "det",
                                         band_list, obs_band, np.linspace(t.min(), t.max(), 400)),
                            kind, offset)
            for row, lbl in enumerate(fits):
                ax = axes[row, col]
                lim_v, lim_e = [], []
                for b in band_list:
                    med, lohi = curves[qn][lbl][b]
                    sel = obs_band == b
                    draw_band(ax, tgrid, med, lohi, band_col[b], ys[sel],
                              None if ye is None else ye[sel], cat[sel], t[sel], offs[b],
                              kind=kind)
                    dsel = sel & det
                    lim_v.append(_shift(ys[dsel], offs[b], kind))
                    e_ = np.zeros(dsel.sum()) if ye is None else ye[dsel]
                    lim_e.append(e_ if invert else e_ * 10.0 ** offs[b])
                if invert:
                    lim = _data_limits(np.concatenate(lim_v), np.concatenate(lim_e), invert)
                else:
                    ax.set_yscale("log")
                    lim = _log_limits(np.concatenate(lim_v), np.concatenate(lim_e))
                if lim is not None:
                    ax.set_ylim(*lim)
                if not single:
                    ax.set_title(lbl)
                ax.set_ylabel(ylabels[qn] + (" + offset" if any(offs.values()) else "")
                              if invert else ("scaled " if any(offs.values()) else "")
                              + ylabels[qn])
            entries = [({"color": band_col[b], "line": True, "marker": "o"},
                        _offset_label(b, offs[b], kind))
                       for b in band_list] + _interval_key(levels, alphas, with_scatter) + _marker_key(cat)
            last = col == nq - 1
            _side_panel(axes[0, col], entries, box if last else None, box_title if last else None)
        for ax in axes[-1]:
            ax.set_xlabel(_time_label(full))
        ax.set_xlim(*xlim)
        fig.suptitle(fig_title)
        out = axes
    else:
        panels = list(fits) if panel_by == "method" else band_list
        ncols = ncols or int(np.ceil(np.sqrt(len(panels))))
        nrows = int(np.ceil(len(panels) / ncols))
        nq = len(quantities)
        size = figsize or (4.0 * ncols + 2.8, 3.3 * nrows * nq * (1.45 if compare else 1.0))
        _scale_for_width(size[0])
        fig = plt.figure(figsize=size, layout="constrained")
        # one grid for every block (one block of rows per quantity); a narrow last column,
        # spanning every row, carries the key and the parameter box
        rows_per = 2 if compare else 1              # a compared panel has its difference row
        gs = fig.add_gridspec(nq * nrows * rows_per, ncols + 1,
                              width_ratios=[1.0] * ncols + [0.02],
                              height_ratios=[3.0, 1.4] * (nq * nrows) if compare else None)
        short = {"apparent_mag": r"$m_{\rm AB}$ [mag]", "flux": flabel} if compare else ylabels
        own_y = panel_by == "band"                      # one band per panel: its own y range
        blocks, first = [], None
        ref = next(iter(fits))
        for qi, qn in enumerate(quantities):
            invert = qn != "flux"
            ys, ye = obs[qn]
            axes = np.empty((nrows, ncols), dtype=object)
            diffs = np.empty((nrows, ncols), dtype=object)
            for r_ in range(nrows):
                for c_ in range(ncols):
                    row = (qi * nrows + r_) * rows_per
                    ax = fig.add_subplot(gs[row, c_], sharex=first,
                                         sharey=None if own_y or r_ == c_ == 0 else axes[0, 0])
                    first = first if first is not None else ax
                    axes[r_, c_] = ax
                    if compare:                         # below it: fit - reference
                        diffs[r_, c_] = fig.add_subplot(
                            gs[row + 1, c_], sharex=first,
                            sharey=None if r_ == c_ == 0 else diffs[0, 0])
            axflat, dflat = axes.ravel(), diffs.ravel()
            for i_, ax in enumerate(axflat):            # tick labels on the outer panels only
                r_, c_ = divmod(i_, ncols)
                outer = not (qi < nq - 1 or (r_ + 1) * ncols + c_ < len(panels))
                low = dflat[i_] if compare else ax
                if compare:
                    ax.tick_params(labelbottom=False)
                if not outer:
                    low.tick_params(labelbottom=False)
                if c_ > 0:
                    if not own_y:
                        ax.tick_params(labelleft=False)
                    if compare:
                        low.tick_params(labelleft=False)
            lim_v, lim_e, dlim = [], [], []
            for ax, panel in zip(axflat, panels):
                if panel_by == "method":
                    for b in band_list:
                        med, lohi = curves[qn][panel][b]
                        sel = obs_band == b
                        draw_band(ax, tgrid, med, lohi, band_col[b], ys[sel],
                                  None if ye is None else ye[sel], cat[sel], t[sel], 0.0)
                    if qi == 0:
                        ax.set_title(panel)
                else:                                          # panel_by == 'band'
                    b = panel
                    sel = obs_band == b
                    ref_med = curves[qn][ref][b][0]
                    for k, lbl in enumerate(fits):
                        med, lohi = curves[qn][lbl][b]
                        c = (fit_col[lbl] if colors is not None and lbl in colors
                             else band_col[b]) if single else fit_col[lbl]
                        ls_k = _CORNER_LINESTYLES[k % len(_CORNER_LINESTYLES)]
                        draw_band(ax, tgrid, med, lohi, c, None, None, None, None, 0.0,
                                  ls=ls_k, edge=not single)
                        if compare:
                            dax = dflat[list(panels).index(b)]
                            if invert:                  # magnitudes: a difference in mag
                                rel = lambda v: v - ref_med               # noqa: E731
                            else:                       # flux: a fraction of the reference
                                with np.errstate(divide="ignore", invalid="ignore"):
                                    safe = np.where(ref_med > 0, ref_med, np.nan)
                                rel = lambda v, r=safe: (v - r) / r        # noqa: E731
                            draw_band(dax, tgrid, rel(med),
                                      [(rel(lo), rel(hi)) for lo, hi in lohi], c,
                                      None, None, None, None, 0.0, ls=ls_k, edge=True)
                            in_data = (tgrid >= t.min()) & (tgrid <= t.max())
                            for lo, hi in lohi[:1]:
                                dev = np.abs(np.concatenate([rel(lo)[in_data],
                                                             rel(hi)[in_data]]))
                                dlim.append(np.nanmax(dev[np.isfinite(dev)])
                                            if np.isfinite(dev).any() else 0.0)
                    _scatter(ax, t[sel], ys[sel], None if ye is None else ye[sel], cat[sel],
                             band_col[b] if single else "0.25")
                    ax.set_title(b)
                    # this band's data and every model curve over the data's time span
                    dsel = sel & det
                    vals = [ys[dsel]]
                    errs = [np.zeros(dsel.sum()) if ye is None else ye[dsel]]
                    span_ = (tgrid >= t.min()) & (tgrid <= t.max())
                    edge = (np.nanmax(ys[dsel]) + 2.5) if invert and dsel.any() else np.inf
                    for lbl in fits:
                        mv = curves[qn][lbl][b][0][span_]
                        mv = mv[np.isfinite(mv) & ((mv <= edge) if invert else (mv >= 0))]
                        vals.append(mv)
                        errs.append(np.zeros(mv.size))
                    lim_b = _data_limits(np.concatenate(vals), np.concatenate(errs), invert)
                    if lim_b is not None:
                        ax.set_ylim(*lim_b)
                lim_v.append(ys[det])
                lim_e.append(np.zeros(det.sum()) if ye is None else ye[det])
            lim = _data_limits(np.concatenate(lim_v), np.concatenate(lim_e), invert)
            if lim is not None and not own_y:
                axflat[0].set_ylim(*lim)                # sharey: one call sets every panel
            if own_y and invert:
                for ax in axflat[:len(panels)]:
                    if not ax.yaxis_inverted():
                        ax.invert_yaxis()
            for ax in axflat[len(panels):]:
                ax.set_visible(False)
            if compare:
                top_ = 1.15 * (max(dlim) if dlim else 0.0) or 0.05
                dflat[0].set_ylim(top_, -top_) if invert else dflat[0].set_ylim(-top_, top_)
                for i_, dax in enumerate(dflat):
                    if i_ >= len(panels):
                        dax.set_visible(False)
                        continue
                    dax.axhline(0.0, color="0.3", lw=1.0, zorder=0)
                    dax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, symmetric=True))
                for r_ in range(nrows):
                    diffs[r_, 0].set_ylabel(r"$\Delta m$ [mag]" if invert else
                                            r"$\Delta F_\nu / F_\nu$")
            if nq > 1 or compare:                       # each row names its own quantity
                for r_ in range(nrows):
                    axes[r_, 0].set_ylabel(short[qn])
            blocks.append(axes)
        if nq == 1 and not compare:
            fig.supylabel(ylabels[quantities[0]], fontsize=matplotlib.rcParams["axes.labelsize"])
        fig.supxlabel(_time_label(full), fontsize=matplotlib.rcParams["axes.labelsize"])
        if panel_by == "method":
            entries = [({"color": band_col[b], "line": True, "marker": "o"}, b) for b in band_list]
        elif single:
            entries = [({"color": "0.25", "line": True}, "median")]
        else:
            entries = [({"color": fit_col[lbl], "line": True, "patch_alpha": alphas[-1],
                         "ls": _CORNER_LINESTYLES[k % len(_CORNER_LINESTYLES)]}, str(lbl))
                       for k, lbl in enumerate(fits)]
            entries.append(({"marker": "o", "color": "0.25"}, "data"))
        entries += _interval_key(levels, alphas, with_scatter) + _marker_key(cat)
        if compare:
            entries.append(({"color": "0.3", "line": True, "lw": 0.9},
                            f"edge of the {levels[0]:g} % band"))
            if "apparent_mag" in quantities:
                entries.append(({}, f"\u0394m: fit \u2212 {ref} median"))
            if "flux" in quantities:
                entries.append(({}, f"\u0394F/F: fit / {ref} median \u2212 1"))
        first.set_xlim(*xlim)                           # sharex: every panel
        if ncols > 1:                                   # no tick label where two columns meet
            _inner_ticks(first.xaxis, xlim, n=4, keep=0.86)
        side = fig.add_subplot(gs[:, -1])               # after the panels: fig.axes[0] is a panel
        side.axis("off")
        _side_panel(side, entries, box, box_title, x=0.0)
        fig.suptitle(fig_title)
        out = blocks[0] if nq == 1 else np.asarray(blocks, dtype=object)
    _finish(fig, save)
    return out


# --- coverage-calibration curve --------------------------------------------------------------------

@_styled
def plot_calibration(results, lc, model=None, *, levels=(0.5, 0.68, 0.8, 0.9, 0.95, 0.99),
                     space="auto", per_band=False, n_draws=400, colors=None, figsize=None,
                     title=None, seed=0, save=None):
    """Coverage-calibration curve (reliability / pp-plot) for one or more fits.

    For each nominal credible level, plots the **empirical** posterior-predictive coverage — the
    fraction of observations inside the central predictive interval (model + observation noise) — against
    the nominal level. A well-calibrated fit lies on the diagonal; below ⇒ over-confident (intervals too
    narrow), above ⇒ under-confident. Coverage is computed by
    :func:`whisper_cbpf.metrics.predictive_metrics`.

    ``results`` is a `SamplerResult`, a `{label: result}` dict, or a list. With ``per_band=True`` a
    single fit is broken out into one line per band. Returns the ``Axes``; its figure (``ax.figure``) is
    left open in pyplot, so it appears exactly once in a notebook.

    Parameters
    ----------
    results : SamplerResult, dict or list
    lc : LightCurve
        The data the fits were run on.
    model : str or Model, optional
        Default: each fit's own model.
    levels : sequence of float
        Nominal credible levels.
    space : str, default "auto"
    per_band : bool, default False
    n_draws : int, default 400
    colors, figsize, title, save, seed
        Presentation, and the seed of the predictive draws.

    Returns
    -------
    matplotlib.axes.Axes

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import whisper_cbpf as wp
    >>> t = np.linspace(0.5, 30.0, 30)
    >>> truth = {"amplitude": 5.0, "rise_time": 3.0, "decay_time": 15.0}
    >>> flux = wp.get_model("flare").predict(truth, t) + np.random.default_rng(1).normal(0, 0.2, 30)
    >>> lc = wp.LightCurve(time=t, band=["r"] * 30, flux=flux, flux_err=np.full(30, 0.2))
    >>> res = wp.fit(lc, "flare", sampler="nested", nlive=100, seed=0)
    >>> ax = wp.plot_calibration(res, lc, n_draws=100)
    >>> bool(ax.get_xlim()[1] <= 1.05)
    True
    >>> plt.close("all")
    """
    from .metrics import predictive_metrics

    _safe_usetex()
    if hasattr(results, "samples"):
        fits = {getattr(results, "sampler", "fit"): results}
    elif isinstance(results, dict):
        fits = dict(results)
    else:
        fits = {getattr(r, "sampler", f"fit{i}"): r for i, r in enumerate(results)}

    fig, ax = plt.subplots(figsize=figsize or (6.4, 6.2))
    ax.plot([0, 1], [0, 1], ls="--", color="0.5", lw=1.5, label="perfect calibration")
    palette = colors or CORNER_PALETTE

    def _line(cov_list, label, color, **kw):
        nominal = [c["nominal"] for c in cov_list]
        empirical = [c["empirical"] for c in cov_list]
        ax.plot(nominal, empirical, marker="o", ms=7, color=color, label=label, **kw)

    if per_band and len(fits) == 1:
        (lbl, r), = fits.items()
        pm = predictive_metrics(r, lc, model=model, space=space, levels=levels, n_draws=n_draws, seed=seed)
        _line(pm["coverage"]["overall"], "overall", "black", lw=3.0)
        band_items = list(pm["coverage"]["bands"].items())
        for i, (b, cov) in enumerate(band_items):
            _line(cov, b, palette[i % len(palette)], lw=2.0, alpha=0.9)
    else:
        for i, (lbl, r) in enumerate(fits.items()):
            pm = predictive_metrics(r, lc, model=model, space=space, levels=levels, n_draws=n_draws,
                                    seed=seed)
            _line(pm["coverage"]["overall"], lbl, palette[i % len(palette)])

    ax.set_xlabel("nominal credible level")
    ax.set_ylabel("empirical coverage")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    ax.set_title(title or (getattr(lc, "name", None) or "coverage calibration"))
    fig.tight_layout()
    _finish(fig, save)
    return ax


# --- corner plot -----------------------------------------------------------------------------------

#: Palette for overlaid posteriors and fits: dark blue, green and light purple first (every pair
#: of the three keeps a colour-vision-deficiency distance >= 16 and a normal-vision distance >= 28,
#: OKLab x100, on white: blue and purple differ in lightness, which survives colour blindness),
#: then orange and olive brown for a 4th and 5th posterior (worst pair 6.6, so each colour is also
#: paired with its own line style, ``_CORNER_LINESTYLES``).
CORNER_PALETTE = ["#1d4f9c", "#1b9e5a", "#c07ad8", "#eb6834", "#7a5c00"]
_CORNER_LINESTYLES = ["-", "--", "-.", ":"]       # 4 styles x 5 colours: 20 distinct pairs


def _max_likelihood_draw(posterior, frame):
    """``{parameter: value}`` of the highest-likelihood draw: a fit's ``best_params``, a sample
    table's row with the largest ``log_likelihood`` (or ``logl``), else None."""
    bp = getattr(posterior, "best_params", None) if hasattr(posterior, "samples") else None
    if isinstance(bp, dict) and bp:
        return dict(bp)
    for col in ("log_likelihood", "logl", "loglike"):
        if col in getattr(frame, "columns", []):
            ll = np.asarray(frame[col], float)
            if np.isfinite(ll).any():
                return frame.iloc[int(np.nanargmax(ll))].to_dict()
    return None


def _fmt_plain(v):
    """A table number: four significant figures, one decimal for numbers >= 1000 (an MJD keeps
    its tenths), a power of ten outside 1e-3 .. 1e7."""
    v = float(v)
    if not np.isfinite(v):
        return "--"
    a = abs(v)
    if a and (a < 1e-3 or a >= 1e7):
        e = int(math.floor(math.log10(a)))
        return rf"${v / 10 ** e:.2f}\times10^{{{e}}}$"
    if a >= 1e3:
        return f"{v:.1f}".replace("-", "\u2212")
    return np.format_float_positional(v, precision=4, unique=False, fractional=False,
                                      trim="k").replace("-", "\u2212")


def _corner_key(fig, axes, handles, note, labels, colors, disp, parameters, log_params, ml,
                show_table=True):
    """The legend and the maximum-likelihood table of a corner plot, in its empty upper-right
    triangle (from 6 parameters up) or beside the figure."""
    k = len(parameters)
    rc = matplotlib.rcParams
    big = 1.25 * rc["axes.labelsize"]
    if k >= 9:                                   # rows 0..r, columns r+2..k-1 are empty
        r = (k - 3) // 2
        c = r + 2
        p0, p1, p2 = (axes[0, c].get_position(), axes[0, k - 1].get_position(),
                      axes[r, c].get_position())
        rect = [p0.x0, p2.y0, p1.x1 - p0.x0, p0.y1 - p2.y0]
    else:
        rect = [1.02, 0.25, 0.55, 0.73]
    holder = fig.add_axes(rect, label="corner key")
    holder.axis("off")
    leg = holder.legend(handles=handles, loc="upper right", frameon=True, fontsize=big,
                        title=note, title_fontsize=1.1 * rc["legend.fontsize"], handlelength=2.6)
    if not show_table:
        return holder
    rows = []
    for p, lab in zip(parameters, disp):
        cells = []
        for d in ml:
            v = np.nan if d is None or p not in d else float(d[p])
            if p in log_params and np.isfinite(v):
                v = np.log10(v) if v > 0 else np.nan
            cells.append(_fmt_plain(v))
        rows.append(cells)
    fs = 1.2 * rc["axes.labelsize"]
    fig.canvas.draw()                            # where the legend ends, for the table below it
    lb = leg.get_window_extent(fig.canvas.get_renderer()).transformed(
        holder.transAxes.inverted())
    top = max(0.05, lb.y0 - 0.06)
    holder_pt = holder.get_window_extent(fig.canvas.get_renderer()).height * 72.0 / fig.dpi
    height = min(top, 2.2 * fs * (len(rows) + 1) / max(holder_pt, 1.0))   # 2.2 x font per row
    tab = holder.table(cellText=rows, rowLabels=disp, colLabels=list(labels),
                       bbox=[0.3, top - height, 0.7, height], cellLoc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(fs)
    for (i, j), cell in tab.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_linewidth(1.5)
        if i == 0 and j >= 0:                    # header: the posterior's own colour
            cell.set_facecolor(colors[j])
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        elif j == -1:                            # parameter names
            cell.set_facecolor("#e4e9f2")
            cell.get_text().set_ha("right")
            cell.PAD = 0.04
        else:                                    # values: light stripes, row by row
            cell.set_facecolor("#f4f6fa" if i % 2 else "white")
    holder.text(1.0, top + 0.01, "maximum-likelihood draw", transform=holder.transAxes,
                ha="right", va="bottom", fontsize=rc["axes.labelsize"], style="italic")
    return holder


def _inner_ticks(axis, lim, n=3, keep=0.8):
    """At most ``n`` round major ticks, all inside the central ``keep`` of the axis range."""
    from matplotlib.ticker import FixedLocator, MaxNLocator

    lo, hi = sorted(float(v) for v in lim)
    edge = 0.5 * (1.0 - keep) * (hi - lo)
    for nb in (n, n + 1, n + 2):             # a finer step if the round ticks miss the centre
        ticks = [v for v in MaxNLocator(nb).tick_values(lo, hi) if lo + edge <= v <= hi - edge]
        if len(ticks) >= 2:
            break
    axis.set_major_locator(FixedLocator(ticks))


def _posterior_to_frame(p, parameters):
    """Coerce one posterior (SamplerResult / DataFrame / dict / 2-D array) to (DataFrame, label)."""
    import pandas as pd

    if hasattr(p, "samples") and hasattr(p, "sampler"):        # SamplerResult
        # only the model's parameters: not bookkeeping columns such as ABC's acceptance
        # ``distance`` or a sampler's ``log_likelihood``
        names = [c for c in (getattr(p, "parameters", None) or []) if c in p.samples.columns]
        return (p.samples[names] if names else p.samples), str(p.sampler)
    if isinstance(p, pd.DataFrame):
        return p, None
    if isinstance(p, dict):
        return pd.DataFrame(p), None
    arr = np.asarray(p, dtype=float)
    if parameters is None or arr.ndim != 2 or arr.shape[1] != len(parameters):
        raise ValueError("array posteriors need a matching `parameters` list (one name per column).")
    return pd.DataFrame(arr, columns=list(parameters)), None


def _prior_from_record(rec):
    """A :class:`~whisper_cbpf.priors.Prior` rebuilt from ``provenance["model"]["prior"]``, or None."""
    from .priors import Fixed, LogUniform, Normal, Prior, TruncatedNormal, Uniform

    params = (rec or {}).get("parameters") if isinstance(rec, dict) else None
    if not params:
        return None
    build = {"Uniform": lambda r: Uniform(r["low"], r["high"]),
             "LogUniform": lambda r: LogUniform(r["low"], r["high"]),
             "Normal": lambda r: Normal(r["mu"], r["sigma"]),
             "TruncatedNormal": lambda r: TruncatedNormal(r["mu"], r["sigma"], r["low"], r["high"]),
             "Fixed": lambda r: Fixed(r["value"])}
    dists = {}
    for name, r in params.items():
        try:
            dists[name] = build[r["type"]](r)
        except (KeyError, TypeError, ValueError):
            return None                          # a family this reader does not know: no guess
    return Prior(dists)


def _fit_prior(result, prior=None):
    """The prior of a fit: ``prior`` if given, else the one recorded with it, else its model's."""
    if prior is not None:
        return prior
    prov = getattr(result, "provenance", None)
    rec = ((prov.get("model") or {}).get("prior")) if isinstance(prov, dict) else None
    recorded = _prior_from_record(rec)
    if recorded is not None:
        return recorded
    from .samplers.base import fitted_model
    try:
        return fitted_model(result).default_prior
    except (KeyError, TypeError):
        return None


def _log_uniform_names(prior):
    return {n for n, d in getattr(prior, "distributions", {}).items()
            if type(d).__name__ == "LogUniform"}


@_styled
def plot_corner(posteriors, *, labels=None, parameters=None, colors=None, truths=None,
                bins=30, levels=(0.39, 0.86), smooth=1.0, log_params="auto", title=None,
                legend_loc="upper right", save=None, title_interval=99, show_titles=True,
                param_labels=None, ml_table=True, **corner_kwargs):
    """Overlay one or more posteriors on a single publication-ready corner plot.

    A thin, well-styled wrapper over :mod:`corner` for comparing posteriors (e.g. several samplers on
    the same data): shared per-parameter ranges so the panels align, a distinct colour and line
    style per posterior (:data:`CORNER_PALETTE`, checked for colour-blind readers), contour lines
    (not filled) so overlaps stay readable, LaTeX axis labels (:data:`PARAM_TEX`), and above each
    histogram every posterior's median with its ``title_interval`` % credible interval, in that
    posterior's colour.

    Parameters
    ----------
    posteriors : sequence
        Each item is a :class:`~whisper_cbpf.samplers.base.SamplerResult`, a ``pandas.DataFrame`` of
        samples, a ``{name: array}`` dict, or a 2-D array (then pass ``parameters`` for the columns).
    labels : sequence of str, optional
        Legend label per posterior (defaults to each ``SamplerResult``'s sampler name, else
        ``"posterior i"``).
    parameters : sequence of str, optional
        Parameters (columns) to plot, in order. Defaults to the columns common to every posterior.
    colors : sequence, optional
        One colour per posterior; defaults to :data:`CORNER_PALETTE`.
    truths : dict | sequence, optional
        Reference values drawn once as dashed black lines (a dict is keyed by parameter name).
    bins, smooth : int, float
        Histogram bins and Gaussian contour smoothing.
    levels : tuple
        2-D enclosed-probability contour levels (default ``(0.39, 0.86)`` ≈ 1σ/2σ in 2-D).
    log_params : "auto" or sequence of str, default "auto"
        Parameters to display on a ``log10`` axis (samples are log10-transformed; the label reads
        ``log10(symbol / unit)``). ``"auto"``: those with a LogUniform prior in any
        ``SamplerResult`` given (the prior recorded with the fit, else its model's default), none
        for plain sample tables; ``None`` or ``[]``: none.
    title : str, optional
        Figure suptitle.
    save : str, optional
        If given, save the figure there (PNG, 300 dpi).
    title_interval : float, default 99
        Credible level, in percent, of the interval written above each histogram.
    show_titles : bool, default True
        Write the medians and intervals above the histograms.
    param_labels : dict, optional
        ``{parameter: "$LaTeX$"}`` replacing the axis labels of :data:`PARAM_TEX`.
    ml_table : bool, default True
        Beside the legend, a table of each posterior's maximum-likelihood draw (a fit's
        ``best_params``; for a sample table, its row with the largest ``log_likelihood``), in the
        plotted coordinates (log10 where the axis is log10).
    legend_loc : str, default "upper right"
        Kept for compatibility and no longer used: the legend sits with the maximum-likelihood
        table, in the empty upper-right triangle (9 or more parameters) or beside the figure.

    Returns
    -------
    numpy.ndarray of matplotlib.axes.Axes
        The ``K x K`` corner axes in :mod:`corner`'s row-major layout (``axes[i, j]`` is row ``i``,
        column ``j``; the other triangle is blank). The legend and the maximum-likelihood table
        sit on one more, invisible axes (``fig.axes[-1]``, label ``"corner key"``). The figure is ``np.ravel(axes)[0].figure``;
        it is left open in pyplot, so it appears exactly once in a notebook.

    Examples
    --------
    >>> import whisper_cbpf as wp
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> a = pd.DataFrame({"mej": 10 ** rng.normal(-2, 0.3, 500), "vej": rng.normal(0.2, 0.02, 500)})
    >>> b = pd.DataFrame({"mej": 10 ** rng.normal(-1.8, 0.3, 500), "vej": rng.normal(0.22, 0.02, 500)})
    >>> axes = wp.plot_corner([a, b], labels=["ABC", "MCMC"], log_params=["mej"])
    >>> axes.shape
    (2, 2)
    >>> print(axes[1, 0].get_xlabel())
    $\\log_{10}(M_{\\rm ej}/M_\\odot)$

    With fits (``SamplerResult``), ``log_params="auto"`` puts every LogUniform-prior parameter on a
    log axis: ``wp.plot_corner([res_abc, res_mcmc], labels=["ABC", "MCMC"])``.
    """
    import corner
    from matplotlib.lines import Line2D

    if not len(posteriors):
        raise ValueError("plot_corner needs at least one posterior.")
    if not 0.0 < float(title_interval) < 100.0:
        raise ValueError(f"title_interval is a credible level in percent, strictly between 0 and "
                         f"100; got {title_interval!r}.")
    frames, auto_labels = [], []
    for i, p in enumerate(posteriors):
        frame, lab = _posterior_to_frame(p, parameters)
        frames.append(frame)
        auto_labels.append(lab or f"posterior {i + 1}")
    labels = list(labels) if labels is not None else auto_labels

    if parameters is None:
        parameters = [c for c in frames[0].columns if all(c in f.columns for f in frames)]
        if not parameters:
            raise ValueError("posteriors share no common parameter columns; pass parameters=...")
    if isinstance(log_params, str) and log_params == "auto":
        log_params = set()
        for p in posteriors:
            if hasattr(p, "samples") and hasattr(p, "sampler"):
                log_params |= _log_uniform_names(_fit_prior(p))
    elif isinstance(log_params, str):
        raise ValueError(f"log_params is 'auto', None or a list of parameter names; got "
                         f"{log_params!r}.")
    log_params = set(log_params or []) & set(parameters)
    disp = [_param_label(p, p in log_params, param_labels) for p in parameters]

    def _array(frame):
        return np.column_stack([
            np.log10(np.asarray(frame[p], float)) if p in log_params else np.asarray(frame[p], float)
            for p in parameters])

    samples = [_array(f) for f in frames]
    union = np.vstack(samples)
    rng = []
    for j in range(union.shape[1]):
        # each posterior's own 0.1-99.9 % range, so no overlaid posterior is cut at an edge
        los, his = [], []
        for X in samples:
            col = X[:, j][np.isfinite(X[:, j])]
            if col.size:
                los.append(np.percentile(col, 0.1)); his.append(np.percentile(col, 99.9))
        lo, hi = (min(los), max(his)) if los else (0.0, 1.0)
        pad = 0.03 * (hi - lo)
        rng.append((lo - pad, hi + pad) if hi > lo else (lo - 0.5, hi + 0.5))

    if colors is None:
        colors = [CORNER_PALETTE[i % len(CORNER_PALETTE)] for i in range(len(samples))]
    styles = [_CORNER_LINESTYLES[i % len(_CORNER_LINESTYLES)] for i in range(len(samples))]
    if isinstance(truths, dict):
        truths = [(np.log10(truths[p]) if p in log_params else truths[p]) if p in truths else None
                  for p in parameters]

    k = len(parameters)
    # corner's layout with 2.4 in panels; text grows at most 1.3x, so long axis labels such as
    # log10(M_BH/M_sun) still fit under their own column
    side_in = 2.4 * k + 0.12 * (k - 1) + 1.7
    _scale_for_width(side_in, cap=1.3)
    label_size = matplotlib.rcParams["axes.labelsize"]
    base = dict(bins=bins, smooth=smooth, range=rng, plot_datapoints=False, plot_density=False,
                fill_contours=False, levels=levels, max_n_ticks=3, labelpad=0.06,
                label_kwargs=dict(fontsize=label_size))
    base.update(corner_kwargs)
    fig, _ = plt.subplots(k, k, figsize=(side_in, side_in))
    for i, X in enumerate(samples):
        fig = corner.corner(
            X, fig=fig, color=colors[i], labels=disp,
            hist_kwargs=dict(density=True, color=colors[i], histtype="step",
                             lw=0.9 * matplotlib.rcParams["lines.linewidth"]),
            contour_kwargs=dict(colors=colors[i], linestyles=[styles[i]],
                                linewidths=0.85 * matplotlib.rcParams["lines.linewidth"]),
            truths=truths if i == 0 else None, truth_color="0.1",
            truth_kwargs=dict(lw=1.6, ls="--"), **base)
    axes = np.asarray(fig.get_axes(), dtype=object).reshape(k, k)
    for j in range(k):                       # corner scales each histogram to the first posterior
        top = 0.0
        for patch in axes[j, j].patches:
            xy = np.asarray(patch.get_xy() if hasattr(patch, "get_xy") else [[0, 0]], float)
            if xy.ndim == 2 and xy.size:
                top = max(top, float(np.nanmax(xy[:, 1])))
        if top > 0:
            axes[j, j].set_ylim(0.0, 1.08 * top)
    for i in range(k):                       # no tick label near a panel edge, where two would meet
        for j in range(i + 1):
            if i == k - 1:
                _inner_ticks(axes[i, j].xaxis, axes[i, j].get_xlim())
            if j == 0 and i > 0:
                _inner_ticks(axes[i, j].yaxis, axes[i, j].get_ylim())
    for ax in fig.get_axes():
        ax.tick_params(labelsize=matplotlib.rcParams["xtick.labelsize"] - 1, direction="in",
                       top=True, right=True, which="both")
    if show_titles:
        size = matplotlib.rcParams["font.size"]
        line = 2.0 * size                                         # points per stacked line
        for j in range(k):
            ax = axes[j, j]
            for i, X in enumerate(samples):
                med, lo, hi = _summary(X[:, j], float(title_interval))
                # first posterior on top: lines stack upwards from the panel, last one lowest
                ax.annotate(f"${_fmt_value(med, lo, hi)}$", xy=(0.5, 1.0),
                            xycoords="axes fraction",
                            xytext=(0, 4 + line * (len(samples) - 1 - i)),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=size, color=colors[i] if len(samples) > 1 else "black",
                            annotation_clip=False)
    handles = [Line2D([], [], color=c, ls=s, label=l, lw=1.2 * matplotlib.rcParams[
        "lines.linewidth"]) for c, s, l in zip(colors, styles, labels)]
    note = f"titles: median, {float(title_interval):g} % interval" if show_titles else None
    ml = [_max_likelihood_draw(p, f) for p, f in zip(posteriors, frames)]
    _corner_key(fig, axes, handles, note, labels, colors, disp, parameters, log_params, ml,
                show_table=ml_table and any(d is not None for d in ml))
    if title:
        fig.suptitle(title, y=1.04)
    _finish(fig, save)
    return axes


# --- forecasts, models over the data, the ranking, posterior widths ---------------------------------

_MAG_LABEL = "apparent magnitude (AB)"
_NO_CLOCK_LABEL = "time (the fit's clock)"


def _invert_y(ax):
    """Brighter up, once: an Axes handed in already inverted stays inverted."""
    if not ax.yaxis_inverted():
        ax.invert_yaxis()


def _interval_columns(df, level):
    """The quantile columns of a central ``level`` % interval in a forecast table, or None."""
    from .forecast import _quantile_name

    lo, hi = _quantile_name((50.0 - level / 2.0) / 100.0), _quantile_name((50.0 + level / 2.0) / 100.0)
    return (lo, hi) if lo in df.columns and hi in df.columns else None


@_styled
def plot_forecast(forecast_df, ax=None, *, lc=None, window=90.0):
    """A forecast in magnitudes: median, 68 % and 95 % bands per band, and the survey depth.

    With ``lc=`` the plot is the observable window: the forecast up to ``window`` days after the
    last observation, and the observations of the ``window`` days before it, so the prediction
    reads against the data it continues.

    Parameters
    ----------
    forecast_df : pandas.DataFrame
        What :func:`whisper_cbpf.forecast.forecast` returns (one model; from a
        ``Comparison.forecast`` table, select one model's rows). The 68 % band needs its ``q16``
        and ``q84`` columns, the 95 % band ``q2.5`` and ``q97.5`` (the default quantiles); without
        ``q50`` the line is the mean.
    ax : matplotlib.axes.Axes, optional
        Draw here; by default a new figure.
    lc : LightCurve, optional
        The observed light curve, on the forecast's clock (the one passed to ``forecast(lc=...)``).
        Its points in the forecast's bands are drawn, and the window starts at its last epoch.
    window : float or None, default 90
        Days of forecast kept after the last observation (after the first forecast time without
        ``lc``), and days of data shown before it; ``None`` keeps everything.

    Returns
    -------
    matplotlib.axes.Axes
        Magnitude against time, brighter up. The bands are the model's own uncertainty (the
        posterior draws); they do not add the fitted extra scatter or measurement noise. A band
        with no observation in the window shows when it was last seen in its key entry. The time
        axis is labelled with the light curve's day 0 when the forecast was made with ``lc=``. A band's line joins its forecast times; a single
        time is drawn as error bars. Dashed lines are the 5-sigma depths; open markers are cells
        where at least half of the draws are too faint. The figure is left open in pyplot, so it
        appears exactly once in a notebook.

    Examples
    --------
    >>> import numpy as np
    >>> import whisper_cbpf as wp
    >>> from whisper_cbpf.forecast import forecast
    >>> from whisper_cbpf.models.flare import flare_flux
    >>> t = np.linspace(0.5, 30.0, 40)
    >>> flux = flare_flux({"amplitude": 5.0, "rise_time": 3.0, "decay_time": 15.0}, t, None)
    >>> lc = wp.LightCurve(time=t, band=["r"] * 40, flux=flux, flux_err=np.full(40, 0.1))
    >>> res = wp.fit(lc, "flare", sampler="abc", n_simulations=2000, quantile=0.05, seed=0)
    >>> fc = forecast(res, np.linspace(31.0, 60.0, 30), "r", lc=lc, survey_depth=10.5)
    >>> from whisper_cbpf.plotting import plot_forecast
    >>> ax = plot_forecast(fc, lc=lc)                 # the next 90 days after the last point
    >>> ax.get_ylabel(), bool(ax.yaxis_inverted())
    ('apparent magnitude (AB)', True)
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    missing = {"time", "band", "mean_mag"} - set(getattr(forecast_df, "columns", []))
    if missing:
        raise ValueError(f"plot_forecast takes the table forecast() returns; this one has no "
                         f"{sorted(missing)} column.")
    df = forecast_df
    names = list(dict.fromkeys(df["model"].astype(str))) if "model" in df.columns else []
    if len(names) > 1:
        raise ValueError(f"this table holds the forecasts of {len(names)} models {names} (a "
                         f"Comparison.forecast table); plot one at a time, e.g. "
                         f"plot_forecast(fc[fc['model'] == {names[0]!r}]).")
    _safe_usetex()
    bands = _band_order(dict.fromkeys(df["band"].astype(str)))
    obs = None
    if lc is not None:
        obs = lc.select_bands([b for b in bands if b in set(lc.bands)]) \
            if set(bands) & set(lc.bands) else None
        t_last = float(np.max(np.asarray(lc.time, float)))
    else:
        t_last = float(df["time"].min())
    if window is not None:
        keep = (df["time"] >= t_last - 1e-9) & (df["time"] <= t_last + float(window))
        if not keep.any():
            raise ValueError(f"no forecast time lies in the {float(window):g} days after "
                             f"{t_last:g} (the last observation); the table spans "
                             f"{df['time'].min():g} to {df['time'].max():g}. Pass window=None "
                             f"to plot it all.")
        df = df[keep]
    own_axes = ax is None
    if ax is None:
        _, ax = plt.subplots(figsize=(8.6, 5.8), layout="constrained")
        _finish(ax.figure)
    colors = _band_colors(bands)
    last_seen = {}
    if obs is not None and obs.n_points:
        full = obs.add_mag()
        tt, mm = np.asarray(full.time, float), np.asarray(full.magnitude, float)
        ee = None if full.magnitude_err is None else np.asarray(full.magnitude_err, float)
        cat = _categories(full)
        bb = np.asarray(full.band).astype(str)
        seen = np.ones(tt.size, bool) if window is None else tt >= t_last - float(window)
        for b in bands:
            sel = (bb == b) & seen & np.isfinite(mm)
            if sel.any():
                _scatter(ax, tt[sel], mm[sel], None if ee is None else ee[sel], cat[sel],
                         colors[b])
        ax.axvline(t_last, color="0.35", ls=":", lw=1.6, zorder=0)
        if window is not None and own_axes:
            shown = tt[seen & np.isin(bb, bands)]
            left = max(t_last - float(window), float(shown.min()) if shown.size else t_last)
            pad = 0.03 * (t_last + float(window) - left)
            ax.set_xlim(left - pad, t_last + float(window) + pad)
        for b in bands:                     # a band with no point in the window: when it was seen
            sel = (bb == b) & np.isfinite(mm)
            if sel.any() and not (sel & seen).any():
                last_seen[b] = float(tt[sel].max())
    alpha = {95.0: 0.16, 68.0: 0.34}
    shown, depth_shown, faint_shown = set(), False, False
    for b in bands:
        d = df[df["band"].astype(str) == b].sort_values("time", kind="stable")
        t = d["time"].to_numpy(float)
        centre = (d["q50"] if "q50" in d.columns else d["mean_mag"]).to_numpy(float)
        c = colors[b]
        for level in (95.0, 68.0):
            cols = _interval_columns(d, level)
            if cols is None:
                continue
            lo, hi = d[cols[0]].to_numpy(float), d[cols[1]].to_numpy(float)
            if len(d) > 1:
                ax.fill_between(t, lo, hi, color=c, alpha=alpha[level], lw=0)
            else:
                ax.errorbar(t, centre, yerr=[centre - lo, hi - centre], fmt="none", ecolor=c,
                            elinewidth=2.5 if level == 95.0 else 6.0, alpha=0.5, capsize=0)
            shown.add(level)
        ax.plot(t, centre, "-" if len(d) > 1 else "o", color=c, ms=6.5, label=b)
        if "frac_too_faint" in d.columns:
            faint = d["frac_too_faint"].to_numpy(float) >= 0.5
            if faint.any():
                ax.plot(t[faint], centre[faint], "o", mfc="white", mec=c, mew=1.6, ms=9, zorder=4)
                faint_shown = True
        if "depth" in d.columns:
            depth = d["depth"].to_numpy(float)
            if np.isfinite(depth).any():
                ax.axhline(float(np.nanmedian(depth)), color=c, ls="--", lw=1.6, alpha=0.9)
                depth_shown = True
    _invert_y(ax)
    ax.set_xlabel(df.attrs.get("time_label") or _NO_CLOCK_LABEL)
    ax.set_ylabel(_MAG_LABEL)
    handles, labels = ax.get_legend_handles_labels()
    for level in sorted(shown):
        handles.append(Patch(color="0.4", alpha=alpha[level] + 0.1))
        labels.append(f"{level:g} % interval")
    if depth_shown:
        handles.append(Line2D([], [], color="0.3", ls="--"))
        labels.append("5-sigma depth")
    if faint_shown:
        handles.append(Line2D([], [], ls="", marker="o", mfc="white", mec="0.3", mew=1.6, ms=9))
        labels.append("most draws too faint")
    if obs is not None and obs.n_points:
        handles.append(Line2D([], [], ls="", marker="o", mfc="0.6", mec="black"))
        labels.append("observed")
        handles.append(Line2D([], [], color="0.35", ls=":", lw=1.6))
        labels.append("last observation")
    labels = [f"{lab} (last seen {last_seen[lab]:.0f})" if lab in last_seen else lab
              for lab in labels]
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.02, 1.0),
              title=("median" if "q50" in df.columns else "mean") + "; bands: model only")
    name = names[0] if names else df.attrs.get("model")      # a Comparison's label, if present
    n = df.attrs.get("n_draws")
    ax.set_title("Forecast" + (f": {name}" if name else ""))
    return ax


def _fits_and_weights(results_or_comparison):
    """``({label: result}, {label: weight or nan}, {label: reason left out}, {label: Model})``, in
    rank order for a Comparison. The models are a Comparison's own objects (a family bound by
    ``compare`` is not registered by name); elsewhere each result's ``.model`` is looked up."""
    import pandas as pd

    obj = results_or_comparison
    weights, left, models = {}, {}, {}
    if isinstance(getattr(obj, "results", None), dict):
        fits = dict(obj.results)
        models = {str(k): m for k, m in (getattr(obj, "models", None) or {}).items()
                  if m is not None and not isinstance(m, str)}
        table = getattr(obj, "table", None)
        if isinstance(table, pd.DataFrame) and "model" in table.columns:
            ranked = _ranked_rows(table) if "weight" in table.columns else table
            order = [str(m) for m in ranked["model"] if str(m) in fits]
            fits = {**{k: fits[k] for k in order}, **fits}
            if "weight" in table.columns:
                w = _numbers(table["weight"])
                weights = {str(m): float(v) for m, v in zip(table["model"], w)}
    elif hasattr(obj, "samples"):
        fits = {str(getattr(obj, "model", "fit")): obj}
    elif isinstance(obj, dict):
        fits = {str(k): v for k, v in obj.items()}
    else:
        fits = {}
        for i, r in enumerate(obj):
            label = str(getattr(r, "model", f"fit {i + 1}"))
            fits[label if label not in fits else f"{label} ({getattr(r, 'sampler', i + 1)})"] = r
    for k in list(fits):
        if getattr(fits[k], "n_samples", 1) == 0:
            left[k] = "no posterior draws"
            del fits[k]
    return fits, weights, left, models


def _pre_event_rule(result):
    """The pre-event rule a fit applied (``info["pre_event"]``), ``{}`` when none is recorded."""
    info = result.info if isinstance(getattr(result, "info", None), dict) else {}
    rule = info.get("pre_event")
    return rule if isinstance(rule, dict) else {}


def _kept_rows(time, rule):
    """``True`` for the epochs a fit under ``rule`` keeps (all of them without a rule)."""
    try:
        from .samplers.base import _pre_event_mask
    except ImportError:                          # an installation without the pre-event rule
        return np.ones(np.size(time), bool)
    return np.asarray(_pre_event_mask(time, rule), bool)


@_styled
def plot_models(results_or_comparison, lc, ax=None, bands=None, *, n_draws=200, seed=0):
    """Every model over the data, in magnitudes, with residual panels.

    One column per band. Top: the photometry (upper limits as down-triangles) and, for each model,
    its posterior median and 68 % band. Bottom: data minus each model's median at the detections
    the fit used, with the data's error bars, so a systematic misfit reads as a trend. Rows a fit
    left out as pre-event data (``info["pre_event"]``) are drawn as open grey squares and have no
    residual; before a declared event (day 0, or a fixed explosion time) no curve is drawn.

    Parameters
    ----------
    results_or_comparison : Comparison, dict, list or SamplerResult
        A :func:`whisper_cbpf.compare` result (models in rank order, labelled with their weights),
        ``{label: SamplerResult}``, a list of results, or one result. Each is evaluated with the
        model its ``.model`` names; fits without posterior draws are left out and named.
    lc : LightCurve
        The fitted light curve (magnitudes or flux density; the plot is in AB magnitudes).
    ax : matplotlib.axes.Axes, optional
        Draw one band's top panel here, without the residuals (pass ``bands=[one band]``). By
        default a new figure with both rows.
    bands : sequence of str, optional
        Bands to show (default: every band of ``lc``).
    n_draws : int, default 200
        Posterior draws per model (without replacement), evaluated as in
        :func:`whisper_cbpf.forecast.forecast`: batched on the GPU for a JAX model.
    seed : int, default 0
        Chooses the draws.

    Returns
    -------
    numpy.ndarray of matplotlib.axes.Axes or matplotlib.axes.Axes
        The ``(2, n_bands)`` grid (top: light curves, bottom: residuals), or ``ax``. The figure is
        left open in pyplot, so it appears exactly once in a notebook.

    Examples
    --------
    >>> import numpy as np
    >>> import whisper_cbpf as wp
    >>> from whisper_cbpf.models.flare import flare_flux
    >>> t = np.linspace(0.5, 30.0, 40)
    >>> flux = flare_flux({"amplitude": 5.0, "rise_time": 3.0, "decay_time": 15.0}, t, None)
    >>> lc = wp.LightCurve(time=t, band=["r"] * 40, flux=flux, flux_err=np.full(40, 0.1))
    >>> fits = {m: wp.fit(lc, m, sampler="abc", n_simulations=2000, quantile=0.05, seed=0)
    ...         for m in ("flare", "bazin")}
    >>> from whisper_cbpf.plotting import plot_models
    >>> axes = plot_models(fits, lc)
    >>> axes.shape, axes[1, 0].get_ylabel()
    ((2, 1), 'residual [mag]')
    """
    from .forecast import _draw_magnitudes, _draws, _model_of

    _safe_usetex()
    fits, weights, left, models = _fits_and_weights(results_or_comparison)
    if not fits:
        raise ValueError(f"plot_models has no model with posterior draws to draw (left out: "
                         f"{left}).")
    if getattr(lc, "data_mode", None) == "flux":
        raise ValueError("plot_models draws AB magnitudes, and this light curve is band-integrated "
                         "flux (data_mode='flux'), which has no magnitude.")
    sel = lc if bands is None else lc.select_bands(list(bands))
    if sel.n_points == 0:
        raise ValueError(f"the light curve has no point in bands {list(bands)}; it has "
                         f"{lc.bands}.")
    full = sel.add_mag()
    band_list = list(bands) if bands is not None else full.bands
    if ax is not None and len(band_list) != 1:
        raise ValueError(f"with ax= plot_models draws one band without residuals; pass "
                         f"bands=[one of {band_list}], or ax=None for one column per band.")
    t = np.asarray(full.time, float)
    b = np.asarray(full.band).astype(str)
    mag = np.asarray(full.magnitude, float)
    err = (np.asarray(full.magnitude_err, float) if full.magnitude_err is not None
           else np.zeros_like(mag))
    ul = (np.asarray(full.upper_limit, bool) if full.upper_limit is not None
          else np.zeros(t.size, bool))
    det = ~ul & np.isfinite(mag)
    span = float(np.ptp(t)) or 1.0
    tgrid = np.linspace(t.min() - 0.02 * span, t.max() + 0.02 * span, 160)
    nb = len(band_list)

    curves, resid = {}, {}
    fitted_any = np.zeros(t.size, bool)
    for label, res in fits.items():
        m = _model_of(res, models.get(str(label)))
        theta, _ = _draws(res, m, n_draws, seed)
        rule = _pre_event_rule(res)
        kept = _kept_rows(t, rule)                 # the rows this fit used (pre-event rule)
        fitted_any |= kept
        use = det & kept
        # before a declared event the model is not evaluated (it would move a model's grid)
        on = (_kept_rows(tgrid, rule) if rule.get("rule") in ("day 0", "fixed t_exp")
              else np.ones(tgrid.size, bool))
        tg = tgrid[on]
        pts_t = np.concatenate([np.repeat(tg, nb), t[use]])
        pts_b = np.concatenate([np.tile(np.asarray(band_list, dtype=object), tg.size), b[use]])
        mags, dark, _ = _draw_magnitudes(m, theta, pts_t, pts_b)
        lit = np.where(dark, np.nan, mags)
        enough = (~dark).sum(axis=0) >= 2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # all-dark columns -> NaN
            q = np.nanpercentile(lit, [16.0, 50.0, 84.0], axis=0)
        q = np.where(enough[None, :], q, np.nan)
        ng = tg.size * nb
        curves[label] = np.full((3, tgrid.size, nb), np.nan)
        curves[label][:, on, :] = q[:, :ng].reshape(3, tg.size, nb)
        resid[label] = np.full(t.size, np.nan)
        resid[label][use] = mag[use] - q[1, ng:]

    if ax is None:
        _scale_for_width(5.2 * nb + 1.0)
        fig, axes = plt.subplots(2, nb, figsize=(5.2 * nb + 1.0, 7.4), sharex="col", squeeze=False,
                                 gridspec_kw={"height_ratios": [3, 1.4]})
        top, bottom = axes[0], axes[1]
        out = axes
    else:
        fig, top, bottom, out = ax.figure, [ax], None, ax
    colors = {lbl: CORNER_PALETTE[i % len(CORNER_PALETTE)] for i, lbl in enumerate(fits)}

    def name(lbl):
        w = weights.get(lbl, float("nan"))
        return f"{lbl} (weight {w:.2f})" if np.isfinite(w) else str(lbl)

    for j, band in enumerate(band_list):
        axm = top[j]
        in_band = b == band
        for k, lbl in enumerate(fits):
            lo, med, hi = curves[lbl][:, :, j]
            axm.fill_between(tgrid, lo, hi, color=colors[lbl], alpha=0.18, lw=0)
            axm.plot(tgrid, med, color=colors[lbl], label=name(lbl))
        m_det = in_band & det & fitted_any
        m_ul = in_band & ul & fitted_any
        m_pre = in_band & ~fitted_any & np.isfinite(mag)
        axm.errorbar(t[m_det], mag[m_det], yerr=err[m_det], fmt="o", ms=6.5, mfc="0.25", mec="black",
                     mew=0.9, ecolor="0.35", elinewidth=1.2, zorder=5, label="data")
        if m_ul.any():
            axm.plot(t[m_ul], mag[m_ul], "v", ms=8, mfc="white", mec="black", mew=0.9, zorder=5,
                     label="upper limit")
        if m_pre.any():
            axm.plot(t[m_pre], mag[m_pre], "s", ms=7, mfc="0.85", mec="black", mew=0.9, zorder=4,
                     label="pre-event (not fitted)")
        _invert_y(axm)
        axm.set_title(band)
        if bottom is not None:
            axr = bottom[j]
            for k, lbl in enumerate(fits):
                rows = in_band & np.isfinite(resid[lbl])
                dx = (k - (len(fits) - 1) / 2.0) * 0.006 * span
                axr.errorbar(t[rows] + dx, resid[lbl][rows], yerr=err[rows], fmt="o", ms=5.5,
                             color=colors[lbl], mec="black", mew=0.8, elinewidth=1.1, alpha=0.95)
            axr.axhline(0.0, color="0.3", lw=1.4, zorder=0)
            axr.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    top[0].set_ylabel(_MAG_LABEL)
    title = "left out: " + ", ".join(f"{k} ({v})" for k, v in left.items()) if left else None
    top[0].legend(title=title, loc="best")
    if bottom is not None:
        bottom[0].set_ylabel("residual [mag]")
        fig.supxlabel(_time_label(full))
        fig.suptitle(full.name or lc.name or "light curve")
        fig.tight_layout()
        fig.align_ylabels([top[0], bottom[0]])
        _finish(fig)
    else:
        ax.set_xlabel(_time_label(full))
    return out


_TABLE_NEEDS = ("model", "weight")


def _comparison_table(obj):
    """``(table, criterion, winner)`` from a Comparison or its table."""
    import pandas as pd

    if isinstance(obj, pd.DataFrame):
        table, crit, win = obj, obj.attrs.get("criterion"), obj.attrs.get("winner")
    else:
        table = getattr(obj, "table", None)
        crit, win = getattr(obj, "criterion", None), getattr(obj, "winner", None)
        if not isinstance(table, pd.DataFrame):
            raise TypeError(f"plot_model_comparison takes a Comparison (wp.compare) or its .table; "
                            f"got {type(obj).__name__}.")
    missing = [c for c in _TABLE_NEEDS if c not in table.columns]
    if missing:
        raise ValueError(f"the comparison table has no {missing} column (columns: "
                         f"{list(table.columns)}); pass what wp.compare returns.")
    return table, crit, win


def _numbers(column):
    """A table column as floats, NaN for anything missing or not a number."""
    import pandas as pd

    return pd.to_numeric(column, errors="coerce").to_numpy(dtype=float)


def _ranked_rows(table):
    """Rows best first: by ``delta`` ascending (by weight descending without it), models without a
    number last."""
    t = table.reset_index(drop=True)
    key = _numbers(t["delta"]) if "delta" in t.columns else -_numbers(t["weight"])
    key = np.where(np.isfinite(key), key, np.inf)
    return t.iloc[np.argsort(key, kind="stable")].reset_index(drop=True)


def _history_points(history, comparison, table):
    """``[(label, table)]`` for the evolution panel, ``comparison`` last."""
    items = list(history.items()) if isinstance(history, dict) else list(history)
    points, last = [], None
    for i, it in enumerate(items):
        label, comp = it if isinstance(it, tuple) and len(it) == 2 else (str(i + 1), it)
        points.append((str(label), _comparison_table(comp)[0]))
        last = comp
    if last is not comparison:
        points.append(("latest", table))
    return points


def _weight_label(crit):
    """The y label of a model weight, saying what the weight is."""
    if crit == "BIC":
        return r"BIC weight  $w_i \propto e^{-\Delta\mathrm{BIC}_i/2}$"
    if crit in ("ln Z", "lnZ", "log_evidence"):
        return r"model probability  $p(\mathcal{M}_i\,|\,D) \propto Z_i$"
    return "model weight"


def _ranking_colors(rows, color_by, model_colors):
    """Bar colours of the ranking and a function drawing their key (or None)."""
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
    from matplotlib.patches import Patch

    names = [str(m) for m in rows["model"]]
    if color_by == "n_params" and "n_params" in rows.columns and \
            np.isfinite(_numbers(rows["n_params"])).any():
        k = _numbers(rows["n_params"])
        kmin, kmax = int(np.nanmin(k)), int(np.nanmax(k))
        cmap = LinearSegmentedColormap.from_list("whisper_k", ["#cde2fb", "#2a78d6", "#0d366b"])
        bounds = np.arange(kmin - 0.5, kmax + 1.5)
        norm = BoundaryNorm(bounds, cmap.N)
        cols = [cmap(norm(v)) if np.isfinite(v) else "0.8" for v in k]

        def key(fig, ax):
            sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
            cb = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.05,
                              ticks=np.arange(kmin, kmax + 1, max(1, (kmax - kmin) // 6 or 1)))
            cb.set_label(r"free parameters $k$")
            cb.ax.minorticks_off()
        return cols, key
    if color_by in ("converged", "sampler") and color_by in rows.columns:
        vals = [str(v) for v in rows[color_by]]
        if color_by == "converged":
            pal = {"True": "#1baf7a", "False": "#eb6834"}
            label = {"True": "converged", "False": "not converged"}
        else:
            pal = {v: CORNER_PALETTE[i % len(CORNER_PALETTE)]
                   for i, v in enumerate(dict.fromkeys(vals))}
            label = {v: v for v in pal}
        cols = [pal.get(v, "0.6") for v in vals]

        def key(fig, ax):
            ax.legend(handles=[Patch(facecolor=pal[v], edgecolor="black", label=label.get(v, v))
                               for v in dict.fromkeys(vals) if v in pal], loc="upper right")
        return cols, key
    return [model_colors[n] for n in names], None


@_styled
def plot_model_comparison(comparison, history=None, *, color_by="n_params"):
    """The ranking: each model's weight, its gap to the best and its grade; optionally over time.

    Parameters
    ----------
    comparison : Comparison or pandas.DataFrame
        What :func:`whisper_cbpf.compare` returns, or its ``.table``. Read: ``model``, ``weight``
        and, when present, ``delta``, ``grade``, ``status`` and ``left_out_reason``; the criterion
        (``ln Z`` or ``BIC``) from ``.criterion`` or ``table.attrs["criterion"]``.
    color_by : {"n_params", "converged", "sampler", "model"}, default "n_params"
        What the bar colours show: the number of free parameters (a light-to-dark scale with its
        colour bar, from the table's ``n_params``), whether each fit converged, its sampler, or
        one colour per model. A column the table lacks falls back to one colour per model.
    history : dict or sequence, optional
        Earlier comparisons of the same transient, oldest first: ``{label: comparison}`` or a list
        of ``(label, comparison)`` pairs (labels such as "+3 d" or "6 detections"). Adds a second
        panel with each model's weight at every decision point; ``comparison`` is the last point
        unless it already is the last entry of ``history``.

    Returns
    -------
    matplotlib.axes.Axes or numpy.ndarray of Axes
        The ranking panel, or ``[ranking, evolution]`` with ``history``. Vertical bars are the
        weights (best on the left, the preferred model outlined), each annotated with its gap in
        the criterion and its grade; models left out are listed with their reason. The figure is left open in pyplot, so it appears exactly once in a
        notebook.

    Examples
    --------
    >>> import pandas as pd
    >>> table = pd.DataFrame({"model": ["arnett", "magnetar", "csm"],
    ...                       "delta": [0.0, 3.1, float("nan")], "weight": [0.83, 0.17, float("nan")],
    ...                       "grade": ["", "positive", ""], "status": ["ok", "ok", "left out"],
    ...                       "left_out_reason": ["", "", "k >= n"]})
    >>> table.attrs["criterion"] = "BIC"
    >>> from whisper_cbpf.plotting import plot_model_comparison
    >>> ax = plot_model_comparison(table)
    >>> ax.get_ylabel().split("  ")[0]
    'BIC weight'
    >>> earlier = table.assign(weight=[0.4, 0.6, float("nan")], delta=[0.8, 0.0, float("nan")])
    >>> axes = plot_model_comparison(table, history={"+3 d": earlier, "+6 d": table})
    >>> len(axes)
    2
    """
    _safe_usetex()
    table, crit, win = _comparison_table(comparison)
    rows = _ranked_rows(table)
    points = [] if history is None else _history_points(history, comparison, table)
    models = list(dict.fromkeys([str(m) for m in rows["model"]]
                                + [str(m) for _, t in points for m in t["model"]]))
    colors = {m: CORNER_PALETTE[i % len(CORNER_PALETTE)] for i, m in enumerate(models)}

    wlabel = _weight_label(crit)
    if points:
        fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4), gridspec_kw={"width_ratios": [1.1, 1]})
        ax, ax2 = axes
    else:
        fig, ax = plt.subplots(figsize=(max(7.0, 1.5 * len(rows) + 3.6), 6.4))
        axes = ax
    x = np.arange(len(rows))
    w = _numbers(rows["weight"])
    delta = _numbers(rows["delta"]) if "delta" in rows.columns else np.full(len(rows), np.nan)
    ok = np.isfinite(w)
    bar_col, key = _ranking_colors(rows, color_by, colors)
    bars = ax.bar(x[ok], w[ok], width=0.62, color=[bar_col[i] for i in np.flatnonzero(ok)],
                  edgecolor="black", linewidth=0.8, zorder=3)
    k_par = _numbers(rows["n_params"]) if "n_params" in rows.columns else np.full(len(rows), np.nan)
    show_k = color_by == "n_params" and np.isfinite(k_par).any()
    if show_k:          # a marker at every bar's top, so a model of ~zero weight shows its k too
        for i in np.flatnonzero(ok & np.isfinite(k_par)):
            ax.plot(i, max(w[i], 0.04), "s", ms=13, mfc=bar_col[i], mec="black", mew=1.0,
                    zorder=5, clip_on=False)
    for i, r in rows.iterrows():
        if np.isfinite(w[i]):
            grade = r["grade"] if "grade" in rows.columns else None
            grade = grade if isinstance(grade, str) and grade else None
            if win is not None and str(r["model"]) == str(win):
                # the winner's grade is its preference over the runner-up, not a gap to itself
                parts = ["best"] + ([f"{grade} over the next"] if grade else [])
            else:
                parts = ([rf"$\Delta${crit or ''} = {delta[i]:.1f}"] if np.isfinite(delta[i])
                         else []) + ([grade] if grade else [])
            if show_k and np.isfinite(k_par[i]):
                parts.append(f"$k = {int(k_par[i])}$")
            ax.annotate("\n".join(parts), (i, max(w[i], 0.04) if show_k else w[i]),
                        xytext=(0, 14 if show_k else 6),
                        textcoords="offset points",
                        ha="center", va="bottom", fontsize=0.9 * matplotlib.rcParams["font.size"],
                        bbox=dict(fc="white", ec="none", pad=1.0), zorder=4)
        else:
            why = r["left_out_reason"] if "left_out_reason" in rows.columns else None
            ax.annotate("left out" + (f": {why}" if isinstance(why, str) and why else ""), (i, 0.0),
                        xytext=(0, 6), textcoords="offset points", ha="center", va="bottom",
                        rotation=90, color="0.4", style="italic")
    if win is not None:                          # the preferred model: a thick outline
        for patch, i in zip(bars, np.flatnonzero(ok)):
            if str(rows["model"][i]) == str(win):
                patch.set_linewidth(2.6)
    names = [str(m) for m in rows["model"]]
    ax.set_xticks(x, names, rotation=25 if len(names) > 4 else 0,
                  ha="right" if len(names) > 4 else "center")
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylim(0.0, 1.3)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel(wlabel)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    what = crit or "the comparison's criterion"
    head = f"Ranking by {what}" + (f": {win} preferred" if win else "")
    ax.set_title(head)
    if key is not None:
        key(fig, ax)

    if points:
        x = np.arange(len(points))
        for m in models:
            ys = []
            for _, t in points:
                hit = _numbers(t.loc[t["model"].astype(str) == m, "weight"])
                ys.append(hit[0] if hit.size else np.nan)
            ax2.plot(x, ys, "-o", color=colors[m], ms=7, label=m)
        ax2.set_xticks(x, [lbl for lbl, _ in points])
        ax2.set_ylim(-0.02, 1.05)
        ax2.set_ylabel(wlabel)
        ax2.set_xlabel("decision point")
        ax2.grid(alpha=0.3)
        ax2.legend(loc="best")
        ax2.set_title("How the weights evolve as data arrive")
        axes = np.asarray([ax, ax2], dtype=object)
    fig.tight_layout()
    _finish(fig)
    return axes


def _own_coordinate(dist, x):
    """``x`` in the prior's own coordinate: log10 for a LogUniform, as it is otherwise."""
    x = np.asarray(x, dtype=float)
    return np.log10(np.clip(x, 1e-300, None)) if type(dist).__name__ == "LogUniform" else x


def posterior_width_ratios(result, prior=None):
    """``{parameter: posterior 68 % width / prior 68 % width}``, in each prior's own coordinate.

    The rule of the facts file (``whisper_cbpf.facts``, ``width_ratio``): the width is ``p84 -
    p16`` of the finite posterior draws (``numpy.percentile``), taken in log10 for a LogUniform
    prior and linearly otherwise, over the same range of the prior from its inverse CDF
    (``rescale(0.16)``, ``rescale(0.84)``). A ratio near 1 means the data did not narrow that
    parameter (the posterior repeats the prior); well below 1, they did. Fixed or pinned parameters
    and those without a prior or a posterior column are skipped.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from types import SimpleNamespace
    >>> from whisper_cbpf.priors import Prior, Uniform
    >>> res = SimpleNamespace(samples=pd.DataFrame({"a": np.linspace(0.0, 1.0, 10001)}))
    >>> round(posterior_width_ratios(res, Prior({"a": Uniform(0.0, 1.0)}))["a"], 4)
    1.0
    """
    prior = _fit_prior(result, prior)
    if prior is None:
        raise ValueError("the fit's prior is unknown (none recorded, and its model is not "
                         "registered in this session); pass prior=<the Prior the fit used>.")
    samples = result.samples
    if len(samples) < 2:
        raise ValueError(f"not enough data: {len(samples)} posterior draw(s), and a width needs at "
                         f"least two.")
    info = result.info if isinstance(getattr(result, "info", None), dict) else {}
    pinned = info.get("fixed") if isinstance(info.get("fixed"), dict) else {}
    out = {}
    for name, dist in prior.distributions.items():
        if type(dist).__name__ == "Fixed" or name in pinned or name not in samples.columns:
            continue
        x = samples[name].to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        if x.size < 2:
            out[name] = float("nan")
            continue
        p16, p84 = _own_coordinate(dist, np.percentile(x, [16.0, 84.0]))
        lo, hi = (_own_coordinate(dist, dist.rescale(u)) for u in (0.16, 0.84))
        prior_w = float(hi - lo)
        out[name] = float(p84 - p16) / prior_w if prior_w > 0 else float("nan")
    return out


def _prior_dominated_ratio():
    """The facts file's ``prior_dominated`` threshold, or None where that module is absent."""
    try:
        from .facts import DEFAULT_THRESHOLDS
        return float(DEFAULT_THRESHOLDS["prior_dominated_ratio"])
    except (ImportError, KeyError, TypeError, ValueError):
        return None


@_styled
def plot_widths(result, prior=None, *, ax=None):
    """How much the data narrowed each parameter: posterior 68 % width over prior 68 % width.

    Widths are taken in each prior's own coordinate (log10 for a LogUniform), so a posterior that
    repeats its prior reads 1 whatever the prior's shape, and a well-measured parameter reads close
    to 0. See :func:`posterior_width_ratios` for the numbers.

    Parameters
    ----------
    result : SamplerResult
        The fit.
    prior : Prior, optional
        The prior the fit used. By default the one recorded with the fit, else its model's default.
    ax : matplotlib.axes.Axes, optional
        Draw here; by default a new figure.

    Returns
    -------
    matplotlib.axes.Axes
        One bar per free parameter (``(log10)`` marks a log coordinate), with a dotted line at 1
        (posterior = prior) and a dashed line at the facts file's ``prior_dominated`` threshold
        (``whisper_cbpf.facts.DEFAULT_THRESHOLDS``). The figure is left open in pyplot, so it
        appears exactly once in a notebook.

    Examples
    --------
    >>> import numpy as np
    >>> import whisper_cbpf as wp
    >>> from whisper_cbpf.models.flare import flare_flux
    >>> t = np.linspace(0.5, 30.0, 40)
    >>> flux = flare_flux({"amplitude": 5.0, "rise_time": 3.0, "decay_time": 15.0}, t, None)
    >>> lc = wp.LightCurve(time=t, band=["r"] * 40, flux=flux, flux_err=np.full(40, 0.1))
    >>> res = wp.fit(lc, "flare", sampler="abc", n_simulations=2000, quantile=0.05, seed=0)
    >>> from whisper_cbpf.plotting import plot_widths
    >>> ax = plot_widths(res)
    >>> len(ax.get_yticklabels())          # amplitude, t_rise [d], t_decay [d]
    3
    """
    _safe_usetex()
    prior = _fit_prior(result, prior)
    ratios = posterior_width_ratios(result, prior)
    if not ratios:
        raise ValueError(f"no free parameter of the prior ({list(prior.distributions)}) has a "
                         f"posterior column ({list(result.samples.columns)}).")
    logs = _log_uniform_names(prior)
    names = list(ratios)
    vals = np.array([ratios[n] for n in names], dtype=float)
    if ax is None:
        _, ax = plt.subplots(figsize=(8.0, 0.6 * len(names) + 2.4))
    y = np.arange(len(names))
    ax.barh(y, vals, color=CORNER_PALETTE[0], alpha=0.85)
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.2f}", (v if np.isfinite(v) else 0.0, i), xytext=(5, 0),
                    textcoords="offset points", va="center", zorder=5,
                    bbox=dict(fc="white", ec="none", pad=1.0))
    ax.axvline(1.0, color="0.3", ls=":", lw=1.8, label="posterior = prior")
    dominated = _prior_dominated_ratio()
    if dominated is not None:
        ax.axvline(dominated, color="#c2185b", ls="--", lw=1.8,
                   label=f"prior-dominated (> {dominated:.2f})")
    ax.set_yticks(y, [_param_label(n, n in logs) if n in PARAM_TEX else
                      n + (" (log10)" if n in logs else "") for n in names])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.invert_yaxis()
    top = np.nanmax(vals) if np.isfinite(vals).any() else 1.0
    ax.set_xlim(0.0, max(1.15, 1.1 * top))
    ax.set_xlabel("posterior 68 % width / prior 68 % width")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    ax.set_title(f"{getattr(result, 'model', '')}"
                 f" ({getattr(result, 'sampler', '')})")
    ax.figure.tight_layout()
    _finish(ax.figure)
    return ax
