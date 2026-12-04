"""``compare`` keeps the likelihood's own parameters: the free scatter ``sigma`` of
``likelihood="gaussian_scatter"``.

The claims, each a test:

1. **Which likelihoods have one**: ``gaussian_scatter`` and its aliases fit ``sigma`` (or their
   ``scatter_param``); ``gaussian``, ``upper_limits`` and ``mixture`` fit none.
2. **Every way of giving it** reaches every model's prior: a Prior for every model that holds only
   ``sigma``, a top-level ``{"sigma": distribution}`` beside ``{model: Prior}`` entries, and a
   ``sigma`` inside one model's Prior (that model only). ``{model: Prior}`` dicts keep working.
3. **The default**: no ``sigma`` given gives ``LogUniform(1e-3, 2.0)``, a warning and a caveat.
4. **Family names** (JAX models bound to the data) get ``sigma`` too, with the default
   explosion-time window they would have had.
5. **End to end** on a toy (CPU ``mcmc``, short chains): two models compared by name with
   ``likelihood="gaussian_scatter"`` fit ``sigma``, and it counts in ``n_params`` (the ``k`` of BIC).
"""
from __future__ import annotations

import importlib
import warnings

import numpy as np
import pytest

import whisper_cbpf as wp

C = importlib.import_module("whisper_cbpf.compare")     # wp.compare is the function

TRUTH = {"amplitude": 5.0, "rise_time": 3.0, "decay_time": 15.0}
SHORT = {"sampler": "mcmc", "nsteps": 300, "burnin": 100, "evidence_check": False}


def _toy(n=20, seed=1):
    t = np.linspace(0.5, 30.0, n)
    flux = wp.get_model("flare").predict(TRUTH, t, None)
    noisy = flux + np.random.default_rng(seed).normal(0.0, 0.1, n)
    return wp.LightCurve(time=t, band=["r"] * n, flux=noisy, flux_err=np.full(n, 0.1), name="toy")


def _entries(prior, models=("flare", "bazin"), lc=None, **fit_kwargs):
    lc = _toy() if lc is None else lc
    fit_kwargs.setdefault("likelihood", "gaussian_scatter")
    params = C._likelihood_params(fit_kwargs)
    model_prior, lik = C._split_likelihood_prior(prior, list(models), params)
    entries = C._resolve_models(lc, list(models), C._priors_by_label(model_prior, list(models)))
    notes, record = C._add_likelihood_priors(lc, entries, params, lik, fit_kwargs)
    return entries, notes, record


# --- 1. which likelihoods fit a parameter of their own ---------------------------------------------
@pytest.mark.parametrize("kw, expected", [
    ({"likelihood": "gaussian_scatter"}, ["sigma"]),
    ({"likelihood": "scatter"}, ["sigma"]),
    ({"likelihood": "villar"}, ["sigma"]),
    ({"likelihood": "gaussian"}, []),
    ({"likelihood": "upper_limits"}, []),
    ({"likelihood": "mixture"}, []),
    ({}, []),
    ({"scatter_param": "s_extra"}, ["s_extra"]),
])
def test_likelihood_params(kw, expected):
    assert C._likelihood_params(kw) == expected


def test_a_built_likelihood_names_its_scatter():
    lik = wp.GaussianLikelihoodWithScatter(_toy(), space="flux", scatter_param="jitter")
    assert C._likelihood_params({"likelihood": lik}) == ["jitter"]


# --- 2. every way of giving sigma ------------------------------------------------------------------
def test_a_prior_holding_only_sigma_keeps_each_models_default():
    sigma = wp.LogUniform(1e-2, 1.0)
    entries, notes, record = _entries(wp.Prior({"sigma": sigma}))
    assert notes == []
    for lab, e in entries.items():
        model = wp.get_model(lab)
        assert e["prior"].names == list(model.default_prior.names) + ["sigma"]
        assert e["prior"].distributions["sigma"] is sigma
        assert record[lab] == {"sigma": repr(sigma)}


def test_a_top_level_sigma_beside_model_priors():
    flare = wp.Prior({**wp.get_model("flare").default_prior.distributions,
                      "amplitude": wp.Uniform(1.0, 9.0)})
    sigma = wp.LogUniform(1e-2, 1.0)
    entries, _, _ = _entries({"flare": flare, "sigma": sigma})
    assert entries["flare"]["prior"].distributions["amplitude"].bounds == (1.0, 9.0)
    assert entries["flare"]["prior"].distributions["sigma"] is sigma
    assert entries["bazin"]["prior"].distributions["sigma"] is sigma


def test_sigma_inside_one_models_prior_is_that_models():
    own = wp.LogUniform(1e-3, 0.5)
    flare = wp.Prior({**wp.get_model("flare").default_prior.distributions, "sigma": own})
    shared = wp.LogUniform(1e-2, 1.0)
    entries, notes, _ = _entries({"flare": flare, "sigma": shared})
    assert entries["flare"]["prior"].distributions["sigma"] is own
    assert entries["bazin"]["prior"].distributions["sigma"] is shared
    assert notes == []


def test_model_prior_dicts_still_work_without_a_scatter_likelihood():
    flare = wp.Prior({**wp.get_model("flare").default_prior.distributions,
                      "amplitude": wp.Uniform(1.0, 9.0)})
    entries, notes, record = _entries({"flare": flare}, likelihood="gaussian")
    assert entries["flare"]["prior"] is flare and entries["bazin"]["prior"] is None
    assert notes == [] and record == {}
    with pytest.raises(ValueError, match="not among the models compared"):
        _entries({"sigma": wp.LogUniform(1e-2, 1.0)}, likelihood="gaussian")


def test_a_sigma_only_prior_without_a_scatter_likelihood_is_refused():
    with pytest.raises(ValueError, match="gaussian_scatter"):
        _entries(wp.Prior({"sigma": wp.LogUniform(1e-2, 1.0)}), likelihood="gaussian")


def test_a_top_level_sigma_must_be_one_distribution():
    with pytest.raises(TypeError, match="one distribution"):
        _entries({"sigma": wp.Prior({"sigma": wp.LogUniform(1e-2, 1.0)})})


# --- 3. the default --------------------------------------------------------------------------------
def test_no_sigma_given_takes_the_documented_default():
    with pytest.warns(UserWarning, match="prior= gave none"):
        entries, notes, _ = _entries(None)
    for e in entries.values():
        d = e["prior"].distributions["sigma"]
        assert isinstance(d, wp.LogUniform) and d.bounds == C.DEFAULT_SCATTER_PRIOR == (1e-3, 2.0)
    assert len(notes) == 1 and "LogUniform(0.001, 2.0)" in notes[0] and "flux space" in notes[0]


def test_the_default_in_magnitude_space_is_in_magnitudes():
    lc = wp.LightCurve(time=[1.0, 2.0, 3.0, 4.0], band=["r"] * 4, magnitude=[19.0, 18.5, 18.7, 19.1],
                       magnitude_err=[0.1] * 4, redshift=0.05)
    with pytest.warns(UserWarning, match="mag"):
        _, notes, _ = _entries(None, lc=lc, space="magnitude")
    assert "magnitude space" in notes[0]


# --- 4. family names -------------------------------------------------------------------------------
def test_family_names_get_sigma_and_their_default_window(x64):
    lc = wp.LightCurve(time=[60000.0, 60002.0, 60003.0, 60004.5, 60006.0],
                       band=["lsstg", "lsstr", "lsstg", "lsstr", "lssti"],
                       magnitude=[22.5, 21.0, 20.6, 20.4, 20.5],
                       magnitude_err=[np.nan, 0.1, 0.1, 0.1, 0.1],
                       upper_limit=[True, False, False, False, False], redshift=0.05)
    sigma = wp.LogUniform(1e-3, 2.0)
    entries, notes, _ = _entries({"sigma": sigma}, models=("arnett", "magnetar"), lc=lc)
    assert notes == []
    for e in entries.values():
        prior = e["prior"]
        assert prior.distributions["sigma"] is sigma
        assert set(e["model"].parameters) | {"sigma"} == set(prior.names)
        # the default window: 30 d before the limit at 60000 to the first detection at 60002
        assert prior.distributions["t_exp"].bounds == (59970.0, 60002.0)


@pytest.fixture
def x64():
    jax = pytest.importorskip("jax")
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", old)


# --- 5. end to end ---------------------------------------------------------------------------------
def test_compare_by_name_fits_sigma_and_counts_it():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cmp = wp.compare(_toy(), ["flare", "bazin"], likelihood="gaussian_scatter",
                         prior={"sigma": wp.LogUniform(1e-3, 2.0)}, **SHORT)
    for lab, k in (("flare", 4), ("bazin", 5)):
        assert "sigma" in cmp.results[lab].parameters
        row = cmp.table.set_index("model").loc[lab]
        assert row["n_params"] == k
    assert cmp.settings["likelihood_priors"]["flare"] == {"sigma": "LogUniform(0.001, 2.0)"}
    assert not any("prior= gave none" in p for p in cmp.problems)


def test_compare_default_sigma_is_a_caveat():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cmp = wp.compare(_toy(), ["flare", "bazin"], likelihood="gaussian_scatter", **SHORT)
    assert all("sigma" in r.parameters for r in cmp.results.values())
    assert any("prior= gave none" in p for p in cmp.problems)
