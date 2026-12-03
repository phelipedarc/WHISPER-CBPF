"""``viscous_delay_32bit``: the viscous kernel of tde_fallback / tde_mosfit in float32, the rest in
float64. Off by default (identity and numbers unchanged); on, the magnitudes stay within 1e-3 mag of
float64 over prior draws and the gradients stay finite."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from whisper_cbpf.models.jax._adopted_tde import geometric_dense_times  # noqa: E402
from whisper_cbpf.models.jax.tde_fallback import (fallback_engine, tde_fallback_model,  # noqa: E402
                                                  viscous_log10)
from whisper_cbpf.models.jax.tde_mosfit import tde_mosfit_model  # noqa: E402

BANDS = ["ztfg", "ztfr", "uvot::uvw2"]
FACTORIES = {"tde_fallback": tde_fallback_model, "tde_mosfit": tde_mosfit_model}


def _data():
    t = np.repeat(np.linspace(2.0, 300.0, 40), 3)
    b = np.tile(np.arange(3), 40)
    return t, b


def _draws(m, n, seed=0):
    rng = np.random.default_rng(seed)
    return [{k: float(d.rescale(rng.uniform())) for k, d in m.default_prior.distributions.items()}
            for _ in range(n)]


@pytest.mark.parametrize("kind", FACTORIES)
def test_default_is_float64_and_keeps_its_identity(kind):
    m = FACTORIES[kind](BANDS, redshift=0.05, dl_cm=7.1e26)
    m64 = FACTORIES[kind](BANDS, redshift=0.05, dl_cm=7.1e26, viscous_delay_32bit=False)
    assert "viscous_delay_32bit" not in m.predict.__self__.common
    assert m.predict.__self__.common == m64.predict.__self__.common
    m32 = FACTORIES[kind](BANDS, redshift=0.05, dl_cm=7.1e26, viscous_delay_32bit=True)
    assert m32.predict.__self__.common["viscous_delay_32bit"] is True


def test_kernel_returns_the_input_dtype_and_matches_float64():
    dense = geometric_dense_times(jnp.asarray(400.0), 1000)
    log_l, *_ = fallback_engine(dense, 1.0, 1.0, 1.0, 0.1, 1.0)
    t = jnp.linspace(1.0, 300.0, 50)
    a = viscous_log10(t, dense, log_l, 0.5, geometric=True)
    b = viscous_log10(t, dense, log_l, 0.5, geometric=True, float32=True)
    assert b.dtype == jnp.float64
    assert float(jnp.max(jnp.abs(a - b))) < 1e-3


@pytest.mark.parametrize("kind", FACTORIES)
def test_magnitudes_agree_with_float64_on_prior_draws(kind):
    t, b = _data()
    m64 = FACTORIES[kind](BANDS, redshift=0.05, dl_cm=7.1e26)
    m32 = FACTORIES[kind](BANDS, redshift=0.05, dl_cm=7.1e26, viscous_delay_32bit=True)
    worst = 0.0
    for p in _draws(m64, 40):
        names = np.asarray(BANDS)[b]
        f64, f32 = np.asarray(m64.predict(p, t, names)), np.asarray(m32.predict(p, t, names))
        ok = f64 > 1e-30 * 3631          # above the magnitude floor
        mag = lambda f: -2.5 * np.log10(f[ok] / 3631)  # noqa: E731
        if ok.any():
            worst = max(worst, float(np.max(np.abs(mag(f64) - mag(f32)))))
    assert worst < 1e-3, worst


@pytest.mark.parametrize("kind", FACTORIES)
def test_gradient_is_finite(kind):
    t, b = _data()
    m = FACTORIES[kind](BANDS, redshift=0.05, dl_cm=7.1e26, viscous_delay_32bit=True)
    names = list(m.parameters)
    p = _draws(m, 1, seed=3)[0]
    theta = jnp.asarray([p[k] for k in names])
    bidx = jnp.asarray(b)

    def loss(x):
        return jnp.sum(m.predict_jax(x, jnp.asarray(t), bidx))
    g = jax.grad(loss)(theta)
    assert np.all(np.isfinite(np.asarray(g)))
