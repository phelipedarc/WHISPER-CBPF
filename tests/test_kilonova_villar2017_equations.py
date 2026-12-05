"""The one-component kilonova, equation by equation, against Villar et al. (2017) and MOSFiT.

Villar, Guillochon, Berger et al. 2017, ApJL 851, L21 (arXiv:1710.11576), Section 3, eqs. (1)-(5),
as printed in the arXiv v2 LaTeX source, and the MOSFiT code the paper ran (Guillochon et al. 2018;
``mosfit/modules/engines/rprocess.py``, ``transforms/diffusion.py``,
``photospheres/temperature_floor.py``, ``models/kilonova/parameters.json``):

  (1) L_in(t)  = 4e18 M [0.5 - arctan((t - t0)/sigma)/pi]^1.3 erg/s,  t0 = 1.3 s, sigma = 0.11 s
  (2) eps_th(t) = 0.36 [exp(-a t) + ln(1 + 2 b t^d) / (2 b t^d)],  t in days, (a, b, d) linearly
      interpolated (and extrapolated) in Barnes et al. (2016) Table 1 over (M_ej, v_ej)
  (3) L(t)     = (2/t_d^2) exp(-t^2/t_d^2) int_0^t L_in eps_th exp(t'^2/t_d^2) t' dt'
      t_d = sqrt(2 kappa M / (beta v c)),  beta = 13.7
  (4) T_phot   = max[(L / (4 pi sigma_SB v^2 t^2))^(1/4), T_c]
  (5) R_phot   = v t on the hot branch, (L / (4 pi sigma_SB T_c^4))^(1/2) on the floored one
  SED: a blackbody, F_nu = (1+z) pi B_nu(nu (1+z), T) R^2 / d_L^2.

Three places where the PRINTED paper and the code it ran differ; MOSFiT, which produced the paper's
numbers, is taken as the specification and each is pinned below:

  * eq. (3) is printed without the prefactor 2/t_d (it is then not even a luminosity: L x time^2 /
    time). MOSFiT has ``-2 expm1(-A/t^2) / td2`` -- Arnett's 2/t_d^2. This is redback >= 1.21 and
    whisper's default ``arnett_prefactor=2.0``.
  * beta is printed as 13.4; MOSFiT's ``DIFF_CONST`` uses 13.7, as does redback and this port.
    13.4 would lengthen t_d by 1.1 %.
  * eqs. (4)-(5) print sigma_SB^2 inside the hot-branch temperature, a typo: MOSFiT's
    ``TemperatureFloor`` uses sigma_SB (and the condition is the same one written as R^2 < R_c^2).

One PHYSICAL difference is deliberate and measured here, not hidden: MOSFiT multiplies eq. (3) by a
gamma-ray trapping factor 1 - exp(-A/t^2), A = 3 kappa_gamma M / (4 pi v^2), kappa_gamma = 100
cm^2/g. redback (and so this port) omit it, i.e. assume full gamma-ray trapping.

Every reference below is written from the equations above in plain NumPy/SciPy -- none calls the
port's helpers -- so a test cannot pass by comparing the port to itself.
"""
from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
scipy_interp = pytest.importorskip("scipy.interpolate")
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402

from whisper_cbpf.models.jax import kilonova as kn  # noqa: E402

X64 = bool(jax.config.jax_enable_x64)
#: relative tolerance for a closed-form identity: float64 round-off, or float32's
TIGHT = 1e-11 if X64 else 2e-5

DAY = 86400.0
M_SUN = 1.988409870698051e33      # g (IAU 2015 nominal, as astropy)
C_CGS = 2.99792458e10             # cm/s
SIGMA_SB = 5.6703744191844314e-5  # erg cm^-2 s^-1 K^-4 (CODATA 2018)
H_CGS = 6.62607015e-27
K_B = 1.380649e-16
KM = 1e5

# MOSFiT rprocess.py, typed again from the MOSFiT source rather than imported from the port.
_MOSFIT_M = np.array([1.0e-3, 5.0e-3, 1.0e-2, 5.0e-2, 1.0e-1])
_MOSFIT_V = np.array([0.1, 0.2, 0.3, 0.4])
_MOSFIT_A = np.array([[2.01, 4.52, 8.16, 16.3], [0.81, 1.9, 3.2, 5.0], [0.56, 1.31, 2.19, 3.0],
                      [.27, .55, .95, 2.0], [0.20, 0.39, 0.65, 0.9]])
_MOSFIT_B = np.array([[0.28, 0.62, 1.19, 2.4], [0.19, 0.28, 0.45, 0.65], [0.17, 0.21, 0.31, 0.45],
                      [0.10, 0.13, 0.15, 0.17], [0.06, 0.11, 0.12, 0.12]])
_MOSFIT_D = np.array([[1.12, 1.39, 1.52, 1.65], [0.86, 1.21, 1.39, 1.5], [0.74, 1.13, 1.32, 1.4],
                      [0.6, 0.9, 1.13, 1.25], [0.63, 0.79, 1.04, 1.5]])

#: (mej [Msun], vej [c], kappa [cm^2/g]) across the one-component prior box and Villar's fits
CASES = [(0.01, 0.10, 1.0), (0.01, 0.50, 1.0), (0.05, 0.10, 30.0), (0.05, 0.50, 30.0),
         (0.03, 0.25, 5.0), (0.023, 0.256, 0.5), (0.047, 0.152, 3.0), (0.011, 0.137, 10.0)]


def _abd(mej, vej):
    """(a, b, d) the way MOSFiT gets them: scipy's linear RegularGridInterpolator, extrapolating."""
    out = []
    for table in (_MOSFIT_A, _MOSFIT_B, _MOSFIT_D):
        f = scipy_interp.RegularGridInterpolator((_MOSFIT_M, _MOSFIT_V), table,
                                                 bounds_error=False, fill_value=None)
        out.append(float(f([[mej, vej]])[0]))
    return tuple(out)


def ref_l_in(t_s, mej):
    """Villar eq. (1), erg/s, written exactly as printed -- in extended precision, because the
    printed 0.5 - arctan(.)/pi cancels: at t = 30 d the bracket is 1.4e-8, so float64 keeps only
    ~8 digits of it (the port uses the cancellation-free arctan(sigma/(t-t0))/pi instead)."""
    t_s = np.asarray(t_s, dtype=np.longdouble)
    pi = np.longdouble("3.14159265358979323846264338327950288")
    frac = np.longdouble(0.5) - np.arctan((t_s - np.longdouble(1.3)) / np.longdouble(0.11)) / pi
    return np.asarray(4e18 * mej * M_SUN * frac ** np.longdouble(1.3), dtype=float)


def ref_eps_th(t_s, mej, vej):
    """Villar eq. (2), t in DAYS (as MOSFiT, which passes days to exp(-a t) and b t^d)."""
    a, b, d = _abd(mej, vej)
    td = np.asarray(t_s, dtype=float) / DAY
    x = 2.0 * b * td ** d
    return 0.36 * (np.exp(-a * td) + np.log1p(x) / x)


def ref_heating(t_s, mej, vej):
    return ref_l_in(t_s, mej) * ref_eps_th(t_s, mej, vej)


def ref_tdiff_s(mej, vej, kappa, beta=13.7):
    """t_d = sqrt(2 kappa M / (beta v c)) in seconds, from MOSFiT's DIFF_CONST (v in km/s)."""
    diff_const = 2.0 * M_SUN / (beta * C_CGS * KM)
    return np.sqrt(diff_const * kappa * mej / (vej * C_CGS / KM))


def port_heating(t_s, mej, vej):
    av, bv, dv = kn.thermalisation_coeffs(mej, vej)
    return np.asarray(kn._heating(jnp.asarray(t_s), mej * kn.SOLAR_MASS, av, bv, dv),
                      dtype=float) * kn.LSCALE


def port_L(t_s, mej, vej, kappa, **kw):
    return np.asarray(kn.bolometric(jnp.asarray(t_s), mej, vej, kappa, **kw)[0],
                      dtype=float) * kn.LSCALE


# ------------------------------------------------------------------------------ constants
def test_physical_constants_are_codata_and_iau():
    """The constants the equations are written in: CODATA 2018 / IAU 2015, to the last digit."""
    assert kn.SOLAR_MASS == M_SUN
    assert kn.SPEED_OF_LIGHT == C_CGS
    assert kn.SIGMA_SB == SIGMA_SB
    assert kn.PLANCK == H_CGS and kn.BOLTZMANN == K_B
    # sigma_SB = 2 pi^5 k^4 / (15 h^3 c^2): the Stefan-Boltzmann constant the blackbody integrates to
    assert np.isclose(2 * np.pi ** 5 * K_B ** 4 / (15 * H_CGS ** 3 * C_CGS ** 2), SIGMA_SB,
                      rtol=1e-12)


# ------------------------------------------------------------------------------ eq. (1)
@pytest.mark.parametrize("mej,vej", [(0.01, 0.1), (0.03, 0.25), (0.05, 0.5), (0.002, 0.35)])
def test_eq1_eq2_heating_is_villar_l_in_times_eps_th(mej, vej):
    """_heating = eq.(1) x eq.(2) at every time from 10 ms to 100 d, including t < t0 = 1.3 s
    (where the port uses a different, cancellation-free branch of the arctan) and t = t0."""
    t = np.concatenate([[0.01, 0.5, 1.0, 1.29, 1.3, 1.31, 1.5, 3.0, 10.0],
                        np.geomspace(60.0, 100 * DAY, 60)])
    got, ref = port_heating(t, mej, vej), ref_heating(t, mej, vej)
    np.testing.assert_allclose(got, ref, rtol=TIGHT * 100, atol=0)


def test_eq1_late_time_heating_is_a_t_to_the_minus_1p3_power_law():
    """For t - t0 >> sigma, eq. (1) -> 4e18 M (sigma/(pi (t - t0)))^1.3: the r-process power law
    alpha = 1.3 (Metzger 2017). Measured on the PORT's L_in, eps_th divided out with the reference.
    (In ln t rather than ln(t - t0) the slope is -1.3 (1 + t0/t): -1.30017 at 1e4 s.)"""
    t = np.geomspace(1e4, 1e7, 40)
    l_in = port_heating(t, 0.03, 0.2) / ref_eps_th(t, 0.03, 0.2)
    slope = np.diff(np.log(l_in)) / np.diff(np.log(t - 1.3))
    np.testing.assert_allclose(slope, -1.3, atol=1e-8)
    asym = 4e18 * 0.03 * M_SUN * (0.11 / (np.pi * (t - 1.3))) ** 1.3
    np.testing.assert_allclose(l_in, asym, rtol=1e-8)


def test_eq1_heating_at_the_central_epoch():
    """At t = t0 the bracket is exactly 0.5: L_in = 4e18 M 0.5^1.3."""
    got = port_heating(np.array([1.3]), 0.01, 0.2)[0] / ref_eps_th(1.3, 0.01, 0.2)
    assert np.isclose(got, 4e18 * 0.01 * M_SUN * 0.5 ** 1.3, rtol=TIGHT * 10)


# ------------------------------------------------------------------------------ eq. (2)
@pytest.mark.parametrize("mej", [5e-4, 1e-3, 3e-3, 0.01, 0.03, 0.05, 0.1, 0.2])
@pytest.mark.parametrize("vej", [0.05, 0.1, 0.15, 0.2, 0.33, 0.4, 0.5, 0.7])
def test_eq2_barnes_coefficients_are_mosfits_interpolation(mej, vej):
    """(a, b, d) = MOSFiT's scipy RegularGridInterpolator(fill_value=None) on Barnes+2016 Table 1,
    inside the grid AND in the linear extrapolation beyond it (the one-component prior reaches
    vej = 0.5, past the table's 0.4)."""
    got = [float(x) for x in kn.thermalisation_coeffs(mej, vej)]
    np.testing.assert_allclose(got, _abd(mej, vej), rtol=TIGHT * 10, atol=1e-12)


def test_eq2_thermalisation_limits():
    """eps_th -> 0.36 x 2 = 0.72 as t -> 0 (both terms -> 1), and decreases monotonically
    after that (the ejecta dilute) -- on the port's heating with the reference L_in divided out."""
    t = np.geomspace(1e-3 * DAY, 60 * DAY, 400)
    eps = port_heating(t, 0.02, 0.3) / ref_l_in(t, 0.02)
    assert abs(eps[0] - 0.72) < 2e-3
    assert np.all(np.diff(eps) < 0)


#: the default prior boxes: (name, mej range, vej range)
PRIOR_BOXES = [
    pytest.param("one-component (redback)", (0.01, 0.05), (0.1, 0.5), id="one_component"),
    pytest.param("villar_prior blue", (1e-3, 0.1), (0.03, 0.40), id="villar_blue"),
    pytest.param("villar_prior red/purple", (1e-3, 0.1), (0.01, 0.30), id="villar_red_purple",
                 marks=pytest.mark.xfail(strict=True, reason=(
                     "FINDING: below vej ~0.025 c the LINEAR extrapolation of Barnes+2016 drives "
                     "a < 0, so eps_th = 0.36 (exp(-a t) + ...) grows without bound (547 at 30 d, "
                     "against the physical maximum 0.72) on 1.65 % of this box. MOSFiT's red and "
                     "purple floor is 1e4 km/s = 0.0334 c, where a, b, d stay positive.")))]


@pytest.mark.parametrize("name,mrange,vrange", PRIOR_BOXES)
def test_eq2_thermalisation_is_physical_over_the_default_prior(name, mrange, vrange):
    """Physical assumption: 0 < eps_th <= 0.72 everywhere the default prior can put the ejecta,
    i.e. a, b, d > 0 even where the Barnes table is extrapolated."""
    mm, vv = np.meshgrid(np.linspace(*mrange, 60), np.linspace(*vrange, 60), indexing="ij")
    a, b, d = (np.asarray(x) for x in jax.vmap(kn.thermalisation_coeffs)(
        jnp.asarray(mm.ravel()), jnp.asarray(vv.ravel())))
    assert (a > 0).all() and (b > 0).all() and (d > 0).all(), (
        f"{name}: a<=0 at {np.sum(a <= 0)}, b<=0 at {np.sum(b <= 0)} of {a.size} prior points")


# ------------------------------------------------------------------------------ t_d
@pytest.mark.parametrize("mej,vej,kappa", CASES)
def test_diffusion_time_is_villar_definition_with_mosfit_beta(mej, vej, kappa):
    """t_d = sqrt(2 kappa M / (beta v c)) with MOSFiT's beta = 13.7 (the paper prints 13.4)."""
    assert kn.BETA == 13.7
    got = np.sqrt(kn.TDIFF_CONST * kappa * mej / vej)
    assert np.isclose(got, ref_tdiff_s(mej, vej, kappa), rtol=1e-13)
    # what the printed 13.4 would have meant: t_d longer by sqrt(13.7/13.4) - 1 = 1.1 %
    assert np.isclose(ref_tdiff_s(mej, vej, kappa, beta=13.4) / got - 1.0, 0.01113, atol=1e-4)


# ------------------------------------------------------------------------------ eq. (3)
def _ode_reference(t_eval_s, mej, vej, kappa, prefactor=2.0):
    """Eq. (3) as the ODE it is equivalent to:  dL/dt = (2 t / t_d^2) (p/2 f(t) - L),  L(0) = 0,
    with f = L_in eps_th from the reference functions. A different numerical route from both the
    port (Gauss-Legendre in two substitutions) and test_kilonova_vs_redback (adaptive quad)."""
    td2 = ref_tdiff_s(mej, vej, kappa) ** 2
    t0 = kn.T_FLOOR                                       # the port's lower integration limit

    def rhs(t, y):
        return [2.0 * t / td2 * (0.5 * prefactor * ref_heating(t, mej, vej) - y[0])]

    sol = solve_ivp(rhs, (t0, float(t_eval_s[-1])), [0.0], method="LSODA", t_eval=t_eval_s,
                    rtol=1e-11, atol=1e20, first_step=1e-4)
    assert sol.success, sol.message
    return sol.y[0]


@pytest.mark.parametrize("mej,vej,kappa", CASES)
def test_eq3_bolometric_solves_the_arnett_equation(mej, vej, kappa):
    """The default bolometric L(t) is eq. (3) with Arnett's 2/t_d^2, from 0.2 d to 30 d.

    Measured (float64): the port is within 1.6e-5 of the ODE everywhere -- its Gauss-Legendre
    quadrature, largest before 0.5 d and falling to < 3e-6 by 3 d; 1.7e-5 mag at most. The ODE is
    the more accurate side: it agrees with a direct adaptive quad in t' (breakpoints at t0) to
    4e-11 at 0.2-3 d, and the port lies above both by the same amount."""
    t = np.geomspace(0.2, 30.0, 25) * DAY
    got, ref = port_L(t, mej, vej, kappa), _ode_reference(t, mej, vej, kappa)
    rel = np.abs(got - ref) / ref
    assert rel.max() < (3e-5 if X64 else 1e-3), (rel.max(), t[rel.argmax()] / DAY)


@pytest.mark.parametrize("mej,vej,kappa", CASES[:4])
def test_eq3_arnett_rule_at_peak(mej, vej, kappa):
    """Arnett's rule, an exact property of eq. (3) with the 2/t_d^2 normalisation: at the maximum
    of L, dL/dt = (2t/t_d^2)(f - L) = 0, so L_peak = f(t_peak) = L_in eps_th. With redback <= 1.20's
    kernel (``arnett_prefactor=1.0``) the same argument gives L_peak = f/2.

    The peak is located on the ODE solution (which obeys the rule to ~4e-8) and the PORT is
    evaluated there. Locating it on the port instead is not a fair test: the peak is flat, so the
    port's < 1e-5 quadrature error, whose slope across the peak is ~1.7e-4 per ln t, moves its
    argmax by ~2e-4 in t, and the steep heating (f ~ t^-1.3) turns that into a ~3e-4 ratio."""
    td = ref_tdiff_s(mej, vej, kappa)
    td2 = td * td
    for pref, expect in ((2.0, 1.0), (1.0, 0.5)):
        def rhs(t, y, p=pref):
            return [2.0 * t / td2 * (0.5 * p * ref_heating(t, mej, vej) - y[0])]
        sol = solve_ivp(rhs, (kn.T_FLOOR, 3.0 * td), [0.0], method="LSODA", rtol=1e-12,
                        atol=1e20, dense_output=True, first_step=1e-4)
        res = minimize_scalar(lambda x: -sol.sol(x * td)[0], bounds=(0.05, 3.0),
                              method="bounded", options={"xatol": 1e-9})
        t_pk = res.x * td
        assert abs(sol.sol(t_pk)[0] / ref_heating(t_pk, mej, vej) - expect) < 1e-6
        ratio = port_L([t_pk], mej, vej, kappa, arnett_prefactor=pref)[0] / \
            ref_heating(t_pk, mej, vej)
        assert abs(ratio - expect) < (3e-5 if X64 else 2e-3), (pref, ratio)


def test_eq3_energy_is_conserved_at_late_times():
    """With the kernel integrating to 1 every deposited erg escapes: L/f -> 1 for t >> t_d."""
    mej, vej, kappa = 0.01, 0.3, 0.5
    td = ref_tdiff_s(mej, vej, kappa)
    t = np.array([40.0, 60.0, 80.0]) * td
    ratio = port_L(t, mej, vej, kappa) / ref_heating(t, mej, vej)
    np.testing.assert_allclose(ratio, 1.0, atol=3e-3)


@pytest.mark.parametrize("mej,vej", [(0.01, 0.5), (0.05, 0.5), (0.03, 0.25), (0.01, 0.1)])
def test_gamma_ray_trapping_is_assumed_complete_and_its_size_is_known(mej, vej):
    """DOCUMENTED DEVIATION from MOSFiT (not from redback): the port, like redback, omits MOSFiT's
    gamma-ray leakage factor 1 - exp(-A/t^2), A = 3 kappa_gamma M / (4 pi v^2), kappa_gamma = 100.

    Pinned two ways: the port IS the no-leakage solution (eq.-3 test above), and the size of what
    is omitted is bounded where the one-component prior lives. It is negligible (< 0.1 %) before
    10 d except at the fast, light corner of the prior (mej 0.01, vej 0.5: 5.9 % at 10 d, 28 % at
    15 d, i.e. 0.06 and 0.36 mag), and it is never negligible past ~3 sqrt(A)."""
    kappa_gamma = 100.0
    big_a = 3.0 * kappa_gamma * mej * M_SUN / (4.0 * np.pi * (vej * C_CGS) ** 2)
    t = np.array([5.0, 10.0, 15.0]) * DAY
    leak = -np.expm1(-big_a / t ** 2)            # MOSFiT's multiplier on L
    expected = {(0.01, 0.5): [1.0, 0.9410, 0.7157], (0.05, 0.5): [1.0, 1.0, 0.9981],
                (0.03, 0.25): [1.0, 1.0, 1.0], (0.01, 0.1): [1.0, 1.0, 1.0]}[(mej, vej)]
    np.testing.assert_allclose(leak, expected, atol=1e-4)


# ------------------------------------------------------------------------------ eqs. (4)-(5)
def _mosfit_temperature_floor(lum, t_s, vej, t_floor):
    """MOSFiT photospheres/temperature_floor.py, transcribed (cgs, v in units of c)."""
    radius2 = (vej * C_CGS * t_s) ** 2
    rec_radius2 = lum / (4.0 * np.pi * SIGMA_SB * t_floor ** 4)
    hot = radius2 < rec_radius2
    temp = np.where(hot, (lum / (4.0 * np.pi * SIGMA_SB * radius2)) ** 0.25, t_floor)
    return temp, np.sqrt(np.where(hot, radius2, rec_radius2))


def test_eq4_eq5_photosphere_is_mosfits_temperature_floor():
    """Eqs. (4)-(5) with sigma_SB (not the printed sigma_SB^2), on both branches."""
    rng = np.random.default_rng(17)
    n = 4000
    lum = 10 ** rng.uniform(38.0, 42.5, n)
    t_s = 10 ** rng.uniform(np.log10(0.1 * DAY), np.log10(40 * DAY), n)
    vej = rng.uniform(0.03, 0.5, n)
    tf = 10 ** rng.uniform(2.0, np.log10(6000.0), n)
    got_t, got_r = (np.asarray(x, dtype=float) for x in kn._photosphere(
        jnp.asarray(lum / kn.LSCALE), jnp.asarray(t_s), jnp.asarray(vej * C_CGS), jnp.asarray(tf)))
    ref_t, ref_r = _mosfit_temperature_floor(lum, t_s, vej, tf)
    hot = got_t > tf
    assert 0.1 < hot.mean() < 0.9, "both branches must be exercised"
    np.testing.assert_allclose(got_t, ref_t, rtol=TIGHT * 100)
    np.testing.assert_allclose(got_r, ref_r, rtol=TIGHT * 100)
    # Stefan-Boltzmann closure on BOTH branches: L = 4 pi R^2 sigma T^4
    np.testing.assert_allclose(4 * np.pi * got_r ** 2 * SIGMA_SB * got_t ** 4, lum,
                               rtol=TIGHT * 400)
    # the hot branch is homologous: R = v t
    np.testing.assert_allclose(got_r[hot], vej[hot] * C_CGS * t_s[hot], rtol=TIGHT)


def test_eq4_eq5_photosphere_is_continuous_at_the_floor():
    """At L = 4 pi sigma (v t)^2 T_c^4 the two branches meet: T and R are C^0 across the switch."""
    t_s, vej, tf = 3 * DAY, 0.2, 2500.0
    l_switch = 4 * np.pi * SIGMA_SB * (vej * C_CGS * t_s) ** 2 * tf ** 4
    lum = l_switch * np.array([1 - 1e-9, 1 + 1e-9])
    temp, rad = (np.asarray(x, dtype=float) for x in kn._photosphere(
        jnp.asarray(lum / kn.LSCALE), t_s, vej * C_CGS, tf))
    np.testing.assert_allclose(temp, tf, rtol=1e-8)
    np.testing.assert_allclose(rad, vej * C_CGS * t_s, rtol=1e-8)


# ------------------------------------------------------------------------------ SED
def _planck_nu(nu, temp):
    return 2 * H_CGS * nu ** 3 / C_CGS ** 2 / np.expm1(H_CGS * nu / (K_B * temp))


@pytest.mark.parametrize("z", [0.0, 0.0098, 0.3])
def test_sed_is_a_redshifted_blackbody(z):
    """F_nu(nu_obs) = (1+z) pi B_nu(nu_obs (1+z), T) R^2 / d_L^2 for each (T, R)."""
    dl = 1.23e26
    nu_obs = np.geomspace(1e13, 3e15, 200)
    for temp, rad in [(2500.0, 3e14), (6000.0, 1e15), (12000.0, 5e14)]:
        got = np.asarray(kn._flux_nu(jnp.asarray(temp), jnp.asarray(rad), dl,
                                     jnp.asarray(nu_obs * (1 + z)), z), dtype=float)
        ref = (1 + z) * np.pi * _planck_nu(nu_obs * (1 + z), temp) * rad ** 2 / dl ** 2
        np.testing.assert_allclose(got, ref, rtol=TIGHT * 1e3)


def test_sed_integrates_to_the_bolometric_luminosity():
    """At z = 0, 4 pi d_L^2 int F_nu dnu = 4 pi R^2 sigma T^4 = L: the SED carries exactly the
    bolometric luminosity of eqs. (3)-(5), on the hot and the floored branch alike."""
    dl = 1.23e26
    t_s = jnp.asarray([1.0, 15.0]) * DAY
    lum, temp, rad = (np.asarray(x, dtype=float) for x in kn.bolometric(t_s, 0.03, 0.2, 3.0, 2500.0))
    assert temp[0] > 2500.0 and temp[1] == 2500.0, "one hot, one floored epoch"
    nu = np.geomspace(1e10, 1e17, 20001)
    for i in range(2):
        fnu = np.asarray(kn._flux_nu(jnp.asarray(temp[i]), jnp.asarray(rad[i]), dl,
                                     jnp.asarray(nu), 0.0), dtype=float)
        l_sed = 4 * np.pi * dl ** 2 * np.trapezoid(fnu * nu, np.log(nu))
        assert np.isclose(l_sed, lum[i] * kn.LSCALE, rtol=1e-6 if X64 else 1e-4)
