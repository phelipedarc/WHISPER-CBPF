import warnings

import numpy as np
import pytest

from whisper_cbpf import LightCurve, load_lightcurve
from whisper_cbpf.io.bands import unmapped_bands


def test_load_at2017gfo(at2017gfo_csv):
    lc = load_lightcurve(at2017gfo_csv)
    assert isinstance(lc, LightCurve)
    assert lc.name == "at2017gfo"
    assert lc.data_mode == "magnitude"
    assert lc.n_points > 400
    assert "g" in lc.bands and "Ks" in lc.bands
    assert 57982.0 <= lc.time.min() and lc.time.max() <= 58008.0
    assert lc.magnitude_err is not None


def test_time_window(at2017gfo_csv):
    full = load_lightcurve(at2017gfo_csv)
    lc = load_lightcurve(at2017gfo_csv, time_max=57985.0)
    assert lc.time.max() <= 57985.0
    assert lc.n_points < full.n_points


def test_band_subset(at2017gfo_csv):
    lc = load_lightcurve(at2017gfo_csv, bands=["g", "r"])
    assert set(lc.bands) <= {"g", "r"} and lc.n_points > 0


def test_system_recorded(at2017gfo_csv):
    lc = load_lightcurve(at2017gfo_csv)
    systems = set(lc.system.tolist())
    assert {"AB", "Vega", "unknown"} <= systems   # incl. blank system cells


def test_add_flux(at2017gfo_csv):
    lc = load_lightcurve(at2017gfo_csv).add_flux()
    assert lc.flux is not None and np.all(np.isfinite(lc.flux))


def test_min_snr_cut(at2017gfo_csv):
    full = load_lightcurve(at2017gfo_csv)
    cut = load_lightcurve(at2017gfo_csv, min_snr=5.0)
    assert cut.n_points < full.n_points
    assert np.all(cut.snr >= 5.0)


def test_explosion_date(at2017gfo_csv):
    full = load_lightcurve(at2017gfo_csv)
    lc = load_lightcurve(at2017gfo_csv, explosion_date=57982.0)
    assert lc.meta["explosion_mjd"] == 57982.0
    assert np.isclose(lc.time.min(), full.time.min() - 57982.0)


def test_upper_limit_kept_through_quality_cut(tmp_path):
    p = tmp_path / "ul.csv"
    p.write_text(
        "time,magnitude,e_magnitude,band,upper_limit\n"
        "1.0,20.0,0.1,g,False\n"
        "2.0,22.5,nan,g,True\n"      # upper limit, no error -> kept despite quality_cuts
    )
    lc = load_lightcurve(p)
    assert lc.n_points == 2 and lc.upper_limit.sum() == 1


def test_band_grouping_at2017gfo(at2017gfo_csv):
    full = load_lightcurve(at2017gfo_csv)
    grouped = load_lightcurve(at2017gfo_csv, band_lookup=True)
    assert {"g-band", "r-band", "i-band", "z-band", "K-band"} <= set(grouped.bands)
    assert not ({"V", "Ks", "B", "y"} & set(grouped.bands))   # collapsed away
    assert len(grouped.bands) < len(full.bands)
    # HST/J1 now mapped; only clear/white-light bands remain ungrouped.
    assert "F336W" not in grouped.bands and "J1" not in grouped.bands
    assert set(unmapped_bands(full.band)) == {"C", "W", "w"}
    assert "C" in grouped.bands   # passthrough, not dropped


def test_missing_time_column_raises(tmp_path):
    p = tmp_path / "no_time.csv"
    p.write_text("mag,band\n18.0,g\n19.0,r\n")
    with pytest.raises(ValueError, match="time"):
        load_lightcurve(p)


def test_quality_cuts(tmp_path):
    p = tmp_path / "dirty.csv"
    p.write_text(
        "time,magnitude,e_magnitude,band\n"
        "1.0,18.0,0.1,g\n"
        "2.0,nan,0.1,g\n"      # NaN magnitude -> dropped
        "3.0,19.0,-1.0,g\n"    # non-positive error -> dropped
        "4.0,19.5,0.2,r\n"
    )
    lc = load_lightcurve(p)
    assert lc.n_points == 2
    assert np.allclose(np.sort(lc.time), [1.0, 4.0])


def test_default_band(tmp_path):
    p = tmp_path / "noband.csv"
    p.write_text("mjd,mag,magerr\n1.0,18.0,0.1\n2.0,18.5,0.1\n")
    lc = load_lightcurve(p, default_band="ztfg")
    assert lc.bands == ["ztfg"] and lc.n_points == 2


def test_min_snr_keeps_the_upper_limits(tmp_path):
    """A non-detection has no SNR; the cut is for detections, as in the survey presets."""
    p = tmp_path / "ul.csv"
    p.write_text(
        "time,magnitude,e_magnitude,band,upper_limit\n"
        "1.0,20.0,0.1,g,False\n"
        "2.0,21.0,0.5,g,False\n"     # SNR 2.2 -> dropped
        "3.0,22.5,nan,g,True\n"      # upper limit -> kept
    )
    lc = load_lightcurve(p, min_snr=5.0)
    assert lc.time.tolist() == [1.0, 3.0] and lc.upper_limit.tolist() == [False, True]
    assert load_lightcurve(p).select_snr(5.0).time.tolist() == [1.0, 3.0]


def test_a_jd_column_is_read_as_mjd(tmp_path):
    p = tmp_path / "jd.csv"
    p.write_text("jd,mag,magerr,band\n2460000.5,18.0,0.1,g\n2460001.5,18.5,0.1,g\n")
    lc = load_lightcurve(p, magnitude_unit="mag", redshift=0.1)
    assert lc.time.tolist() == [60000.0, 60001.0]
    assert "JD - 2400000.5" in lc.meta["time_converted"]
    assert load_lightcurve(p, magnitude_unit="mag", redshift=0.1,
                           explosion_date=59999.0).time.tolist() == [1.0, 2.0]
    q = tmp_path / "small_jd.csv"                 # already MJD-sized: left alone
    q.write_text("jd,mag,magerr,band\n60000.0,18.0,0.1,g\n")
    lc = load_lightcurve(q, magnitude_unit="mag", redshift=0.1)
    assert lc.time.tolist() == [60000.0] and "time_converted" not in lc.meta


# --- ECSV files ------------------------------------------------------------------------------------
def _ecsv_lc(**kw):
    return LightCurve(time=[60000.0, 60001.0, 60002.0, 60004.0],
                      band=["ztfg", "ztfr", "ztfg", "ztfr"],
                      flux=[2e-5, 1e-4, 2e-4, 1.5e-4], flux_err=[1e-5, 1e-5, 1e-5, 1e-5],
                      upper_limit=[True, False, False, False], name="demo",
                      meta={"upper_limit_sigma": 3.0, "discovery_mjd": 60001.0}, **kw)


def test_ecsv_round_trip(tmp_path):
    lc = _ecsv_lc(redshift=0.05)
    p = tmp_path / "demo.ecsv"
    lc.write(p, format="ascii.ecsv")
    with warnings.catch_warnings():
        warnings.simplefilter("error")             # whisper's own ECSV: no missing-unit warning
        back = load_lightcurve(p)
    assert isinstance(back, LightCurve)
    assert back.name == "demo" and back.redshift == 0.05 and back.data_mode == "flux_density"
    np.testing.assert_array_equal(back.time, lc.time)
    np.testing.assert_allclose(back.flux, lc.flux)
    np.testing.assert_allclose(back.flux_err, lc.flux_err)
    assert back.upper_limit.tolist() == [True, False, False, False]
    assert back.bands == ["ztfg", "ztfr"]
    assert back.meta["upper_limit_sigma"] == 3.0 and back.meta["discovery_mjd"] == 60001.0
    assert back.meta["source_file"] == str(p) and back.meta["n_rows_raw"] == 4


def test_ecsv_header_detected_without_the_extension(tmp_path):
    p = tmp_path / "demo.txt"
    _ecsv_lc(redshift=0.05).write(p, format="ascii.ecsv")
    assert load_lightcurve(p).name == "demo"


def test_ecsv_honours_the_loader_arguments(tmp_path):
    p = tmp_path / "demo.ecsv"
    _ecsv_lc(redshift=0.05).write(p, format="ascii.ecsv")
    lc = load_lightcurve(p, redshift=0.1, name="other", bands="zr", min_snr=12.0,
                         explosion_date=59999.0)
    assert lc.redshift == 0.1 and lc.name == "other"
    assert lc.bands == ["ztfr"]
    assert lc.time.tolist() == [5.0]                # the SNR-10 point is cut, then day 0 = 59999
    assert lc.meta["explosion_mjd"] == 59999.0
    assert load_lightcurve(p, time_max=60001.5).n_points == 2


def test_ecsv_unknown_redshift_keeps_its_prior(tmp_path):
    p = tmp_path / "demo.ecsv"
    _ecsv_lc(redshift_prior={"type": "Uniform", "low": 0.01, "high": 0.2,
                             "name": "redshift"}).write(p, format="ascii.ecsv")
    with pytest.warns(UserWarning, match="No usable redshift"):
        lc = load_lightcurve(p)
    assert not lc.redshift_known and lc.redshift_prior["high"] == 0.2


def test_ecsv_column_units_are_read(tmp_path):
    from astropy.table import Table
    t = Table({"mjd": [60000.0, 60001.0], "filter": ["ztfg", "ztfr"],
               "flux": [100.0, 200.0], "flux_err": [10.0, 10.0]})
    t["flux"].unit = t["flux_err"].unit = "uJy"
    t.meta["redshift"] = 0.03
    p = tmp_path / "foreign.ecsv"
    t.write(p, format="ascii.ecsv")
    lc = load_lightcurve(p)
    np.testing.assert_allclose(lc.flux, [1e-4, 2e-4])
    assert lc.redshift == 0.03


def test_ecsv_refuses_survey_and_delimiter(tmp_path):
    p = tmp_path / "demo.ecsv"
    _ecsv_lc(redshift=0.05).write(p, format="ascii.ecsv")
    with pytest.raises(ValueError, match="ECSV"):
        load_lightcurve(p, survey="ztf")
    with pytest.raises(ValueError, match="ECSV"):
        load_lightcurve(p, delimiter=",")


def test_ecsv_on_its_own_reference_takes_explosion_date_as_mjd(tmp_path):
    p = tmp_path / "ref.ecsv"
    _ecsv_lc(redshift=0.05).set_explosion_date(59990.0).write(p, format="ascii.ecsv")
    assert load_lightcurve(p).time.tolist() == [10.0, 11.0, 12.0, 14.0]    # the file's clock
    lc = load_lightcurve(p, explosion_date=59995.0)
    assert lc.time.tolist() == [5.0, 6.0, 7.0, 9.0]
    assert lc.meta["explosion_mjd"] == lc.meta["time_reference_mjd"] == 59995.0


def test_ecsv_time_column_and_ab_magnitude_unit(tmp_path):
    from astropy.table import Table
    from astropy.time import Time
    t = Table({"time": Time([60000.0, 60001.0], format="mjd"), "band": ["ztfg", "ztfr"],
               "mag": [19.0, 18.5], "mag_err": [0.1, 0.1]})
    t["mag"].unit = "mag(AB)"
    p = tmp_path / "tcol.ecsv"
    t.write(p, format="ascii.ecsv")
    lc = load_lightcurve(p, redshift=0.05)
    assert lc.time.tolist() == [60000.0, 60001.0]
    assert lc.magnitude.tolist() == [19.0, 18.5] and lc.data_mode == "magnitude"


def test_a_foreign_magnitude_ecsv_is_not_taken_for_whispers_own(tmp_path):
    from astropy.table import Table
    t = Table({"mjd": [60000.0, 60001.0], "band": ["ztfg", "ztfr"], "mag": [19.0, 18.5],
               "magerr": [0.1, 0.1]})
    p = tmp_path / "foreign_mag.ecsv"
    t.write(p, format="ascii.ecsv")
    with pytest.warns(UserWarning, match="no unit metadata"):     # not whisper's: units unknown
        lc = load_lightcurve(p, redshift=0.05)
    assert lc.data_mode == "magnitude" and lc.magnitude.tolist() == [19.0, 18.5]
